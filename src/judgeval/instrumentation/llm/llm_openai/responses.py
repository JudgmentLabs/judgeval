from __future__ import annotations

import inspect
import weakref
from typing import (
    TYPE_CHECKING,
    Any,
    AsyncGenerator,
    AsyncIterator,
    Awaitable,
    Callable,
    Dict,
    Generator,
    Iterator,
    cast,
)

from opentelemetry.trace import Status, StatusCode
from judgeval.judgment_attribute_keys import AttributeKeys
from judgeval.utils.serialize import safe_serialize
from judgeval.utils.wrappers import (
    immutable_wrap_sync,
    immutable_wrap_async,
    mutable_wrap_sync,
    mutable_wrap_async,
    immutable_wrap_sync_iterator,
    immutable_wrap_async_iterator,
)
from judgeval.instrumentation.llm.llm_openai.utils import (
    openai_tokens_converter,
    set_cost_attribute,
)
from judgeval.trace import BaseTracer

if TYPE_CHECKING:
    from openai import OpenAI, AsyncOpenAI
    from openai.types.responses import Response


_TERMINAL_RESPONSE_EVENTS = frozenset(
    ("response.completed", "response.incomplete", "response.failed")
)
_RAW_RESPONSE_BYPASS_VALUES = frozenset(("stream", "raw"))


def _should_bypass_raw_response(kwargs: Dict[str, Any]) -> bool:
    extra_headers = kwargs.get("extra_headers")
    return (
        isinstance(extra_headers, dict)
        and extra_headers.get("X-Stainless-Raw-Response") in _RAW_RESPONSE_BYPASS_VALUES
    )


def _record_usage(span: Any, usage_data: Any) -> None:
    prompt_tokens = getattr(usage_data, "input_tokens", None) or 0
    completion_tokens = getattr(usage_data, "output_tokens", None) or 0
    input_tokens_details = getattr(usage_data, "input_tokens_details", None)
    cache_read = (
        (getattr(input_tokens_details, "cached_tokens", None) or 0)
        if input_tokens_details
        else 0
    )
    total_tokens = getattr(usage_data, "total_tokens", None)
    if total_tokens is None:
        total_tokens = prompt_tokens + completion_tokens

    set_cost_attribute(span, usage_data)
    (
        non_cached_input,
        output_tokens,
        cache_read,
        _,
        _,
        _,
    ) = openai_tokens_converter(
        prompt_tokens,
        completion_tokens,
        cache_read,
        0,
        0,
        0,
        total_tokens,
    )

    span.set_attribute(
        AttributeKeys.JUDGMENT_USAGE_NON_CACHED_INPUT_TOKENS,
        non_cached_input,
    )
    span.set_attribute(
        AttributeKeys.JUDGMENT_USAGE_OUTPUT_TOKENS,
        output_tokens,
    )
    span.set_attribute(
        AttributeKeys.JUDGMENT_USAGE_CACHE_READ_INPUT_TOKENS,
        cache_read,
    )
    span.set_attribute(
        AttributeKeys.JUDGMENT_USAGE_CACHE_CREATION_INPUT_TOKENS,
        0,
    )
    span.set_attribute(
        AttributeKeys.JUDGMENT_USAGE_METADATA,
        safe_serialize(usage_data),
    )


def _handle_stream_chunk(ctx: Dict[str, Any], chunk: Any) -> None:
    span = ctx.get("span")
    if not span:
        return

    chunk_type = getattr(chunk, "type", None)
    if chunk_type == "response.output_text.delta":
        delta = getattr(chunk, "delta", None)
        if delta:
            ctx["accumulated_content"] = ctx.get("accumulated_content", "") + delta
        return

    if chunk_type == "response.created":
        response = getattr(chunk, "response", None)
        model = getattr(response, "model", None) if response else None
        if model:
            span.set_attribute(AttributeKeys.JUDGMENT_LLM_MODEL_NAME, model)
        return

    if chunk_type in _TERMINAL_RESPONSE_EVENTS:
        response = getattr(chunk, "response", None)
        if not response:
            return

        model = getattr(response, "model", None)
        if model:
            span.set_attribute(AttributeKeys.JUDGMENT_LLM_MODEL_NAME, model)

        usage = getattr(response, "usage", None)
        if usage:
            _record_usage(span, usage)

        if chunk_type == "response.failed":
            error = getattr(response, "error", None)
            description = getattr(error, "message", None) if error else None
            span.set_status(Status(StatusCode.ERROR, description or "Response failed"))


def _finish_stream_span(ctx: Dict[str, Any]) -> None:
    """End a streaming call's span once, preserving any text received so far."""
    span = ctx.get("span")
    if span is None or not span.is_recording():
        return
    if ctx.get("accumulated_content"):
        span.set_attribute(AttributeKeys.GEN_AI_COMPLETION, ctx["accumulated_content"])
    span.end()


class _TracedResponseStream:
    """Proxy over OpenAI's ``Stream`` that preserves context-manager, ``.close()``,
    and attribute access (such as ``.response`` required by ``responses.stream()``)
    while guaranteeing the span ends on exhaustion, close, or GC."""

    __slots__ = ("_stream", "_iterator", "_finish", "__weakref__")

    def __init__(
        self,
        stream: Any,
        iterator: Generator[Any, None, None],
        finish: Callable[[], None],
    ) -> None:
        self._stream = stream
        self._iterator = iterator
        self._finish = finish
        weakref.finalize(self, finish)

    def __iter__(self) -> _TracedResponseStream:
        return self

    def __next__(self) -> Any:
        return next(self._iterator)

    def __enter__(self) -> _TracedResponseStream:
        return self

    def __exit__(self, *exc_info: Any) -> None:
        self.close()

    def close(self) -> None:
        """Close the underlying stream and end the span, even if never iterated."""
        try:
            close = getattr(self._stream, "close", None)
            if close is not None:
                close()
        finally:
            try:
                self._iterator.close()
            except ValueError:
                # Another thread is reading; its loop ends the span once it
                # observes the closed stream.
                pass
            else:
                self._finish()

    def __getattr__(self, name: str) -> Any:
        if name in _TracedResponseStream.__slots__:
            raise AttributeError(name)
        return getattr(self._stream, name)


class _AsyncTracedResponseStream:
    """Async counterpart of ``_TracedResponseStream`` for ``AsyncStream``."""

    __slots__ = ("_stream", "_iterator", "_finish", "__weakref__")

    def __init__(
        self,
        stream: Any,
        iterator: AsyncGenerator[Any, None],
        finish: Callable[[], None],
    ) -> None:
        self._stream = stream
        self._iterator = iterator
        self._finish = finish
        weakref.finalize(self, finish)

    def __aiter__(self) -> _AsyncTracedResponseStream:
        return self

    async def __anext__(self) -> Any:
        return await self._iterator.__anext__()

    async def __aenter__(self) -> _AsyncTracedResponseStream:
        return self

    async def __aexit__(self, *exc_info: Any) -> None:
        await self.close()

    async def close(self) -> None:
        """Close the underlying stream and end the span, even if never iterated."""
        try:
            close = getattr(self._stream, "close", None) or getattr(
                self._stream, "aclose", None
            )
            if close is not None:
                res = close()
                if inspect.isawaitable(res):
                    await res
        finally:
            try:
                await self._iterator.aclose()
            except RuntimeError:
                # Another task is reading; its loop ends the span once it
                # observes the closed stream.
                pass
            else:
                self._finish()

    aclose = close

    def __getattr__(self, name: str) -> Any:
        if name in _AsyncTracedResponseStream.__slots__:
            raise AttributeError(name)
        return getattr(self._stream, name)


class _TracedResponseStreamManager:
    """Wraps ``ResponseStreamManager`` from ``client.responses.stream()``.

    Exiting ``ResponseStream`` only closes the HTTP response, not the wrapped
    ``_raw_stream``, so closing ``_raw_stream`` here guarantees the span ends
    immediately on block exit even if the stream was unread or partially read.
    """

    __slots__ = ("_manager", "_stream")

    def __init__(self, manager: Any) -> None:
        self._manager = manager
        self._stream: Any = None

    def __enter__(self) -> Any:
        self._stream = self._manager.__enter__()
        return self._stream

    def __exit__(self, *exc_info: Any) -> Any:
        try:
            return self._manager.__exit__(*exc_info)
        finally:
            raw_stream = getattr(self._stream, "_raw_stream", None)
            self._stream = None
            if isinstance(raw_stream, _TracedResponseStream):
                raw_stream.close()

    def __getattr__(self, name: str) -> Any:
        if name in _TracedResponseStreamManager.__slots__:
            raise AttributeError(name)
        return getattr(self._manager, name)


class _AsyncTracedResponseStreamManager:
    """Async counterpart of ``_TracedResponseStreamManager``."""

    __slots__ = ("_manager", "_stream")

    def __init__(self, manager: Any) -> None:
        self._manager = manager
        self._stream: Any = None

    async def __aenter__(self) -> Any:
        self._stream = await self._manager.__aenter__()
        return self._stream

    async def __aexit__(self, *exc_info: Any) -> Any:
        try:
            return await self._manager.__aexit__(*exc_info)
        finally:
            raw_stream = getattr(self._stream, "_raw_stream", None)
            self._stream = None
            if isinstance(raw_stream, _AsyncTracedResponseStream):
                await raw_stream.close()

    def __getattr__(self, name: str) -> Any:
        if name in _AsyncTracedResponseStreamManager.__slots__:
            raise AttributeError(name)
        return getattr(self._manager, name)


def wrap_responses_stream_sync(client: OpenAI) -> None:
    original_func = getattr(client.responses, "stream", None)
    if original_func is None:
        return

    def mutate_hook(ctx: Dict[str, Any], result: Any) -> Any:
        return _TracedResponseStreamManager(result)

    setattr(
        client.responses,
        "stream",
        mutable_wrap_sync(original_func, mutate_hook=mutate_hook),
    )


def wrap_responses_stream_async(client: AsyncOpenAI) -> None:
    original_func = getattr(client.responses, "stream", None)
    if original_func is None:
        return

    def mutate_hook(ctx: Dict[str, Any], result: Any) -> Any:
        return _AsyncTracedResponseStreamManager(result)

    setattr(
        client.responses,
        "stream",
        mutable_wrap_sync(original_func, mutate_hook=mutate_hook),
    )


def wrap_responses_create_sync(client: OpenAI) -> None:
    original_func = client.responses.create

    def dispatcher(*args: Any, **kwargs: Any) -> Any:
        if _should_bypass_raw_response(kwargs):
            return original_func(*args, **kwargs)

        if kwargs.get("stream", False):
            return _wrap_responses_streaming_sync(original_func)(*args, **kwargs)
        return _wrap_responses_non_streaming_sync(original_func)(*args, **kwargs)

    setattr(client.responses, "create", dispatcher)


def _wrap_responses_non_streaming_sync(
    original_func: Callable[..., Response],
) -> Callable[..., Response]:
    def pre_hook(ctx: Dict[str, Any], *args: Any, **kwargs: Any) -> None:
        ctx["span"] = BaseTracer.start_span(
            "OPENAI_API_CALL", {AttributeKeys.JUDGMENT_SPAN_KIND: "llm"}
        )
        ctx["span"].set_attribute(AttributeKeys.GEN_AI_PROMPT, safe_serialize(kwargs))
        ctx["model_name"] = kwargs.get("model", "")
        ctx["span"].set_attribute(
            AttributeKeys.JUDGMENT_LLM_MODEL_NAME, ctx["model_name"]
        )

    def post_hook(ctx: Dict[str, Any], result: Response) -> None:
        span = ctx.get("span")
        if not span:
            return

        span.set_attribute(AttributeKeys.GEN_AI_COMPLETION, safe_serialize(result))

        usage_data = result.usage if hasattr(result, "usage") else None
        if usage_data:
            _record_usage(span, usage_data)

        if hasattr(result, "model"):
            span.set_attribute(
                AttributeKeys.JUDGMENT_LLM_MODEL_NAME,
                result.model or ctx["model_name"],
            )

    def error_hook(ctx: Dict[str, Any], error: Exception) -> None:
        span = ctx.get("span")
        if span:
            span.record_exception(error)
            span.set_status(Status(StatusCode.ERROR))

    def finally_hook(ctx: Dict[str, Any]) -> None:
        span = ctx.get("span")
        if span:
            span.end()

    return immutable_wrap_sync(
        original_func,
        pre_hook=pre_hook,
        post_hook=post_hook,
        error_hook=error_hook,
        finally_hook=finally_hook,
    )


def _wrap_responses_streaming_sync(
    original_func: Callable[..., Iterator[Any]],
) -> Callable[..., Iterator[Any]]:
    def pre_hook(ctx: Dict[str, Any], *args: Any, **kwargs: Any) -> None:
        ctx["span"] = BaseTracer.start_span(
            "OPENAI_API_CALL", {AttributeKeys.JUDGMENT_SPAN_KIND: "llm"}
        )
        ctx["span"].set_attribute(AttributeKeys.GEN_AI_PROMPT, safe_serialize(kwargs))
        ctx["model_name"] = kwargs.get("model", "")
        ctx["span"].set_attribute(
            AttributeKeys.JUDGMENT_LLM_MODEL_NAME, ctx["model_name"]
        )
        ctx["accumulated_content"] = ""
        ctx["stream_handed_off"] = False

    def mutate_hook(ctx: Dict[str, Any], result: Iterator[Any]) -> Iterator[Any]:
        def traced_generator() -> Generator[Any, None, None]:
            for chunk in result:
                yield chunk

        def yield_hook(inner_ctx: Dict[str, Any], chunk: Any) -> None:
            _handle_stream_chunk(ctx, chunk)

        def post_hook_inner(inner_ctx: Dict[str, Any]) -> None:
            span = ctx.get("span")
            if span and span.is_recording():
                accumulated = ctx.get("accumulated_content", "")
                span.set_attribute(AttributeKeys.GEN_AI_COMPLETION, accumulated)

        def error_hook_inner(inner_ctx: Dict[str, Any], error: Exception) -> None:
            span = ctx.get("span")
            if span:
                span.record_exception(error)
                span.set_status(Status(StatusCode.ERROR))

        def finally_hook_inner(inner_ctx: Dict[str, Any]) -> None:
            _finish_stream_span(ctx)

        wrapped_generator = immutable_wrap_sync_iterator(
            traced_generator,
            yield_hook=yield_hook,
            post_hook=post_hook_inner,
            error_hook=error_hook_inner,
            finally_hook=finally_hook_inner,
        )

        traced_stream = _TracedResponseStream(
            result,
            cast("Generator[Any, None, None]", wrapped_generator()),
            lambda: _finish_stream_span(ctx),
        )
        ctx["stream_handed_off"] = True
        return traced_stream

    def error_hook(ctx: Dict[str, Any], error: Exception) -> None:
        span = ctx.get("span")
        if span:
            span.record_exception(error)
            span.set_status(Status(StatusCode.ERROR))

    def finally_hook(ctx: Dict[str, Any]) -> None:
        if not ctx.get("stream_handed_off"):
            _finish_stream_span(ctx)

    return mutable_wrap_sync(
        original_func,
        pre_hook=pre_hook,
        mutate_hook=mutate_hook,
        error_hook=error_hook,
        finally_hook=finally_hook,
    )


def wrap_responses_create_async(client: AsyncOpenAI) -> None:
    original_func = client.responses.create

    async def dispatcher(*args: Any, **kwargs: Any) -> Any:
        if _should_bypass_raw_response(kwargs):
            return await original_func(*args, **kwargs)

        if kwargs.get("stream", False):
            return await _wrap_responses_streaming_async(original_func)(*args, **kwargs)
        return await _wrap_responses_non_streaming_async(original_func)(*args, **kwargs)

    setattr(client.responses, "create", dispatcher)


def _wrap_responses_non_streaming_async(
    original_func: Callable[..., Awaitable[Response]],
) -> Callable[..., Awaitable[Response]]:
    def pre_hook(ctx: Dict[str, Any], *args: Any, **kwargs: Any) -> None:
        ctx["span"] = BaseTracer.start_span(
            "OPENAI_API_CALL", {AttributeKeys.JUDGMENT_SPAN_KIND: "llm"}
        )
        ctx["span"].set_attribute(AttributeKeys.GEN_AI_PROMPT, safe_serialize(kwargs))
        ctx["model_name"] = kwargs.get("model", "")
        ctx["span"].set_attribute(
            AttributeKeys.JUDGMENT_LLM_MODEL_NAME, ctx["model_name"]
        )

    def post_hook(ctx: Dict[str, Any], result: Response) -> None:
        span = ctx.get("span")
        if not span:
            return

        span.set_attribute(AttributeKeys.GEN_AI_COMPLETION, safe_serialize(result))

        usage_data = result.usage if hasattr(result, "usage") else None
        if usage_data:
            _record_usage(span, usage_data)

        if hasattr(result, "model"):
            span.set_attribute(
                AttributeKeys.JUDGMENT_LLM_MODEL_NAME,
                result.model or ctx["model_name"],
            )

    def error_hook(ctx: Dict[str, Any], error: Exception) -> None:
        span = ctx.get("span")
        if span:
            span.record_exception(error)
            span.set_status(Status(StatusCode.ERROR))

    def finally_hook(ctx: Dict[str, Any]) -> None:
        span = ctx.get("span")
        if span:
            span.end()

    return immutable_wrap_async(
        original_func,
        pre_hook=pre_hook,
        post_hook=post_hook,
        error_hook=error_hook,
        finally_hook=finally_hook,
    )


def _wrap_responses_streaming_async(
    original_func: Callable[..., Awaitable[AsyncIterator[Any]]],
) -> Callable[..., Awaitable[AsyncIterator[Any]]]:
    def pre_hook(ctx: Dict[str, Any], *args: Any, **kwargs: Any) -> None:
        ctx["span"] = BaseTracer.start_span(
            "OPENAI_API_CALL", {AttributeKeys.JUDGMENT_SPAN_KIND: "llm"}
        )
        ctx["span"].set_attribute(AttributeKeys.GEN_AI_PROMPT, safe_serialize(kwargs))
        ctx["model_name"] = kwargs.get("model", "")
        ctx["span"].set_attribute(
            AttributeKeys.JUDGMENT_LLM_MODEL_NAME, ctx["model_name"]
        )
        ctx["accumulated_content"] = ""
        ctx["stream_handed_off"] = False

    def mutate_hook(
        ctx: Dict[str, Any], result: AsyncIterator[Any]
    ) -> AsyncIterator[Any]:
        async def traced_generator() -> AsyncGenerator[Any, None]:
            async for chunk in result:
                yield chunk

        def yield_hook(inner_ctx: Dict[str, Any], chunk: Any) -> None:
            _handle_stream_chunk(ctx, chunk)

        def post_hook_inner(inner_ctx: Dict[str, Any]) -> None:
            span = ctx.get("span")
            if span and span.is_recording():
                accumulated = ctx.get("accumulated_content", "")
                span.set_attribute(AttributeKeys.GEN_AI_COMPLETION, accumulated)

        def error_hook_inner(inner_ctx: Dict[str, Any], error: Exception) -> None:
            span = ctx.get("span")
            if span:
                span.record_exception(error)
                span.set_status(Status(StatusCode.ERROR))

        def finally_hook_inner(inner_ctx: Dict[str, Any]) -> None:
            _finish_stream_span(ctx)

        wrapped_generator = immutable_wrap_async_iterator(
            traced_generator,
            yield_hook=yield_hook,
            post_hook=post_hook_inner,
            error_hook=error_hook_inner,
            finally_hook=finally_hook_inner,
        )

        traced_stream = _AsyncTracedResponseStream(
            result,
            cast("AsyncGenerator[Any, None]", wrapped_generator()),
            lambda: _finish_stream_span(ctx),
        )
        ctx["stream_handed_off"] = True
        return traced_stream

    def error_hook(ctx: Dict[str, Any], error: Exception) -> None:
        span = ctx.get("span")
        if span:
            span.record_exception(error)
            span.set_status(Status(StatusCode.ERROR))

    def finally_hook(ctx: Dict[str, Any]) -> None:
        if not ctx.get("stream_handed_off"):
            _finish_stream_span(ctx)

    return mutable_wrap_async(
        original_func,
        pre_hook=pre_hook,
        mutate_hook=mutate_hook,
        error_hook=error_hook,
        finally_hook=finally_hook,
    )
