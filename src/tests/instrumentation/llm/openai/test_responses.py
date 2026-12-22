from __future__ import annotations

import asyncio
import contextlib
import copy
import gc
import json
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from openai import APIStatusError, AsyncOpenAI, OpenAI
from openai.types.responses import Response

from judgeval.instrumentation.llm.llm_openai.responses import (
    wrap_responses_create_async,
    wrap_responses_create_sync,
    wrap_responses_stream_async,
    wrap_responses_stream_sync,
)
from judgeval.judgment_attribute_keys import AttributeKeys
from judgeval.trace import BaseTracer


def _api_spans(exporter):
    return [s for s in exporter.spans if s.name == "OPENAI_API_CALL"]


def _make_response_payload(
    *,
    status: str = "completed",
    text: str = "Hello",
    model: str = "gpt-4o-2024-08-06",
    input_tokens: int = 100,
    cached_tokens: int = 40,
    output_tokens: int = 25,
    error: dict | None = None,
    incomplete_details: dict | None = None,
    include_usage: bool = True,
) -> dict:
    payload: dict = {
        "id": "resp_1",
        "object": "response",
        "created_at": 1700000000,
        "status": status,
        "model": model,
        "error": error,
        "incomplete_details": incomplete_details,
        "instructions": None,
        "max_output_tokens": None,
        "parallel_tool_calls": True,
        "temperature": 1.0,
        "tool_choice": "auto",
        "tools": [],
        "top_p": 1.0,
        "output": (
            [
                {
                    "id": "msg_1",
                    "type": "message",
                    "status": "completed" if status == "completed" else "incomplete",
                    "role": "assistant",
                    "content": [
                        {
                            "type": "output_text",
                            "text": text,
                            "annotations": [],
                        }
                    ],
                }
            ]
            if text
            else []
        ),
    }
    if include_usage:
        payload["usage"] = {
            "input_tokens": input_tokens,
            "input_tokens_details": {"cached_tokens": cached_tokens},
            "output_tokens": output_tokens,
            "output_tokens_details": {"reasoning_tokens": 0},
            "total_tokens": input_tokens + output_tokens,
        }
    return payload


def _sse_bytes(event_name: str, data: dict) -> bytes:
    return f"event: {event_name}\ndata: {json.dumps(data)}\n\n".encode()


def _standard_sse_events(
    *,
    terminal_event: str = "response.completed",
    model: str = "gpt-4o-2024-08-06",
    error: dict | None = None,
    incomplete_details: dict | None = None,
) -> list[tuple[str, dict]]:
    terminal_status = {
        "response.completed": "completed",
        "response.incomplete": "incomplete",
        "response.failed": "failed",
    }[terminal_event]
    return [
        (
            "response.created",
            {
                "type": "response.created",
                "sequence_number": 0,
                "response": _make_response_payload(
                    status="in_progress", text="", model=model, include_usage=False
                ),
            },
        ),
        (
            "response.output_item.added",
            {
                "type": "response.output_item.added",
                "sequence_number": 1,
                "output_index": 0,
                "item": {
                    "id": "msg_1",
                    "type": "message",
                    "status": "in_progress",
                    "role": "assistant",
                    "content": [],
                },
            },
        ),
        (
            "response.content_part.added",
            {
                "type": "response.content_part.added",
                "sequence_number": 2,
                "item_id": "msg_1",
                "output_index": 0,
                "content_index": 0,
                "part": {"type": "output_text", "text": "", "annotations": []},
            },
        ),
        (
            "response.output_text.delta",
            {
                "type": "response.output_text.delta",
                "sequence_number": 3,
                "item_id": "msg_1",
                "output_index": 0,
                "content_index": 0,
                "delta": "Hel",
                "logprobs": [],
            },
        ),
        (
            "response.output_text.delta",
            {
                "type": "response.output_text.delta",
                "sequence_number": 4,
                "item_id": "msg_1",
                "output_index": 0,
                "content_index": 0,
                "delta": "lo",
                "logprobs": [],
            },
        ),
        (
            "response.output_text.done",
            {
                "type": "response.output_text.done",
                "sequence_number": 5,
                "item_id": "msg_1",
                "output_index": 0,
                "content_index": 0,
                "text": "Hello",
                "logprobs": [],
            },
        ),
        (
            "response.content_part.done",
            {
                "type": "response.content_part.done",
                "sequence_number": 6,
                "item_id": "msg_1",
                "output_index": 0,
                "content_index": 0,
                "part": {"type": "output_text", "text": "Hello", "annotations": []},
            },
        ),
        (
            "response.output_item.done",
            {
                "type": "response.output_item.done",
                "sequence_number": 7,
                "output_index": 0,
                "item": {
                    "id": "msg_1",
                    "type": "message",
                    "status": "completed",
                    "role": "assistant",
                    "content": [
                        {"type": "output_text", "text": "Hello", "annotations": []}
                    ],
                },
            },
        ),
        (
            terminal_event,
            {
                "type": terminal_event,
                "sequence_number": 8,
                "response": _make_response_payload(
                    status=terminal_status,
                    text="Hello",
                    model=model,
                    error=error,
                    incomplete_details=incomplete_details,
                ),
            },
        ),
    ]


def _make_sse_handler(
    *,
    terminal_event: str = "response.completed",
    model: str = "gpt-4o-2024-08-06",
    error: dict | None = None,
    incomplete_details: dict | None = None,
):
    events = _standard_sse_events(
        terminal_event=terminal_event,
        model=model,
        error=error,
        incomplete_details=incomplete_details,
    )
    body = b"".join(_sse_bytes(name, data) for name, data in events)

    def handler(request: httpx.Request) -> httpx.Response:
        req_body = json.loads(request.content)
        if req_body.get("stream"):
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=body,
            )
        return httpx.Response(
            200,
            headers={"content-type": "application/json"},
            json=_make_response_payload(model=model),
        )

    return handler


def _make_sync_client(handler) -> OpenAI:
    return OpenAI(
        api_key="test-key",
        base_url="http://localhost",
        max_retries=0,
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )


def _make_async_client(handler) -> AsyncOpenAI:
    return AsyncOpenAI(
        api_key="test-key",
        base_url="http://localhost",
        max_retries=0,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )


class _FailingSyncSSE(httpx.SyncByteStream):
    def __iter__(self):
        for name, data in _standard_sse_events()[:4]:
            yield _sse_bytes(name, data)
        raise httpx.ReadError("connection dropped mid-stream")


class _FailingAsyncSSE(httpx.AsyncByteStream):
    async def __aiter__(self):
        for name, data in _standard_sse_events()[:4]:
            yield _sse_bytes(name, data)
        raise httpx.ReadError("connection dropped mid-stream")


class _GatedSyncSSE(httpx.SyncByteStream):
    def __init__(self) -> None:
        self.reading = threading.Event()
        self.release = threading.Event()
        self.closed = False

    def __iter__(self):
        events = _standard_sse_events()
        for name, data in events[:4]:
            yield _sse_bytes(name, data)
        self.reading.set()
        self.release.wait(timeout=5)
        for name, data in events[4:]:
            if self.closed:
                return
            yield _sse_bytes(name, data)

    def close(self) -> None:
        self.closed = True


class _GatedAsyncSSE(httpx.AsyncByteStream):
    def __init__(self) -> None:
        self.reading = asyncio.Event()
        self.release = asyncio.Event()
        self.closed = False

    async def __aiter__(self):
        events = _standard_sse_events()
        for name, data in events[:4]:
            yield _sse_bytes(name, data)
        self.reading.set()
        await asyncio.wait_for(self.release.wait(), timeout=5)
        for name, data in events[4:]:
            if self.closed:
                return
            yield _sse_bytes(name, data)

    async def aclose(self) -> None:
        self.closed = True


def _make_response_with_usage(usage, model="gpt-4o-2024-08-06"):
    return MagicMock(spec=Response, model=model, usage=usage)


class TestSyncNonStreaming:
    def test_creates_span_with_model_and_cached_usage(
        self, tracer, collecting_exporter
    ):
        client = _make_sync_client(_make_sse_handler())
        wrap_responses_create_sync(client)

        result = client.responses.create(model="gpt-4o", input="hi")
        assert result.output_text == "Hello"

        spans = _api_spans(collecting_exporter)
        assert len(spans) == 1
        attrs = spans[0].attributes
        assert attrs.get(AttributeKeys.JUDGMENT_SPAN_KIND) == "llm"
        assert attrs.get(AttributeKeys.JUDGMENT_LLM_MODEL_NAME) == "gpt-4o-2024-08-06"
        assert attrs.get(AttributeKeys.JUDGMENT_USAGE_NON_CACHED_INPUT_TOKENS) == 60
        assert attrs.get(AttributeKeys.JUDGMENT_USAGE_OUTPUT_TOKENS) == 25
        assert attrs.get(AttributeKeys.JUDGMENT_USAGE_CACHE_READ_INPUT_TOKENS) == 40
        assert attrs.get(AttributeKeys.JUDGMENT_USAGE_CACHE_CREATION_INPUT_TOKENS) == 0

    def test_handles_none_input_tokens_details(
        self, tracer, collecting_exporter, sync_openai_client
    ):
        usage = SimpleNamespace(
            input_tokens=30,
            output_tokens=12,
            total_tokens=42,
            input_tokens_details=None,
        )
        response = _make_response_with_usage(usage, model="gpt-4o-custom")
        sync_openai_client.responses.create = MagicMock(return_value=response)
        wrap_responses_create_sync(sync_openai_client)

        result = sync_openai_client.responses.create(model="gpt-4o", input="hi")
        assert result is response

        spans = _api_spans(collecting_exporter)
        assert len(spans) == 1
        attrs = spans[0].attributes
        assert attrs.get(AttributeKeys.JUDGMENT_LLM_MODEL_NAME) == "gpt-4o-custom"
        assert attrs.get(AttributeKeys.JUDGMENT_USAGE_NON_CACHED_INPUT_TOKENS) == 30
        assert attrs.get(AttributeKeys.JUDGMENT_USAGE_OUTPUT_TOKENS) == 12
        assert attrs.get(AttributeKeys.JUDGMENT_USAGE_CACHE_READ_INPUT_TOKENS) == 0

    def test_error_sets_span_error_status(
        self, tracer, collecting_exporter, sync_openai_client
    ):
        sync_openai_client.responses.create = MagicMock(
            side_effect=RuntimeError("boom")
        )
        wrap_responses_create_sync(sync_openai_client)

        with pytest.raises(RuntimeError, match="boom"):
            sync_openai_client.responses.create(model="gpt-4o", input="hi")

        spans = _api_spans(collecting_exporter)
        assert len(spans) == 1
        assert spans[0].status.status_code.name == "ERROR"

    def test_with_raw_response_bypasses_wrap(self, tracer, collecting_exporter):
        client = _make_sync_client(_make_sse_handler())
        wrap_responses_create_sync(client)

        raw = client.responses.with_raw_response.create(
            model="gpt-4o", input="hi", stream=True
        )
        assert raw.headers.get("content-type") == "text/event-stream"
        stream = raw.parse()
        events = list(stream)
        assert any(e.type == "response.completed" for e in events)
        assert _api_spans(collecting_exporter) == []


class TestAsyncNonStreaming:
    @pytest.mark.asyncio
    async def test_creates_span_with_model_and_cached_usage(
        self, tracer, collecting_exporter
    ):
        client = _make_async_client(_make_sse_handler())
        wrap_responses_create_async(client)

        result = await client.responses.create(model="gpt-4o", input="hi")
        assert result.output_text == "Hello"

        spans = _api_spans(collecting_exporter)
        assert len(spans) == 1
        attrs = spans[0].attributes
        assert attrs.get(AttributeKeys.JUDGMENT_LLM_MODEL_NAME) == "gpt-4o-2024-08-06"
        assert attrs.get(AttributeKeys.JUDGMENT_USAGE_NON_CACHED_INPUT_TOKENS) == 60
        assert attrs.get(AttributeKeys.JUDGMENT_USAGE_OUTPUT_TOKENS) == 25
        assert attrs.get(AttributeKeys.JUDGMENT_USAGE_CACHE_READ_INPUT_TOKENS) == 40
        assert attrs.get(AttributeKeys.JUDGMENT_USAGE_CACHE_CREATION_INPUT_TOKENS) == 0

    @pytest.mark.asyncio
    async def test_handles_none_input_tokens_details(
        self, tracer, collecting_exporter, async_openai_client
    ):
        usage = SimpleNamespace(
            input_tokens=30,
            output_tokens=12,
            total_tokens=42,
            input_tokens_details=None,
        )
        response = _make_response_with_usage(usage, model="gpt-4o-custom")
        async_openai_client.responses.create = AsyncMock(return_value=response)
        wrap_responses_create_async(async_openai_client)

        result = await async_openai_client.responses.create(model="gpt-4o", input="hi")
        assert result is response

        spans = _api_spans(collecting_exporter)
        assert len(spans) == 1
        attrs = spans[0].attributes
        assert attrs.get(AttributeKeys.JUDGMENT_LLM_MODEL_NAME) == "gpt-4o-custom"
        assert attrs.get(AttributeKeys.JUDGMENT_USAGE_NON_CACHED_INPUT_TOKENS) == 30
        assert attrs.get(AttributeKeys.JUDGMENT_USAGE_OUTPUT_TOKENS) == 12
        assert attrs.get(AttributeKeys.JUDGMENT_USAGE_CACHE_READ_INPUT_TOKENS) == 0

    @pytest.mark.asyncio
    async def test_with_raw_response_bypasses_wrap(self, tracer, collecting_exporter):
        client = _make_async_client(_make_sse_handler())
        wrap_responses_create_async(client)

        raw = await client.responses.with_raw_response.create(
            model="gpt-4o", input="hi", stream=True
        )
        assert raw.headers.get("content-type") == "text/event-stream"
        stream = raw.parse()
        events = [e async for e in stream]
        assert any(e.type == "response.completed" for e in events)
        assert _api_spans(collecting_exporter) == []


class TestSyncStreaming:
    def test_streaming_records_completion_model_and_usage(
        self, tracer, collecting_exporter
    ):
        client = _make_sync_client(_make_sse_handler())
        wrap_responses_create_sync(client)

        with client.responses.create(model="gpt-4o", input="hi", stream=True) as stream:
            assert stream.response.status_code == 200
            events = list(stream)

        assert any(e.type == "response.completed" for e in events)
        spans = _api_spans(collecting_exporter)
        assert len(spans) == 1
        attrs = spans[0].attributes
        assert attrs.get(AttributeKeys.GEN_AI_COMPLETION) == "Hello"
        assert attrs.get(AttributeKeys.JUDGMENT_LLM_MODEL_NAME) == "gpt-4o-2024-08-06"
        assert attrs.get(AttributeKeys.JUDGMENT_USAGE_NON_CACHED_INPUT_TOKENS) == 60
        assert attrs.get(AttributeKeys.JUDGMENT_USAGE_OUTPUT_TOKENS) == 25
        assert attrs.get(AttributeKeys.JUDGMENT_USAGE_CACHE_READ_INPUT_TOKENS) == 40
        assert attrs.get(AttributeKeys.JUDGMENT_USAGE_CACHE_CREATION_INPUT_TOKENS) == 0

    def test_responses_stream_helper_works_and_records_span(
        self, tracer, collecting_exporter
    ):
        client = BaseTracer.wrap(_make_sync_client(_make_sse_handler()))

        with client.responses.stream(model="gpt-4o", input="hi") as stream:
            final = stream.get_final_response()

        assert final.output_text == "Hello"
        spans = _api_spans(collecting_exporter)
        assert len(spans) == 1
        attrs = spans[0].attributes
        assert attrs.get(AttributeKeys.GEN_AI_COMPLETION) == "Hello"
        assert attrs.get(AttributeKeys.JUDGMENT_LLM_MODEL_NAME) == "gpt-4o-2024-08-06"
        assert attrs.get(AttributeKeys.JUDGMENT_USAGE_NON_CACHED_INPUT_TOKENS) == 60
        assert attrs.get(AttributeKeys.JUDGMENT_USAGE_OUTPUT_TOKENS) == 25

    @pytest.mark.parametrize("how", ["unread", "partial_read"])
    def test_responses_stream_helper_early_exit_ends_span_immediately(
        self, tracer, collecting_exporter, caplog, how
    ):
        client = BaseTracer.wrap(_make_sync_client(_make_sse_handler()))

        with client.responses.stream(model="gpt-4o", input="hi") as stream:
            if how == "partial_read":
                for event in stream:
                    if event.type == "response.output_text.delta":
                        break

        # Span must end on block exit even while `stream` is still referenced.
        assert stream is not None
        spans = _api_spans(collecting_exporter)
        assert len(spans) == 1
        if how == "partial_read":
            assert spans[0].attributes.get(AttributeKeys.GEN_AI_COMPLETION) == "Hel"
        assert "ended span" not in caplog.text

    def test_pre_stream_api_error_ends_span(self, tracer, collecting_exporter):
        def failing_handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(401, json={"error": {"message": "invalid api key"}})

        client = BaseTracer.wrap(_make_sync_client(failing_handler))

        with pytest.raises(APIStatusError):
            client.responses.create(model="gpt-4o", input="hi", stream=True)

        spans = _api_spans(collecting_exporter)
        assert len(spans) == 1
        assert spans[0].status.status_code.name == "ERROR"
        assert spans[0].events and spans[0].events[0].name == "exception"

    def test_pre_stream_api_error_via_stream_helper_ends_span(
        self, tracer, collecting_exporter
    ):
        def failing_handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(500, json={"error": {"message": "server error"}})

        client = BaseTracer.wrap(_make_sync_client(failing_handler))

        with pytest.raises(APIStatusError):
            with client.responses.stream(model="gpt-4o", input="hi"):
                pass

        spans = _api_spans(collecting_exporter)
        assert len(spans) == 1
        assert spans[0].status.status_code.name == "ERROR"

    @pytest.mark.parametrize("how", ["close", "closing", "with"])
    def test_close_unread_stream_ends_span(
        self, tracer, collecting_exporter, caplog, how
    ):
        client = _make_sync_client(_make_sse_handler())
        wrap_responses_create_sync(client)

        stream = client.responses.create(model="gpt-4o", input="hi", stream=True)
        if how == "close":
            stream.close()
        elif how == "closing":
            with contextlib.closing(stream):
                pass
        else:
            with stream:
                pass

        assert len(_api_spans(collecting_exporter)) == 1
        assert "ended span" not in caplog.text

    @pytest.mark.parametrize("how", ["create", "partial_read"])
    def test_dropped_stream_ends_span_once(
        self, tracer, collecting_exporter, caplog, how
    ):
        client = _make_sync_client(_make_sse_handler())
        wrap_responses_create_sync(client)

        stream = client.responses.create(model="gpt-4o", input="hi", stream=True)
        if how == "partial_read":
            for event in stream:
                if event.type == "response.output_text.delta":
                    break
        del stream
        gc.collect()

        spans = _api_spans(collecting_exporter)
        assert len(spans) == 1
        if how == "partial_read":
            assert spans[0].attributes.get(AttributeKeys.GEN_AI_COMPLETION) == "Hel"
        assert "ended span" not in caplog.text

    def test_error_mid_stream_records_partial_text_and_error(
        self, tracer, collecting_exporter
    ):
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                stream=_FailingSyncSSE(),
            )

        client = _make_sync_client(handler)
        wrap_responses_create_sync(client)

        stream = client.responses.create(model="gpt-4o", input="hi", stream=True)
        with pytest.raises(httpx.ReadError):
            list(stream)

        spans = _api_spans(collecting_exporter)
        assert len(spans) == 1
        assert spans[0].status.status_code.name == "ERROR"
        assert spans[0].attributes.get(AttributeKeys.GEN_AI_COMPLETION) == "Hel"
        assert (
            spans[0].attributes.get(AttributeKeys.JUDGMENT_LLM_MODEL_NAME)
            == "gpt-4o-2024-08-06"
        )

    def test_close_from_another_thread_stops_reader(
        self, tracer, collecting_exporter, caplog
    ):
        body = _GatedSyncSSE()

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                stream=body,
            )

        client = _make_sync_client(handler)
        wrap_responses_create_sync(client)
        stream = client.responses.create(model="gpt-4o", input="hi", stream=True)

        chunks = []

        def read_all():
            chunks.extend(stream)

        reader = threading.Thread(target=read_all)
        reader.start()
        assert body.reading.wait(timeout=5)
        stream.close()
        body.release.set()
        reader.join(timeout=5)

        assert any(c.type == "response.output_text.delta" for c in chunks)
        spans = _api_spans(collecting_exporter)
        assert len(spans) == 1
        assert spans[0].attributes.get(AttributeKeys.GEN_AI_COMPLETION) == "Hel"
        assert "ended span" not in caplog.text

    def test_response_incomplete_records_usage_and_model(
        self, tracer, collecting_exporter
    ):
        client = _make_sync_client(
            _make_sse_handler(
                terminal_event="response.incomplete",
                incomplete_details={"reason": "max_output_tokens"},
            )
        )
        wrap_responses_create_sync(client)

        list(client.responses.create(model="gpt-4o", input="hi", stream=True))

        spans = _api_spans(collecting_exporter)
        assert len(spans) == 1
        attrs = spans[0].attributes
        assert attrs.get(AttributeKeys.GEN_AI_COMPLETION) == "Hello"
        assert attrs.get(AttributeKeys.JUDGMENT_LLM_MODEL_NAME) == "gpt-4o-2024-08-06"
        assert attrs.get(AttributeKeys.JUDGMENT_USAGE_NON_CACHED_INPUT_TOKENS) == 60
        assert attrs.get(AttributeKeys.JUDGMENT_USAGE_OUTPUT_TOKENS) == 25
        assert attrs.get(AttributeKeys.JUDGMENT_USAGE_CACHE_READ_INPUT_TOKENS) == 40

    def test_response_failed_sets_error_status_and_records_usage(
        self, tracer, collecting_exporter
    ):
        client = _make_sync_client(
            _make_sse_handler(
                terminal_event="response.failed",
                error={"code": "server_error", "message": "upstream failure"},
            )
        )
        wrap_responses_create_sync(client)

        list(client.responses.create(model="gpt-4o", input="hi", stream=True))

        spans = _api_spans(collecting_exporter)
        assert len(spans) == 1
        assert spans[0].status.status_code.name == "ERROR"
        assert spans[0].status.description == "upstream failure"
        assert spans[0].attributes.get(AttributeKeys.JUDGMENT_USAGE_OUTPUT_TOKENS) == 25

    def test_streaming_handles_none_cached_tokens_and_total_tokens(
        self, tracer, collecting_exporter, sync_openai_client
    ):
        chunks = [
            SimpleNamespace(type="response.output_text.delta", delta="Hi"),
            SimpleNamespace(
                type="response.completed",
                response=SimpleNamespace(
                    model="gpt-4o-mini-2024-07-18",
                    usage=SimpleNamespace(
                        input_tokens=20,
                        output_tokens=10,
                        total_tokens=None,
                        input_tokens_details=SimpleNamespace(cached_tokens=None),
                    ),
                ),
            ),
        ]
        sync_openai_client.responses.create = MagicMock(return_value=iter(chunks))
        wrap_responses_create_sync(sync_openai_client)

        list(
            sync_openai_client.responses.create(
                model="gpt-4o-mini", input="hi", stream=True
            )
        )

        spans = _api_spans(collecting_exporter)
        assert len(spans) == 1
        attrs = spans[0].attributes
        assert attrs.get(AttributeKeys.GEN_AI_COMPLETION) == "Hi"
        assert (
            attrs.get(AttributeKeys.JUDGMENT_LLM_MODEL_NAME) == "gpt-4o-mini-2024-07-18"
        )
        assert attrs.get(AttributeKeys.JUDGMENT_USAGE_NON_CACHED_INPUT_TOKENS) == 20
        assert attrs.get(AttributeKeys.JUDGMENT_USAGE_OUTPUT_TOKENS) == 10
        assert attrs.get(AttributeKeys.JUDGMENT_USAGE_CACHE_READ_INPUT_TOKENS) == 0

    def test_copy_does_not_recurse(self, tracer):
        client = _make_sync_client(_make_sse_handler())
        wrap_responses_create_sync(client)
        wrap_responses_stream_sync(client)

        stream = client.responses.create(model="gpt-4o", input="hi", stream=True)
        clone = copy.copy(stream)
        assert clone.response is stream.response
        stream.close()


class TestAsyncStreaming:
    @pytest.mark.asyncio
    async def test_streaming_records_completion_model_and_usage(
        self, tracer, collecting_exporter
    ):
        client = _make_async_client(_make_sse_handler())
        wrap_responses_create_async(client)

        async with await client.responses.create(
            model="gpt-4o", input="hi", stream=True
        ) as stream:
            assert stream.response.status_code == 200
            events = [e async for e in stream]

        assert any(e.type == "response.completed" for e in events)
        spans = _api_spans(collecting_exporter)
        assert len(spans) == 1
        attrs = spans[0].attributes
        assert attrs.get(AttributeKeys.GEN_AI_COMPLETION) == "Hello"
        assert attrs.get(AttributeKeys.JUDGMENT_LLM_MODEL_NAME) == "gpt-4o-2024-08-06"
        assert attrs.get(AttributeKeys.JUDGMENT_USAGE_NON_CACHED_INPUT_TOKENS) == 60
        assert attrs.get(AttributeKeys.JUDGMENT_USAGE_OUTPUT_TOKENS) == 25
        assert attrs.get(AttributeKeys.JUDGMENT_USAGE_CACHE_READ_INPUT_TOKENS) == 40
        assert attrs.get(AttributeKeys.JUDGMENT_USAGE_CACHE_CREATION_INPUT_TOKENS) == 0

    @pytest.mark.asyncio
    async def test_responses_stream_helper_works_and_records_span(
        self, tracer, collecting_exporter
    ):
        client = BaseTracer.wrap(_make_async_client(_make_sse_handler()))

        async with client.responses.stream(model="gpt-4o", input="hi") as stream:
            final = await stream.get_final_response()

        assert final.output_text == "Hello"
        spans = _api_spans(collecting_exporter)
        assert len(spans) == 1
        attrs = spans[0].attributes
        assert attrs.get(AttributeKeys.GEN_AI_COMPLETION) == "Hello"
        assert attrs.get(AttributeKeys.JUDGMENT_LLM_MODEL_NAME) == "gpt-4o-2024-08-06"
        assert attrs.get(AttributeKeys.JUDGMENT_USAGE_NON_CACHED_INPUT_TOKENS) == 60
        assert attrs.get(AttributeKeys.JUDGMENT_USAGE_OUTPUT_TOKENS) == 25

    @pytest.mark.asyncio
    @pytest.mark.parametrize("how", ["unread", "partial_read"])
    async def test_responses_stream_helper_early_exit_ends_span_immediately(
        self, tracer, collecting_exporter, caplog, how
    ):
        client = BaseTracer.wrap(_make_async_client(_make_sse_handler()))

        async with client.responses.stream(model="gpt-4o", input="hi") as stream:
            if how == "partial_read":
                async for event in stream:
                    if event.type == "response.output_text.delta":
                        break

        assert stream is not None
        spans = _api_spans(collecting_exporter)
        assert len(spans) == 1
        if how == "partial_read":
            assert spans[0].attributes.get(AttributeKeys.GEN_AI_COMPLETION) == "Hel"
        assert "ended span" not in caplog.text

    @pytest.mark.asyncio
    async def test_pre_stream_api_error_ends_span(self, tracer, collecting_exporter):
        def failing_handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                429, json={"error": {"message": "rate limit exceeded"}}
            )

        client = BaseTracer.wrap(_make_async_client(failing_handler))

        with pytest.raises(APIStatusError):
            await client.responses.create(model="gpt-4o", input="hi", stream=True)

        spans = _api_spans(collecting_exporter)
        assert len(spans) == 1
        assert spans[0].status.status_code.name == "ERROR"
        assert spans[0].events and spans[0].events[0].name == "exception"

    @pytest.mark.asyncio
    async def test_pre_stream_cancellation_ends_span(
        self, tracer, collecting_exporter, async_openai_client
    ):
        async def cancelled_create(*args, **kwargs):
            raise asyncio.CancelledError()

        async_openai_client.responses.create = cancelled_create
        wrap_responses_create_async(async_openai_client)

        with pytest.raises(asyncio.CancelledError):
            await async_openai_client.responses.create(
                model="gpt-4o", input="hi", stream=True
            )

        spans = _api_spans(collecting_exporter)
        assert len(spans) == 1

    @pytest.mark.asyncio
    @pytest.mark.parametrize("how", ["close", "aclose", "aclosing", "async_with"])
    async def test_close_unread_stream_ends_span(
        self, tracer, collecting_exporter, caplog, how
    ):
        client = _make_async_client(_make_sse_handler())
        wrap_responses_create_async(client)

        stream = await client.responses.create(model="gpt-4o", input="hi", stream=True)
        if how == "close":
            await stream.close()
        elif how == "aclose":
            await stream.aclose()
        elif how == "aclosing":
            async with contextlib.aclosing(stream):
                pass
        else:
            async with stream:
                pass

        assert len(_api_spans(collecting_exporter)) == 1
        assert "ended span" not in caplog.text

    @pytest.mark.asyncio
    @pytest.mark.parametrize("how", ["create", "partial_read"])
    async def test_dropped_stream_ends_span_once(
        self, tracer, collecting_exporter, caplog, how
    ):
        client = _make_async_client(_make_sse_handler())
        wrap_responses_create_async(client)

        stream = await client.responses.create(model="gpt-4o", input="hi", stream=True)
        if how == "partial_read":
            async for event in stream:
                if event.type == "response.output_text.delta":
                    break
        del stream
        gc.collect()
        for _ in range(3):
            await asyncio.sleep(0)

        spans = _api_spans(collecting_exporter)
        assert len(spans) == 1
        if how == "partial_read":
            assert spans[0].attributes.get(AttributeKeys.GEN_AI_COMPLETION) == "Hel"
        assert "ended span" not in caplog.text

    @pytest.mark.asyncio
    async def test_error_mid_stream_records_partial_text_and_error(
        self, tracer, collecting_exporter
    ):
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                stream=_FailingAsyncSSE(),
            )

        client = _make_async_client(handler)
        wrap_responses_create_async(client)

        stream = await client.responses.create(model="gpt-4o", input="hi", stream=True)
        with pytest.raises(httpx.ReadError):
            [e async for e in stream]

        spans = _api_spans(collecting_exporter)
        assert len(spans) == 1
        assert spans[0].status.status_code.name == "ERROR"
        assert spans[0].attributes.get(AttributeKeys.GEN_AI_COMPLETION) == "Hel"
        assert (
            spans[0].attributes.get(AttributeKeys.JUDGMENT_LLM_MODEL_NAME)
            == "gpt-4o-2024-08-06"
        )

    @pytest.mark.asyncio
    async def test_close_from_another_task_stops_reader(
        self, tracer, collecting_exporter, caplog
    ):
        body = _GatedAsyncSSE()

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                stream=body,
            )

        client = _make_async_client(handler)
        wrap_responses_create_async(client)
        stream = await client.responses.create(model="gpt-4o", input="hi", stream=True)

        async def read_all():
            return [e async for e in stream]

        reader = asyncio.create_task(read_all())
        await asyncio.wait_for(body.reading.wait(), timeout=5)
        await stream.close()
        body.release.set()
        chunks = await asyncio.wait_for(reader, timeout=5)

        assert any(c.type == "response.output_text.delta" for c in chunks)
        spans = _api_spans(collecting_exporter)
        assert len(spans) == 1
        assert spans[0].attributes.get(AttributeKeys.GEN_AI_COMPLETION) == "Hel"
        assert "ended span" not in caplog.text

    @pytest.mark.asyncio
    async def test_response_incomplete_records_usage_and_model(
        self, tracer, collecting_exporter
    ):
        client = _make_async_client(
            _make_sse_handler(
                terminal_event="response.incomplete",
                incomplete_details={"reason": "max_output_tokens"},
            )
        )
        wrap_responses_create_async(client)

        stream = await client.responses.create(model="gpt-4o", input="hi", stream=True)
        _ = [e async for e in stream]

        spans = _api_spans(collecting_exporter)
        assert len(spans) == 1
        attrs = spans[0].attributes
        assert attrs.get(AttributeKeys.GEN_AI_COMPLETION) == "Hello"
        assert attrs.get(AttributeKeys.JUDGMENT_LLM_MODEL_NAME) == "gpt-4o-2024-08-06"
        assert attrs.get(AttributeKeys.JUDGMENT_USAGE_NON_CACHED_INPUT_TOKENS) == 60
        assert attrs.get(AttributeKeys.JUDGMENT_USAGE_OUTPUT_TOKENS) == 25
        assert attrs.get(AttributeKeys.JUDGMENT_USAGE_CACHE_READ_INPUT_TOKENS) == 40

    @pytest.mark.asyncio
    async def test_copy_does_not_recurse(self, tracer):
        client = _make_async_client(_make_sse_handler())
        wrap_responses_create_async(client)
        wrap_responses_stream_async(client)

        stream = await client.responses.create(model="gpt-4o", input="hi", stream=True)
        clone = copy.copy(stream)
        assert clone.response is stream.response
        await stream.close()
