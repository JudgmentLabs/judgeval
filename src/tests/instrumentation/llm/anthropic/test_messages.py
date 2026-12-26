from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, AsyncMock
import httpx
import pytest
from anthropic import Anthropic, AsyncAnthropic
from anthropic.types import MessageDeltaUsage

from judgeval.judgment_attribute_keys import AttributeKeys
from judgeval.instrumentation.llm.llm_anthropic.messages import (
    _extract_anthropic_tokens,
    wrap_messages_create_sync,
    wrap_messages_create_async,
)
from tests.instrumentation.llm.anthropic.conftest import make_message


class TestSyncNonStreaming:
    def test_creates_span(self, tracer, collecting_exporter, sync_anthropic_client):
        msg = make_message()
        sync_anthropic_client.messages.create = MagicMock(return_value=msg)
        wrap_messages_create_sync(sync_anthropic_client)
        sync_anthropic_client.messages.create(
            model="claude-3-5-sonnet-latest", messages=[], max_tokens=100
        )
        assert any(s.name == "ANTHROPIC_API_CALL" for s in collecting_exporter.spans)

    def test_span_has_llm_kind(
        self, tracer, collecting_exporter, sync_anthropic_client
    ):
        msg = make_message()
        sync_anthropic_client.messages.create = MagicMock(return_value=msg)
        wrap_messages_create_sync(sync_anthropic_client)
        sync_anthropic_client.messages.create(
            model="claude-3-5-sonnet-latest", messages=[], max_tokens=100
        )
        span = next(
            s for s in collecting_exporter.spans if s.name == "ANTHROPIC_API_CALL"
        )
        assert span.attributes.get(AttributeKeys.JUDGMENT_SPAN_KIND) == "llm"

    def test_records_token_usage(
        self, tracer, collecting_exporter, sync_anthropic_client
    ):
        msg = make_message(input_tokens=12, output_tokens=7)
        sync_anthropic_client.messages.create = MagicMock(return_value=msg)
        wrap_messages_create_sync(sync_anthropic_client)
        sync_anthropic_client.messages.create(
            model="claude-3-5-sonnet-latest", messages=[], max_tokens=100
        )
        span = next(
            s for s in collecting_exporter.spans if s.name == "ANTHROPIC_API_CALL"
        )
        assert (
            span.attributes.get(AttributeKeys.JUDGMENT_USAGE_NON_CACHED_INPUT_TOKENS)
            == 12
        )
        assert span.attributes.get(AttributeKeys.JUDGMENT_USAGE_OUTPUT_TOKENS) == 7

    def test_error_sets_error_status(
        self, tracer, collecting_exporter, sync_anthropic_client
    ):
        sync_anthropic_client.messages.create = MagicMock(
            side_effect=RuntimeError("api error")
        )
        wrap_messages_create_sync(sync_anthropic_client)
        with pytest.raises(RuntimeError):
            sync_anthropic_client.messages.create(
                model="claude-3-5-sonnet-latest", messages=[], max_tokens=100
            )
        span = next(
            s for s in collecting_exporter.spans if s.name == "ANTHROPIC_API_CALL"
        )
        assert span.status.status_code.name == "ERROR"

    def test_returns_result(self, tracer, sync_anthropic_client):
        msg = make_message()
        sync_anthropic_client.messages.create = MagicMock(return_value=msg)
        wrap_messages_create_sync(sync_anthropic_client)
        result = sync_anthropic_client.messages.create(
            model="claude-3-5-sonnet-latest", messages=[], max_tokens=100
        )
        assert result is msg


class TestAsyncNonStreaming:
    @pytest.mark.asyncio
    async def test_creates_span(
        self, tracer, collecting_exporter, async_anthropic_client
    ):
        msg = make_message()
        async_anthropic_client.messages.create = AsyncMock(return_value=msg)
        wrap_messages_create_async(async_anthropic_client)
        await async_anthropic_client.messages.create(
            model="claude-3-5-sonnet-latest", messages=[], max_tokens=100
        )
        assert any(s.name == "ANTHROPIC_API_CALL" for s in collecting_exporter.spans)

    @pytest.mark.asyncio
    async def test_error_sets_error_status(
        self, tracer, collecting_exporter, async_anthropic_client
    ):
        async_anthropic_client.messages.create = AsyncMock(
            side_effect=RuntimeError("fail")
        )
        wrap_messages_create_async(async_anthropic_client)
        with pytest.raises(RuntimeError):
            await async_anthropic_client.messages.create(
                model="claude-3-5-sonnet-latest", messages=[], max_tokens=100
            )
        span = next(
            s for s in collecting_exporter.spans if s.name == "ANTHROPIC_API_CALL"
        )
        assert span.status.status_code.name == "ERROR"


_SSE = (
    'event: message_start\ndata: {"type":"message_start","message":{"id":"m1","type":"message","role":"assistant","content":[],"model":"claude-3-5-sonnet-latest","stop_reason":null,"stop_sequence":null,"usage":{"input_tokens":120,"output_tokens":5,"cache_read_input_tokens":30,"cache_creation_input_tokens":15}}}\n\n'
    'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Hi"}}\n\n'
    'event: message_delta\ndata: {"type":"message_delta","delta":{"stop_reason":"end_turn","stop_sequence":null},"usage":{"output_tokens":42}}\n\n'
    'event: message_stop\ndata: {"type":"message_stop"}\n\n'
)
_HTTP = httpx.MockTransport(
    lambda _: httpx.Response(
        200, headers={"content-type": "text/event-stream"}, text=_SSE
    )
)
_REQ: dict = {"model": "m", "messages": [], "max_tokens": 1, "stream": True}


def _tokens(exp):
    a = next(s for s in exp.spans if s.name == "ANTHROPIC_API_CALL").attributes
    ks = ("NON_CACHED_INPUT", "OUTPUT", "CACHE_READ_INPUT", "CACHE_CREATION_INPUT")
    return [a[getattr(AttributeKeys, f"JUDGMENT_USAGE_{k}_TOKENS")] for k in ks]


class TestStreamingTokenUsage:
    def test_sync_and_legacy_delta(
        self, tracer, collecting_exporter, sync_anthropic_client
    ):
        got = _extract_anthropic_tokens(MessageDeltaUsage(output_tokens=42))
        assert got == (0, 42, 0, 0)
        legacy = SimpleNamespace(output_tokens=19)
        assert _extract_anthropic_tokens(legacy) == (0, 19, 0, 0)  # type: ignore[arg-type]
        cli = Anthropic(api_key="k", http_client=httpx.Client(transport=_HTTP))
        wrap_messages_create_sync(cli)
        list(cli.messages.create(**_REQ))
        assert _tokens(collecting_exporter) == [120, 42, 30, 15]
        collecting_exporter.spans.clear()
        start = SimpleNamespace(
            type="message_start", message=make_message(input_tokens=80, output_tokens=3)
        )
        delta = SimpleNamespace(
            type="message_delta", usage=SimpleNamespace(output_tokens=37)
        )
        sync_anthropic_client.messages.create = MagicMock(
            return_value=iter([start, delta])
        )
        wrap_messages_create_sync(sync_anthropic_client)
        list(sync_anthropic_client.messages.create(**_REQ))
        assert _tokens(collecting_exporter) == [80, 37, 0, 0]

    @pytest.mark.asyncio
    async def test_async_streaming(self, tracer, collecting_exporter):
        cli = AsyncAnthropic(
            api_key="k", http_client=httpx.AsyncClient(transport=_HTTP)
        )
        wrap_messages_create_async(cli)
        async for _ in await cli.messages.create(**_REQ):
            pass
        assert _tokens(collecting_exporter) == [120, 42, 30, 15]
