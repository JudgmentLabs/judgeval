from __future__ import annotations

import asyncio
from unittest.mock import MagicMock, AsyncMock
import pytest

from judgeval.instrumentation.llm.llm_anthropic.messages import (
    wrap_messages_create_sync,
    wrap_messages_create_async,
)


class TestStreamingCallError:
    def test_sync_error_before_stream_ends_span(
        self, tracer, collecting_exporter, sync_anthropic_client
    ):
        sync_anthropic_client.messages.create = MagicMock(
            side_effect=RuntimeError("rate limited")
        )
        wrap_messages_create_sync(sync_anthropic_client)
        with pytest.raises(RuntimeError):
            sync_anthropic_client.messages.create(
                model="claude-3-5-sonnet-latest",
                messages=[],
                max_tokens=100,
                stream=True,
            )
        spans = [s for s in collecting_exporter.spans if s.name == "ANTHROPIC_API_CALL"]
        assert len(spans) == 1
        assert spans[0].status.status_code.name == "ERROR"

    def test_sync_stream_span_ends_after_iteration_not_before(
        self, tracer, collecting_exporter, sync_anthropic_client
    ):
        sync_anthropic_client.messages.create = MagicMock(return_value=iter([]))
        wrap_messages_create_sync(sync_anthropic_client)
        stream = sync_anthropic_client.messages.create(
            model="claude-3-5-sonnet-latest",
            messages=[],
            max_tokens=100,
            stream=True,
        )
        assert not any(
            s.name == "ANTHROPIC_API_CALL" for s in collecting_exporter.spans
        )
        list(stream)
        spans = [s for s in collecting_exporter.spans if s.name == "ANTHROPIC_API_CALL"]
        assert len(spans) == 1

    @pytest.mark.asyncio
    async def test_async_error_before_stream_ends_span(
        self, tracer, collecting_exporter, async_anthropic_client
    ):
        async_anthropic_client.messages.create = AsyncMock(
            side_effect=RuntimeError("rate limited")
        )
        wrap_messages_create_async(async_anthropic_client)
        with pytest.raises(RuntimeError):
            await async_anthropic_client.messages.create(
                model="claude-3-5-sonnet-latest",
                messages=[],
                max_tokens=100,
                stream=True,
            )
        spans = [s for s in collecting_exporter.spans if s.name == "ANTHROPIC_API_CALL"]
        assert len(spans) == 1
        assert spans[0].status.status_code.name == "ERROR"

    @pytest.mark.asyncio
    async def test_async_cancelled_before_stream_ends_span(
        self, tracer, collecting_exporter, async_anthropic_client
    ):
        async_anthropic_client.messages.create = AsyncMock(
            side_effect=asyncio.CancelledError()
        )
        wrap_messages_create_async(async_anthropic_client)
        with pytest.raises(asyncio.CancelledError):
            await async_anthropic_client.messages.create(
                model="claude-3-5-sonnet-latest",
                messages=[],
                max_tokens=100,
                stream=True,
            )
        spans = [s for s in collecting_exporter.spans if s.name == "ANTHROPIC_API_CALL"]
        assert len(spans) == 1
