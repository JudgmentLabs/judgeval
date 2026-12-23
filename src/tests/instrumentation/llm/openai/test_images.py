from __future__ import annotations

from unittest.mock import MagicMock, AsyncMock
import pytest

from judgeval.instrumentation.llm.llm_openai.images import (
    wrap_images_generate_sync,
    wrap_images_generate_async,
)


class TestStreamingCallError:
    def test_sync_error_before_stream_ends_span(
        self, tracer, collecting_exporter, sync_openai_client
    ):
        sync_openai_client.images.generate = MagicMock(
            side_effect=RuntimeError("rate limited")
        )
        wrap_images_generate_sync(sync_openai_client)
        with pytest.raises(RuntimeError):
            sync_openai_client.images.generate(
                model="gpt-image-1", prompt="a cat", stream=True
            )
        spans = [s for s in collecting_exporter.spans if s.name == "OPENAI_API_CALL"]
        assert len(spans) == 1
        assert spans[0].status.status_code.name == "ERROR"

    @pytest.mark.asyncio
    async def test_async_error_before_stream_ends_span(
        self, tracer, collecting_exporter, async_openai_client
    ):
        async_openai_client.images.generate = AsyncMock(
            side_effect=RuntimeError("rate limited")
        )
        wrap_images_generate_async(async_openai_client)
        with pytest.raises(RuntimeError):
            await async_openai_client.images.generate(
                model="gpt-image-1", prompt="a cat", stream=True
            )
        spans = [s for s in collecting_exporter.spans if s.name == "OPENAI_API_CALL"]
        assert len(spans) == 1
        assert spans[0].status.status_code.name == "ERROR"
