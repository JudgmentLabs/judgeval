from __future__ import annotations

import json

import pytest
from unittest.mock import patch, MagicMock

from judgeval.judgment_attribute_keys import AttributeKeys
from judgeval.trace.tracer import Tracer
from judgeval.trace import ConversationObservation
from judgeval.trace.base_tracer import BaseTracer


class TestSpanCreation:
    def test_span_context_manager_creates_span(self, tracer, collecting_exporter):
        with BaseTracer.span("my-span"):
            pass
        assert any(s.name == "my-span" for s in collecting_exporter.spans)

    def test_span_records_exception_and_reraises(self, tracer, collecting_exporter):
        with pytest.raises(RuntimeError, match="boom"):
            with BaseTracer.span("err-span"):
                raise RuntimeError("boom")
        span = next(s for s in collecting_exporter.spans if s.name == "err-span")
        assert span.status.status_code.name == "ERROR"
        assert any(e.name == "exception" for e in span.events)

    def test_nested_spans_share_trace_id(self, tracer, collecting_exporter):
        with BaseTracer.start_as_current_span("parent"):
            with BaseTracer.start_as_current_span("child"):
                pass
        parent = next(s for s in collecting_exporter.spans if s.name == "parent")
        child = next(s for s in collecting_exporter.spans if s.name == "child")
        assert parent.context.trace_id == child.context.trace_id
        assert child.parent.span_id == parent.context.span_id

    def test_start_span_returns_usable_span(self, tracer, collecting_exporter):
        span = BaseTracer.start_span("manual")
        span.end()
        assert any(s.name == "manual" for s in collecting_exporter.spans)

    def test_get_current_span_inside_context(self, tracer):
        with BaseTracer.start_as_current_span("active"):
            span = BaseTracer.get_current_span()
            assert span.is_recording()


class TestAttributes:
    def test_set_attribute(self, tracer, collecting_exporter):
        with BaseTracer.start_as_current_span("attr"):
            BaseTracer.set_attribute("my.key", "value")
        span = next(s for s in collecting_exporter.spans if s.name == "attr")
        assert span.attributes["my.key"] == "value"

    def test_set_attributes_multiple(self, tracer, collecting_exporter):
        with BaseTracer.start_as_current_span("multi"):
            BaseTracer.set_attributes({"k1": "v1", "k2": "v2"})
        span = next(s for s in collecting_exporter.spans if s.name == "multi")
        assert span.attributes["k1"] == "v1"
        assert span.attributes["k2"] == "v2"

    def test_set_input_and_output(self, tracer, collecting_exporter):
        with BaseTracer.start_as_current_span("io"):
            BaseTracer.set_input({"q": "what?"})
            BaseTracer.set_output("answer")
        span = next(s for s in collecting_exporter.spans if s.name == "io")
        assert "q" in span.attributes[AttributeKeys.JUDGMENT_INPUT]
        assert "answer" in span.attributes[AttributeKeys.JUDGMENT_OUTPUT]

    def test_set_span_kind_llm(self, tracer, collecting_exporter):
        with BaseTracer.start_as_current_span("llm"):
            BaseTracer.set_llm_span()
        span = next(s for s in collecting_exporter.spans if s.name == "llm")
        assert span.attributes[AttributeKeys.JUDGMENT_SPAN_KIND] == "llm"

    def test_set_span_kind_tool(self, tracer, collecting_exporter):
        with BaseTracer.start_as_current_span("tool"):
            BaseTracer.set_tool_span()
        span = next(s for s in collecting_exporter.spans if s.name == "tool")
        assert span.attributes[AttributeKeys.JUDGMENT_SPAN_KIND] == "tool"

    def test_set_span_kind_general(self, tracer, collecting_exporter):
        with BaseTracer.start_as_current_span("general"):
            BaseTracer.set_general_span()
        span = next(s for s in collecting_exporter.spans if s.name == "general")
        assert span.attributes[AttributeKeys.JUDGMENT_SPAN_KIND] == "span"

    def test_record_llm_metadata(self, tracer, collecting_exporter):
        with BaseTracer.start_as_current_span("llm-meta"):
            BaseTracer.recordLLMMetadata(
                {
                    "model": "gpt-4",
                    "provider": "openai",
                    "non_cached_input_tokens": 10,
                    "output_tokens": 20,
                    "total_cost_usd": 0.001,
                }
            )
        span = next(s for s in collecting_exporter.spans if s.name == "llm-meta")
        assert span.attributes[AttributeKeys.JUDGMENT_LLM_MODEL_NAME] == "gpt-4"
        assert span.attributes[AttributeKeys.JUDGMENT_LLM_PROVIDER] == "openai"
        assert (
            span.attributes[AttributeKeys.JUDGMENT_USAGE_NON_CACHED_INPUT_TOKENS] == 10
        )
        assert span.attributes[AttributeKeys.JUDGMENT_USAGE_OUTPUT_TOKENS] == 20

    def test_set_conversation_observation(self, tracer, collecting_exporter):
        observation: ConversationObservation = {
            "conversation_id": "refund-4812",
            "model": "my-model",
            "input": [
                {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "text", "text": "Where is my order?"}],
                }
            ],
            "output": [
                {"type": "tool_call", "name": "lookup_order", "arguments": {"id": 1}}
            ],
        }
        with BaseTracer.start_as_current_span("model-call"):
            BaseTracer.set_conversation_observation(observation)
        span = next(s for s in collecting_exporter.spans if s.name == "model-call")
        recorded = span.attributes[AttributeKeys.JUDGMENT_CONVERSATION_OBSERVATION]
        assert json.loads(recorded) == observation


class TestContextPropagation:
    def test_set_customer_id_on_span(self, tracer, collecting_exporter):
        with BaseTracer.start_as_current_span("cust"):
            BaseTracer.set_customer_id("cust-001")
        span = next(s for s in collecting_exporter.spans if s.name == "cust")
        assert span.attributes[AttributeKeys.JUDGMENT_CUSTOMER_ID] == "cust-001"

    def test_set_session_id_on_span(self, tracer, collecting_exporter):
        with BaseTracer.start_as_current_span("sess"):
            BaseTracer.set_session_id("sess-abc")
        span = next(s for s in collecting_exporter.spans if s.name == "sess")
        assert span.attributes[AttributeKeys.JUDGMENT_SESSION_ID] == "sess-abc"

    def test_set_customer_user_id_on_span(self, tracer, collecting_exporter):
        with BaseTracer.start_as_current_span("cuid"):
            BaseTracer.set_customer_user_id("user-xyz")
        span = next(s for s in collecting_exporter.spans if s.name == "cuid")
        assert span.attributes[AttributeKeys.JUDGMENT_CUSTOMER_USER_ID] == "user-xyz"

    def test_customer_id_propagates_to_child(self, tracer, collecting_exporter):
        with BaseTracer.start_as_current_span("root"):
            BaseTracer.set_customer_id("cid")
            with BaseTracer.start_as_current_span("child"):
                pass
        child = next(s for s in collecting_exporter.spans if s.name == "child")
        assert child.attributes.get(AttributeKeys.JUDGMENT_CUSTOMER_ID) == "cid"

    def test_set_attributes_test_case_keys_propagate_to_children(
        self, tracer, collecting_exporter
    ):
        with BaseTracer.start_as_current_span("root"):
            BaseTracer.set_attributes(
                {
                    AttributeKeys.JUDGMENT_TEST_RUN_ID.value: "run-1",
                    AttributeKeys.JUDGMENT_TEST_CASE_ID.value: "case-1",
                }
            )
            with BaseTracer.start_as_current_span("child"):
                with BaseTracer.start_as_current_span("grandchild"):
                    pass
        with BaseTracer.start_as_current_span("next-trace"):
            pass
        spans = {s.name: s for s in collecting_exporter.spans}
        for name in ("root", "child", "grandchild"):
            assert spans[name].attributes[AttributeKeys.JUDGMENT_TEST_RUN_ID] == "run-1"
            assert (
                spans[name].attributes[AttributeKeys.JUDGMENT_TEST_CASE_ID] == "case-1"
            )
        assert AttributeKeys.JUDGMENT_TEST_RUN_ID not in spans["next-trace"].attributes

    def test_set_attributes_test_case_enum_keys_cross_process_boundary(
        self, tracer, collecting_exporter
    ):
        from judgeval.trace import propagation

        headers: dict = {}
        with BaseTracer.start_as_current_span("upstream"):
            BaseTracer.set_attributes(
                {
                    AttributeKeys.JUDGMENT_TEST_RUN_ID: "run-1",
                    AttributeKeys.JUDGMENT_TEST_CASE_ID: "case-1",
                }
            )
            propagation.inject(headers)
        assert "judgment.test.run_id=run-1" in headers["baggage"]
        assert "judgment.test.case_id=case-1" in headers["baggage"]
        with BaseTracer.continue_trace(headers):
            with BaseTracer.start_as_current_span("downstream"):
                pass
        downstream = next(
            s for s in collecting_exporter.spans if s.name == "downstream"
        )
        assert downstream.attributes[AttributeKeys.JUDGMENT_TEST_RUN_ID] == "run-1"
        assert downstream.attributes[AttributeKeys.JUDGMENT_TEST_CASE_ID] == "case-1"

    def test_set_attribute_test_case_keys_use_configured_serializer(
        self, tracer, collecting_exporter
    ):
        class CaseRef:
            def __init__(self, case_id: str):
                self.case_id = case_id

        tracer.serializer = lambda obj: obj.case_id if isinstance(obj, CaseRef) else ""
        with BaseTracer.start_as_current_span("root"):
            BaseTracer.set_attribute(
                AttributeKeys.JUDGMENT_TEST_CASE_ID.value, CaseRef("case-1")
            )
            with BaseTracer.start_as_current_span("child"):
                pass
        for span in collecting_exporter.spans:
            assert span.attributes[AttributeKeys.JUDGMENT_TEST_CASE_ID] == "case-1"

    def test_set_attribute_other_keys_stay_on_current_span(
        self, tracer, collecting_exporter
    ):
        with BaseTracer.start_as_current_span("root"):
            BaseTracer.set_attribute("user_tier", "premium")
            with BaseTracer.start_as_current_span("child"):
                pass
        child = next(s for s in collecting_exporter.spans if s.name == "child")
        assert "user_tier" not in child.attributes

    def test_set_propagating_baggage_key_noop_outside_span(self, tracer):
        BaseTracer._set_propagating_baggage_key("some.key", "val")

    def test_set_propagating_attribute_on_span(self, tracer, collecting_exporter):
        with BaseTracer.start_as_current_span("surface"):
            BaseTracer.set_propagating_attribute("luna.surface", "slack")
        span = next(s for s in collecting_exporter.spans if s.name == "surface")
        assert span.attributes["luna.surface"] == "slack"

    def test_set_propagating_attribute_propagates_to_child(
        self, tracer, collecting_exporter
    ):
        with BaseTracer.start_as_current_span("root"):
            BaseTracer.set_propagating_attribute("luna.surface", "platform")
            with BaseTracer.start_as_current_span("child"):
                pass
        child = next(s for s in collecting_exporter.spans if s.name == "child")
        assert child.attributes.get("luna.surface") == "platform"

    def test_set_propagating_attribute_rejects_reserved_prefix(
        self, tracer, collecting_exporter
    ):
        from judgeval.logger import judgeval_logger

        with patch.object(judgeval_logger, "warning") as warning_mock:
            with BaseTracer.start_as_current_span("reserved"):
                BaseTracer.set_propagating_attribute(
                    AttributeKeys.JUDGMENT_CUSTOMER_ID.value, "evil"
                )
        span = next(s for s in collecting_exporter.spans if s.name == "reserved")
        assert AttributeKeys.JUDGMENT_CUSTOMER_ID not in span.attributes
        warning_mock.assert_called_once()


class TestScopedContext:
    def test_sets_attributes_on_spans_created_inside_scope(
        self, tracer, collecting_exporter
    ):
        with Tracer.scoped_context(
            session_id="FT-347",
            customer_id="firetiger",
            customer_user_id="user-123",
            attributes={"firetiger.issue_number": "FT-347"},
        ):
            with BaseTracer.start_as_current_span("inside"):
                pass

        span = next(s for s in collecting_exporter.spans if s.name == "inside")
        assert span.attributes[AttributeKeys.JUDGMENT_SESSION_ID] == "FT-347"
        assert span.attributes[AttributeKeys.JUDGMENT_CUSTOMER_ID] == "firetiger"
        assert span.attributes[AttributeKeys.JUDGMENT_CUSTOMER_USER_ID] == "user-123"
        assert span.attributes["firetiger.issue_number"] == "FT-347"

    def test_sets_current_active_span_and_child_span(self, tracer, collecting_exporter):
        with BaseTracer.start_as_current_span("root"):
            with BaseTracer.scoped_context(session_id="session-1"):
                with BaseTracer.start_as_current_span("child"):
                    pass

        root = next(s for s in collecting_exporter.spans if s.name == "root")
        child = next(s for s in collecting_exporter.spans if s.name == "child")
        assert root.attributes[AttributeKeys.JUDGMENT_SESSION_ID] == "session-1"
        assert child.attributes[AttributeKeys.JUDGMENT_SESSION_ID] == "session-1"

    def test_context_does_not_leak_after_scope(self, tracer, collecting_exporter):
        with BaseTracer.scoped_context(session_id="scoped"):
            with BaseTracer.start_as_current_span("inside"):
                pass
        with BaseTracer.start_as_current_span("outside"):
            pass

        inside = next(s for s in collecting_exporter.spans if s.name == "inside")
        outside = next(s for s in collecting_exporter.spans if s.name == "outside")
        assert inside.attributes[AttributeKeys.JUDGMENT_SESSION_ID] == "scoped"
        assert AttributeKeys.JUDGMENT_SESSION_ID not in outside.attributes

    def test_nested_context_restores_outer_scope(self, tracer, collecting_exporter):
        with BaseTracer.scoped_context(session_id="outer"):
            with BaseTracer.start_as_current_span("outer-before"):
                pass
            with BaseTracer.scoped_context(session_id="inner"):
                with BaseTracer.start_as_current_span("inner"):
                    pass
            with BaseTracer.start_as_current_span("outer-after"):
                pass

        outer_before = next(
            s for s in collecting_exporter.spans if s.name == "outer-before"
        )
        inner = next(s for s in collecting_exporter.spans if s.name == "inner")
        outer_after = next(
            s for s in collecting_exporter.spans if s.name == "outer-after"
        )
        assert outer_before.attributes[AttributeKeys.JUDGMENT_SESSION_ID] == "outer"
        assert inner.attributes[AttributeKeys.JUDGMENT_SESSION_ID] == "inner"
        assert outer_after.attributes[AttributeKeys.JUDGMENT_SESSION_ID] == "outer"

    def test_context_restores_after_exception(self, tracer, collecting_exporter):
        with pytest.raises(RuntimeError, match="boom"):
            with BaseTracer.scoped_context(session_id="scoped"):
                with BaseTracer.start_as_current_span("inside"):
                    pass
                raise RuntimeError("boom")
        with BaseTracer.start_as_current_span("outside"):
            pass

        inside = next(s for s in collecting_exporter.spans if s.name == "inside")
        outside = next(s for s in collecting_exporter.spans if s.name == "outside")
        assert inside.attributes[AttributeKeys.JUDGMENT_SESSION_ID] == "scoped"
        assert AttributeKeys.JUDGMENT_SESSION_ID not in outside.attributes

    def test_arbitrary_attributes_are_serialized_and_invalid_entries_skipped(
        self, tracer, collecting_exporter
    ):
        with BaseTracer.scoped_context(
            attributes={
                "payload": {"issue": "FT-347"},
                "count": 3,
                "": "skip-empty-key",
                "skip.none": None,
            },
        ):
            with BaseTracer.start_as_current_span("serialized"):
                pass

        span = next(s for s in collecting_exporter.spans if s.name == "serialized")
        assert span.attributes["payload"] == '{"issue":"FT-347"}'
        assert span.attributes["count"] == 3
        assert "" not in span.attributes
        assert "skip.none" not in span.attributes


class TestLinkedTraceTracing:
    def test_start_linked_trace_creates_linked_root_trace(
        self, tracer, collecting_exporter
    ):
        with BaseTracer.start_as_current_span("parent"):
            with BaseTracer.start_linked_trace("child-root"):
                pass

        parent = next(s for s in collecting_exporter.spans if s.name == "parent")
        marker = next(
            s
            for s in collecting_exporter.spans
            if s.name == "child-root" and s.context.trace_id == parent.context.trace_id
        )
        child = next(
            s
            for s in collecting_exporter.spans
            if s.name == "child-root" and s.context.trace_id != parent.context.trace_id
        )

        assert parent.context.trace_id != child.context.trace_id
        assert marker.parent is not None
        assert marker.parent.span_id == parent.context.span_id
        assert child.parent is None
        assert len(child.links) == 1
        assert child.links[0].context.trace_id == marker.context.trace_id
        assert child.links[0].context.span_id == marker.context.span_id
        assert len(marker.links) == 1
        assert marker.links[0].context.trace_id == child.context.trace_id
        assert marker.links[0].context.span_id == child.context.span_id
        assert marker.attributes[AttributeKeys.JUDGMENT_LINK_TARGET_TRACE_ID] == format(
            child.context.trace_id, "032x"
        )
        assert marker.attributes[AttributeKeys.JUDGMENT_LINK_TARGET_SPAN_ID] == format(
            child.context.span_id, "016x"
        )
        assert child.attributes[AttributeKeys.JUDGMENT_LINK_SOURCE_TRACE_ID] == format(
            marker.context.trace_id, "032x"
        )
        assert child.attributes[AttributeKeys.JUDGMENT_LINK_SOURCE_SPAN_ID] == format(
            marker.context.span_id, "016x"
        )

    def test_start_linked_trace_emits_deprecation_warning(self, tracer):
        from judgeval.trace.base_tracer import LINKED_TRACE_DEPRECATION

        with pytest.warns(DeprecationWarning) as caught:
            with BaseTracer.start_as_current_span("parent"):
                with BaseTracer.start_linked_trace("child-root"):
                    pass

        assert [str(w.message) for w in caught] == [LINKED_TRACE_DEPRECATION]
        assert caught[0].filename == __file__

    def test_start_linked_trace_propagates_baggage(self, tracer, collecting_exporter):
        with BaseTracer.start_as_current_span("parent"):
            BaseTracer.set_customer_id("cust-123")
            BaseTracer.set_session_id("sess-123")
            with BaseTracer.start_linked_trace("child-root"):
                pass

        child = next(s for s in collecting_exporter.spans if s.name == "child-root")
        assert child.attributes[AttributeKeys.JUDGMENT_CUSTOMER_ID] == "cust-123"
        assert child.attributes[AttributeKeys.JUDGMENT_SESSION_ID] == "sess-123"

    def test_start_linked_trace_without_parent_logs_and_noops(self, tracer):
        from judgeval.logger import judgeval_logger

        with patch.object(judgeval_logger, "warning") as warning_mock:
            with BaseTracer.start_linked_trace("child-root") as span:
                assert not span.is_recording()

        warning_mock.assert_called_once()

    def test_start_linked_trace_root_creation_failure_logs_and_noops(
        self, tracer, collecting_exporter
    ):
        from judgeval.logger import judgeval_logger
        from judgeval.trace.judgment_tracer_provider import ProxyTracer

        original_start_span = ProxyTracer.start_span
        invocation_span = None
        call_count = 0

        def failing_start_span(self, *args, **kwargs):
            nonlocal invocation_span, call_count
            call_count += 1
            if call_count == 1:
                invocation_span = original_start_span(self, *args, **kwargs)
                return invocation_span
            raise RuntimeError("child creation failed")

        with patch.object(judgeval_logger, "warning") as warning_mock:
            with BaseTracer.start_as_current_span("parent"):
                with patch.object(
                    ProxyTracer,
                    "start_span",
                    autospec=True,
                    side_effect=failing_start_span,
                ):
                    with BaseTracer.start_linked_trace("child-root") as span:
                        assert not span.is_recording()

        assert invocation_span is not None
        assert not invocation_span.is_recording()
        warning_mock.assert_called_once()
        assert any(s.name == "child-root" for s in collecting_exporter.spans)


class TestGuardBranches:
    def test_set_attribute_noop_outside_span(self, tracer):
        BaseTracer.set_attribute("key", "value")

    def test_set_attribute_noop_empty_key(self, tracer):
        with BaseTracer.start_as_current_span("s"):
            BaseTracer.set_attribute("", "value")

    def test_set_attribute_noop_none_value(self, tracer):
        with BaseTracer.start_as_current_span("s"):
            BaseTracer.set_attribute("key", None)

    def test_set_attributes_noop_when_none(self, tracer):
        BaseTracer.set_attributes(None)

    def test_set_span_kind_noop_when_none(self, tracer):
        with BaseTracer.start_as_current_span("s"):
            BaseTracer.set_span_kind(None)

    def test_record_llm_metadata_noop_outside_span(self, tracer):
        BaseTracer.recordLLMMetadata({"model": "gpt-4"})

    def test_record_llm_metadata_cache_fields(self, tracer, collecting_exporter):
        with BaseTracer.start_as_current_span("llm-cache"):
            BaseTracer.recordLLMMetadata(
                {
                    "cache_read_input_tokens": 5,
                    "cache_creation_input_tokens": 3,
                }
            )
        span = next(s for s in collecting_exporter.spans if s.name == "llm-cache")
        assert (
            span.attributes[AttributeKeys.JUDGMENT_USAGE_CACHE_READ_INPUT_TOKENS] == 5
        )
        assert (
            span.attributes[AttributeKeys.JUDGMENT_USAGE_CACHE_CREATION_INPUT_TOKENS]
            == 3
        )


class TestLifecycle:
    def test_force_flush(self, tracer):
        result = BaseTracer.force_flush()
        assert isinstance(result, bool)

    def test_shutdown(self, tracer):
        BaseTracer.shutdown()

    def test_register_otel_instrumentation(self, tracer):
        from unittest.mock import MagicMock

        instrumentor = MagicMock()
        instrumentor.instrument = MagicMock()
        BaseTracer.registerOTELInstrumentation(instrumentor)
        instrumentor.instrument.assert_called_once()


class TestGetCurrentTraceAndSpanId:
    def test_returns_none_outside_span(self, tracer):
        result = BaseTracer._get_current_trace_and_span_id()
        assert result is None

    def test_returns_ids_inside_span(self, tracer):
        with BaseTracer.start_as_current_span("s"):
            result = BaseTracer._get_current_trace_and_span_id()
        assert result is not None
        trace_id, span_id = result
        assert len(trace_id) == 32
        assert len(span_id) == 16

    def test_returns_none_when_context_not_valid(self, tracer):
        from opentelemetry.trace import SpanContext, TraceFlags, NonRecordingSpan

        invalid_ctx = SpanContext(
            trace_id=0x1234567890ABCDEF1234567890ABCDEF,
            span_id=0x1234567890ABCDEF,
            is_remote=False,
            trace_flags=TraceFlags(0),
        )
        mock_span = NonRecordingSpan(invalid_ctx)
        with patch.object(
            BaseTracer._get_proxy_provider(),
            "get_current_span",
            return_value=mock_span,
        ):
            pass

        with patch(
            "judgeval.trace.base_tracer.BaseTracer._get_proxy_provider"
        ) as mock_proxy:
            mock_instance = MagicMock()
            mock_proxy.return_value = mock_instance
            mock_recording_span = MagicMock()
            mock_recording_span.is_recording.return_value = True
            mock_recording_span.get_span_context.return_value = invalid_ctx
            mock_instance.get_current_span.return_value = mock_recording_span
            result = BaseTracer._get_current_trace_and_span_id()
        assert result is None


class TestEmitPartial:
    def test_noop_without_active_tracer(self, _reset_provider):
        BaseTracer._emit_partial()


class TestTag:
    def test_tag_enqueues_with_client(self, tracer, collecting_exporter):
        from unittest.mock import MagicMock, patch

        tracer._client = MagicMock()
        tracer._client.post_projects_traces_by_trace_id_tags = MagicMock()
        tracer.project_id = "proj-123"

        with patch("judgeval.trace.base_tracer.bg_enqueue") as mock_enqueue:
            with BaseTracer.start_as_current_span("tag-span"):
                BaseTracer.tag("release-v1")
            mock_enqueue.assert_called_once()
            fn = mock_enqueue.call_args[0][0]
            fn()

        tracer._client.post_projects_traces_by_trace_id_tags.assert_called_once()
        _, kwargs = tracer._client.post_projects_traces_by_trace_id_tags.call_args
        assert "release-v1" in kwargs["payload"]["tags"]

    def test_tag_list_of_strings(self, tracer):
        from unittest.mock import MagicMock, patch

        tracer._client = MagicMock()
        tracer.project_id = "proj-123"

        with patch("judgeval.trace.base_tracer.bg_enqueue") as mock_enqueue:
            with BaseTracer.start_as_current_span("s"):
                BaseTracer.tag(["a", "b"])
            mock_enqueue.assert_called_once()

    def test_tag_noop_without_tracer(self):
        BaseTracer.tag("my-tag")

    def test_tag_noop_empty_list(self, tracer):
        with patch("judgeval.trace.base_tracer.bg_enqueue") as mock_enqueue:
            with BaseTracer.start_as_current_span("s"):
                BaseTracer.tag([])
            mock_enqueue.assert_not_called()

    def test_tag_noop_when_no_client(self, tracer):
        tracer.project_id = "proj-123"
        tracer._client = None

        with patch("judgeval.trace.base_tracer.bg_enqueue") as mock_enqueue:
            with BaseTracer.start_as_current_span("s"):
                BaseTracer.tag("my-tag")
            mock_enqueue.assert_not_called()

    def test_tag_noop_when_ids_none(self, tracer):
        tracer.project_id = "proj-123"
        tracer._client = MagicMock()

        with patch(
            "judgeval.trace.base_tracer.BaseTracer._get_current_trace_and_span_id",
            return_value=None,
        ):
            with patch("judgeval.trace.base_tracer.bg_enqueue") as mock_enqueue:
                with BaseTracer.start_as_current_span("s"):
                    BaseTracer.tag("my-tag")
                mock_enqueue.assert_not_called()


class TestAsyncEvaluate:
    def test_async_evaluate_noop_without_tracer(self):
        BaseTracer.async_evaluate("my-judge")

    def test_async_evaluate_noop_without_active_span(self, tracer):
        tracer.project_id = "proj-123"
        BaseTracer.async_evaluate("my-judge")

    def test_async_evaluate_sets_pending_attribute(self, tracer, collecting_exporter):
        import json

        tracer.project_id = "proj-123"

        with BaseTracer.start_as_current_span("eval-span"):
            BaseTracer.async_evaluate("my-judge", example={"input": "q", "output": "a"})

        span = next(s for s in collecting_exporter.spans if s.name == "eval-span")
        raw = span.attributes.get(AttributeKeys.JUDGMENT_PENDING_TRACE_EVAL)
        assert raw is not None
        evals = json.loads(raw)
        assert len(evals) == 1
        assert evals[0]["judges"][0]["name"] == "my-judge"
