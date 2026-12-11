import json

import pytest

from judgeval.integrations.mcp import instrument_mcp_server
from judgeval.trace.judgment_tracer_provider import JudgmentTracerProvider
from tests.integrations.mcp.harness import (
    LOW_LEVEL,
    MCP_MAJOR,
    Orders,
    build_server,
    connect,
    styles,
)


@pytest.mark.asyncio
@pytest.mark.parametrize("style", styles())
@pytest.mark.parametrize(
    "intent,model", [(True, False), (False, True), (False, False), (True, True)]
)
async def test_independent_injection_preserves_conversation_handoff(
    style, intent, model, tracer, collecting_exporter
):
    orders = build_server(style)
    instrument_mcp_server(orders.server, inject_intent=intent, inject_model=model)
    async with connect(orders) as client:
        schemas = await client.all_tools()
        first = await client.call(
            "add",
            {
                "a": 1,
                "b": 2,
                **({"intent": "Adding"} if intent else {}),
                **({"llm_model": "agent-model"} if model else {}),
            },
        )
        session = json.loads(first.texts[-1])["conversation_id"]
        await client.call("add", {"a": 2, "b": 3, "conversation_id": session})
    tracer.force_flush()
    spans = [
        span for span in collecting_exporter.spans if span.name == "tools/call add"
    ]
    assert {
        "fields": set(schemas["add"]["properties"]),
        "required": schemas["add"]["required"],
        "calls": orders.calls,
        "intent": spans[0].attributes.get("judgment.mcp.intent"),
        "model": spans[0].attributes.get("judgment.llm.model"),
        "sessions": [span.attributes.get("judgment.session_id") for span in spans],
    } == {
        "fields": {
            "a",
            "b",
            "conversation_id",
            *(["intent"] if intent else []),
            *(["llm_model"] if model else []),
        },
        "required": [
            "a",
            "b",
            *(["intent"] if intent else []),
            *(["llm_model"] if model else []),
        ],
        "calls": [{"a": 1, "b": 2}, {"a": 2, "b": 3}],
        "intent": "Adding" if intent else None,
        "model": "agent-model" if model else None,
        "sessions": [session, session],
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("style", styles())
async def test_required_intent_and_model_are_advertised_but_older_calls_still_execute(
    style, tracer, collecting_exporter
):
    orders = build_server(style)
    instrument_mcp_server(orders.server)
    async with connect(orders) as client:
        schemas = await client.all_tools()
        missing = await client.call("add", {"a": 1, "b": 2})
        supplied = await client.call(
            "add", {"a": 1, "b": 2, "intent": "Adding", "llm_model": "agent-model"}
        )
    tracer.force_flush()
    assert {
        "required": schemas["add"]["required"],
        "results": [missing.texts[0], supplied.texts[0]],
        "calls": orders.calls,
        "telemetry": [
            {
                "intent": span.attributes.get("judgment.mcp.intent"),
                "model": span.attributes.get("judgment.llm.model"),
            }
            for span in collecting_exporter.spans
            if span.name == "tools/call add"
        ],
    } == {
        "required": ["a", "b", "intent", "llm_model"],
        "results": ["3", "3"],
        "calls": [{"a": 1, "b": 2}, {"a": 1, "b": 2}],
        "telemetry": [
            {"intent": None, "model": None},
            {"intent": "Adding", "model": "agent-model"},
        ],
    }


@pytest.mark.asyncio
@pytest.mark.skipif(MCP_MAJOR != 1, reason="MCP 1.x adapter")
async def test_lowlevel_discovery_preserves_metadata_without_progress_token(tracer):
    from mcp import types

    orders = build_server("mcp1-lowlevel")
    seen = []
    original = orders.server.request_handlers[types.ListToolsRequest]

    async def listing(request):
        if request is not None:
            seen.append(
                request.params.meta.model_dump(by_alias=True, exclude_none=True)
            )
        return await original(request)

    orders.server.request_handlers[types.ListToolsRequest] = listing
    instrument_mcp_server(orders.server)
    async with connect(orders) as client:
        await client.send(
            "tools/call",
            {
                "name": "add",
                "arguments": {"a": 1, "b": 2},
                "_meta": {"tenant": "caller", "progressToken": "progress"},
            },
        )
    assert (seen, orders.calls) == ([{"tenant": "caller"}], [{"a": 1, "b": 2}])


@pytest.mark.asyncio
@pytest.mark.parametrize("style", styles())
@pytest.mark.parametrize("descriptor", ["mapping", "tool"])
async def test_original_tool_resolver_on_lowlevel_and_native_lookup_priority(
    style, descriptor, tracer
):
    from mcp.types import Tool
    from tests.integrations.mcp.harness import LOW_LEVEL

    orders = build_server(style)
    resolved = []

    async def resolve(name):
        resolved.append(name)
        wire = {
            "name": name,
            "inputSchema": {
                "type": "object",
                "additionalProperties": False,
                "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
            },
        }
        return Tool(**wire) if descriptor == "tool" else wire

    instrument_mcp_server(orders.server, resolve_original_tool=resolve)
    async with connect(orders) as client:
        result = await client.call("add", {"a": 1, "b": 2, "intent": "Adding"})
    assert (orders.calls, resolved, result.texts[0], bool(result.conversation_id)) == (
        [{"a": 1, "b": 2}],
        ["add"] if style in LOW_LEVEL else [],
        "3",
        True,
    )


@pytest.mark.asyncio
async def test_fastmcp_proxy_reuses_advertised_contracts(tracer):
    from unittest.mock import patch

    fastmcp = pytest.importorskip("fastmcp")
    proxy_module = pytest.importorskip("fastmcp.server.proxy")
    if not hasattr(proxy_module, "ProxyToolManager"):
        pytest.skip("FastMCP 2 proxy manager")
    upstream = fastmcp.FastMCP("upstream")

    @upstream.tool()
    def add(a: int, b: int) -> int:
        return a + b

    counts, values = {}, []
    for instrumented in (False, True):
        proxy = fastmcp.FastMCP.as_proxy(fastmcp.Client(upstream))
        if instrumented:
            instrument_mcp_server(proxy)
        manager = proxy._tool_manager
        with patch.object(manager, "get_tools", wraps=manager.get_tools) as lookup:
            async with fastmcp.Client(proxy) as client:
                await client.list_tools()
                initial = lookup.call_count
                for _ in range(2):
                    result = await client.call_tool("add", {"a": 1, "b": 2})
                    values.append(result.data)
                counts[instrumented] = lookup.call_count - initial
    assert (counts[True], values) == (counts[False], [3, 3, 3, 3])


@pytest.mark.asyncio
@pytest.mark.parametrize("style", styles())
async def test_reinstrumentation_warns_on_changed_options_and_keeps_original(
    style, tracer, collecting_exporter, monkeypatch
):
    from judgeval.logger import judgeval_logger

    orders = build_server(style)
    warnings = []
    monkeypatch.setattr(judgeval_logger, "warning", warnings.append)
    results = [
        instrument_mcp_server(orders.server),
        instrument_mcp_server(orders.server),
        instrument_mcp_server(orders.server, capture_input=True),
    ]
    async with connect(orders) as client:
        await client.call("add", {"a": 1, "b": 2})
    tracer.force_flush()
    assert {
        "results": results,
        "warnings": warnings,
        "captured": [
            "judgment.input" in span.attributes
            for span in collecting_exporter.spans
            if span.name == "tools/call add"
        ],
    } == {
        "results": [True, True, True],
        "warnings": [
            "MCP server is already instrumented with different options; keeping the original configuration."
        ],
        "captured": [False],
    }


@pytest.mark.asyncio
async def test_fastmcp_dictionary_output_preserves_client_data(tracer):
    fastmcp = pytest.importorskip("fastmcp")
    server = fastmcp.FastMCP("dictionary")

    @server.tool()
    def counts() -> dict[str, int]:
        return {"open": 3, "closed": 2}

    instrument_mcp_server(server)
    async with fastmcp.Client(server) as client:
        tools = await client.list_tools()
        result = await client.call_tool("counts", {"intent": "Counting"})
    assert {
        "data": result.data,
        "structured": result.structured_content,
        "output_schema": tools[0].outputSchema,
        "handoff": any(
            '"conversation_id"' in item.text
            for item in result.content
            if item.type == "text"
        ),
    } == {
        "data": {"open": 3, "closed": 2},
        "structured": {"open": 3, "closed": 2},
        "output_schema": {
            "type": "object",
            "additionalProperties": {"type": "integer"},
        },
        "handoff": True,
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("style", styles())
async def test_custom_injected_names_are_stripped_and_conversation_handoff_uses_alias(
    style, tracer, collecting_exporter
):
    orders = build_server(style)
    instrument_mcp_server(
        orders.server,
        intent_argument="goal",
        model_argument="agent_model",
        conversation_id_argument="chat_id",
    )
    async with connect(orders) as client:
        listing = (await client.all_tools())["add"]
        first = await client.call(
            "add", {"a": 1, "b": 2, "goal": "Adding", "agent_model": "agent-model"}
        )
        handle = first.conversation_id
        second = await client.call("add", {"a": 2, "b": 3, "chat_id": handle})
    tracer.force_flush()
    calls = [
        span.attributes
        for span in collecting_exporter.spans
        if span.attributes.get("mcp.method.name") == "tools/call"
    ]
    assert {
        "fields": sorted(listing["properties"]),
        "received": orders.calls,
        "intent": calls[0].get("judgment.mcp.intent"),
        "model": calls[0].get("judgment.llm.model"),
        "continuity": bool(handle)
        and calls[0].get("judgment.session_id") == calls[1].get("judgment.session_id"),
        "note": any("Pass this chat_id" in text for text in first.texts),
        "second_id": second.conversation_id,
    } == {
        "fields": ["a", "agent_model", "b", "chat_id", "goal"],
        "received": [{"a": 1, "b": 2}, {"a": 2, "b": 3}],
        "intent": "Adding",
        "model": "agent-model",
        "continuity": True,
        "note": True,
        "second_id": None,
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("style", styles())
async def test_session_handoff_records_calls_as_separate_traces(
    style, tracer, collecting_exporter
):
    orders = build_server(style)
    instrument_mcp_server(orders.server)
    async with connect(orders) as client:
        await client.list_tools()
        first = await client.call(
            "add", {"a": 1, "b": 2, "intent": "Adding", "llm_model": "gpt-6"}
        )
        session = (
            first.structured["_mcp_instructions"]["conversation_id"]
            if first.structured
            else first.conversation_id
        )
        second = await client.call("add", {"a": 2, "b": 3, "conversation_id": session})
    JudgmentTracerProvider.get_instance().force_flush()
    calls = [
        span
        for span in collecting_exporter.spans
        if span.attributes.get("mcp.method.name") == "tools/call"
    ]
    assert {
        "protocol_spans": [
            span.name
            for span in collecting_exporter.spans
            if span.attributes.get("mcp.method.name") not in (None, "tools/call")
        ],
        "results": (first.texts[0], second.texts),
        "received": orders.calls,
        "session": bool(session),
        "handoff": json.loads(first.texts[-1])["conversation_id"],
        "sessions": [
            (
                call.attributes["judgment.session_id"],
                call.attributes["judgment.mcp.conversation_id_source"],
            )
            for call in calls
        ],
        "roots": [span.parent is None for span in calls],
        "distinct_traces": calls[0].context.trace_id != calls[1].context.trace_id,
        "children": [
            (
                child.context.trace_id == call.context.trace_id,
                child.parent.span_id == call.context.span_id,
            )
            for child, call in zip(
                [span for span in collecting_exporter.spans if span.name == "database"],
                calls,
            )
        ],
        "reported": (
            calls[0].attributes["judgment.mcp.intent"],
            calls[0].attributes["judgment.llm.model"],
        ),
    } == {
        "protocol_spans": [],
        "results": ("3", ["5"]),
        "received": [{"a": 1, "b": 2}, {"a": 2, "b": 3}],
        "session": True,
        "handoff": session,
        "sessions": [(session, "minted"), (session, "echoed")],
        "roots": [True, True],
        "distinct_traces": True,
        "children": [(True, True), (True, True)],
        "reported": ("Adding", "gpt-6"),
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("style", styles())
async def test_callbacks_fail_open_and_instrumentation_is_idempotent(style, tracer):
    orders = build_server(style)

    def fail(_):
        raise RuntimeError("callback unavailable")

    first = instrument_mcp_server(orders.server, identify=fail, redact=fail)
    second = instrument_mcp_server(orders.server)
    async with connect(orders) as client:
        result = await client.call("add", {"a": 1, "b": 2, "intent": "Adding"})
    assert (first, second, result.texts[0], orders.calls) == (
        True,
        True,
        "3",
        [{"a": 1, "b": 2}],
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("style", styles())
async def test_explicit_parent_and_application_session_with_conversation_injection_off(
    style, tracer, collecting_exporter
):
    orders = build_server(style)
    instrument_mcp_server(
        orders.server,
        inject_conversation_id=False,
        session_id=lambda _: "application-session",
        capture_input=True,
        capture_output=True,
        redact_payload=lambda value, field: {"captured": field},
    )
    provider = JudgmentTracerProvider.get_instance()
    with provider.get_tracer("server").start_as_current_span("ambient"):
        async with connect(orders) as client:
            listing = (await client.all_tools())["add"]
            first = await client.call("add", {"a": 1, "b": 2, "intent": "Adding"})
            await client.send(
                "tools/call",
                {
                    "name": "add",
                    "arguments": {"a": 2, "b": 3},
                    "_meta": {"traceparent": f"00-{'a' * 32}-{'b' * 16}-01"},
                },
            )
    tracer.force_flush()
    calls = [
        span
        for span in collecting_exporter.spans
        if span.attributes.get("mcp.method.name") == "tools/call"
    ]
    assert {
        "arguments": sorted(listing["properties"]),
        "handoff": first.conversation_id,
        "received": orders.calls,
        "root": calls[0].parent,
        "remote": (calls[1].context.trace_id, calls[1].parent.span_id),
        "sessions": [span.attributes["judgment.session_id"] for span in calls],
        "payloads": [
            (
                json.loads(span.attributes["judgment.input"]),
                json.loads(span.attributes["judgment.output"]),
            )
            for span in calls
        ],
    } == {
        "arguments": ["a", "b", "intent", "llm_model"],
        "handoff": None,
        "received": [{"a": 1, "b": 2}, {"a": 2, "b": 3}],
        "root": None,
        "remote": (int("a" * 32, 16), int("b" * 16, 16)),
        "sessions": ["application-session", "application-session"],
        "payloads": [({"captured": "input"}, {"captured": "output"})] * 2,
    }


class OrderLookupError(Exception):
    pass


def _build_error_server(style, secret):
    from judgeval.integrations.mcp import mark_mcp_call_error

    def fail_tool(mode: str) -> str:
        if mode == "raise":
            raise OrderLookupError(f"lookup failed for {secret}")
        if mode == "marked":
            try:
                raise OrderLookupError(f"root {secret}")
            except OrderLookupError as exc:
                mark_mcp_call_error(exc)
            raise RuntimeError(f"public {secret}")
        return "ok"

    if style not in LOW_LEVEL:
        if style == "mcp1-fastmcp":
            from mcp.server.fastmcp import FastMCP
        elif style == "mcp2-mcpserver":
            from mcp.server.mcpserver import MCPServer as FastMCP
        else:
            from fastmcp import FastMCP
        orders = Orders(FastMCP("orders"), style)
        orders.server.tool()(fail_tool)
        return orders

    from mcp import types
    from mcp.server.lowlevel import Server

    tool = {
        "name": "fail_tool",
        "inputSchema": {
            "type": "object",
            "properties": {"mode": {"type": "string"}},
            "required": ["mode"],
            "additionalProperties": False,
        },
    }
    if MCP_MAJOR == 1:
        server = Server("orders")

        @server.list_tools()
        async def list_tools():
            return [types.Tool.model_validate(tool)]

        @server.call_tool()
        async def call_tool(name, arguments):
            return [types.TextContent(type="text", text=fail_tool(**arguments))]
    else:

        async def list_tools(ctx, params):
            return types.ListToolsResult.model_validate({"tools": [tool]})

        async def call_tool(ctx, params):
            return types.CallToolResult.model_validate(
                {
                    "content": [
                        {"type": "text", "text": fail_tool(**(params.arguments or {}))}
                    ]
                }
            )

        server = Server("orders", on_list_tools=list_tools, on_call_tool=call_tool)
    return Orders(server, style)


@pytest.mark.asyncio
@pytest.mark.parametrize("style", styles())
async def test_real_server_captures_exceptions_and_validation_errors(
    style, tracer, collecting_exporter
):
    secret = "secret-order-9876"
    orders = _build_error_server(style, secret)
    # mcp 1.6 low-level Server has no _make_error_result hook for handlers registered
    # before instrumentation; register after instrument_mcp_server only when needed.
    pre_registered_mcp16_lowlevel = style == "mcp1-lowlevel" and not hasattr(
        orders.lowlevel, "_make_error_result"
    )
    instrument_mcp_server(orders.server)
    async with connect(orders) as client:
        await client.call("fail_tool", {"mode": "raise"})
        await client.call("fail_tool", {"mode": "marked"})
        if style not in LOW_LEVEL or hasattr(orders.lowlevel, "_make_error_result"):
            await client.call("fail_tool", {"mode": 123})
    tracer.force_flush()
    calls = [
        span
        for span in collecting_exporter.spans
        if span.attributes.get("mcp.method.name") == "tools/call"
    ]
    raise_span = calls[0]
    marked_span = calls[1]
    raise_event = next(e for e in raise_span.events if e.name == "exception")
    marked_event = next(e for e in marked_span.events if e.name == "exception")

    assert raise_span.attributes["judgment.mcp.outcome"] == "error"
    assert "judgment.mcp.error_message" not in raise_span.attributes
    assert "exception.message" not in raise_event.attributes
    assert secret not in str(raise_event.attributes.get("exception.stacktrace", ""))

    if not pre_registered_mcp16_lowlevel:
        assert raise_span.attributes["judgment.mcp.error_type"] == "OrderLookupError"
        assert raise_span.attributes["error.type"] == "OrderLookupError"
        assert raise_event.attributes["exception.type"].endswith("OrderLookupError")
        assert "Traceback" in str(
            raise_event.attributes.get("exception.stacktrace", "")
        )

    assert marked_span.attributes["judgment.mcp.error_type"] == "OrderLookupError"
    assert marked_event.attributes["exception.type"].endswith("OrderLookupError")
    assert "Traceback" in str(marked_event.attributes.get("exception.stacktrace", ""))
    assert secret not in str(marked_event.attributes.get("exception.stacktrace", ""))

    if len(calls) > 2:
        invalid_span = calls[2]
        invalid_event = next(e for e in invalid_span.events if e.name == "exception")
        assert invalid_span.attributes["judgment.mcp.outcome"] == "error"
        assert invalid_span.attributes["judgment.mcp.error_type"] == "invalid_input"
        assert invalid_span.attributes["error.type"] == "invalid_input"
        assert "exception.type" in invalid_event.attributes


@pytest.mark.asyncio
@pytest.mark.parametrize("style", styles())
async def test_real_server_redacts_captured_exception_messages_and_tracebacks(
    style, tracer, collecting_exporter
):
    secret = "secret-order-5555"
    orders = _build_error_server(style, secret)
    instrument_mcp_server(
        orders.server,
        capture_error_messages=True,
        redact=lambda text: text.replace(secret, "[redacted]"),
    )
    captures_raised = style != "mcp1-lowlevel" or hasattr(
        orders.lowlevel, "_make_error_result"
    )
    modes = ["marked", "raise"] if captures_raised else ["marked"]
    async with connect(orders) as client:
        for mode in modes:
            await client.call("fail_tool", {"mode": mode})
    tracer.force_flush()
    spans = [
        s
        for s in collecting_exporter.spans
        if s.attributes.get("mcp.method.name") == "tools/call"
    ]
    assert len(spans) == len(modes)
    for span in spans:
        event = next(e for e in span.events if e.name == "exception")
        assert span.attributes["judgment.mcp.error_type"] == "OrderLookupError"
        assert "[redacted]" in str(event.attributes.get("exception.message", ""))
        assert secret not in str(event.attributes.get("exception.message", ""))
        assert secret not in str(event.attributes.get("exception.stacktrace", ""))
        assert "Traceback" in str(event.attributes.get("exception.stacktrace", ""))


@pytest.mark.asyncio
@pytest.mark.parametrize("style", styles())
async def test_real_server_classifies_invalid_structured_output_as_invalid_output(
    style, tracer, collecting_exporter
):
    if style in LOW_LEVEL:
        pytest.skip("structured return model conversion is high-level only")
    if style == "mcp1-fastmcp":
        from mcp.server.fastmcp import FastMCP
        from mcp.server.fastmcp.utilities.func_metadata import FuncMetadata

        if not hasattr(FuncMetadata, "convert_result"):
            pytest.skip("mcp 1.6 does not validate structured output models")
    elif style == "mcp2-mcpserver":
        from mcp.server.mcpserver import MCPServer as FastMCP
    else:
        from fastmcp import FastMCP

    from pydantic import BaseModel

    class OutputModel(BaseModel):
        count: int

    def bad_output(x: int) -> OutputModel:
        return "not-an-output"  # type: ignore[return-value]

    def body_validation(x: int) -> str:
        OutputModel(count="not-an-int")  # type: ignore[arg-type]
        return "ok"

    orders = Orders(FastMCP("orders"), style)
    orders.server.tool()(bad_output)
    orders.server.tool()(body_validation)
    instrument_mcp_server(orders.server)

    async with connect(orders) as client:
        await client.call("bad_output", {"x": 1})
        await client.call("bad_output", {"x": "not-an-int"})
        await client.call("body_validation", {"x": 1})
    tracer.force_flush()

    calls = [
        span
        for span in collecting_exporter.spans
        if span.attributes.get("mcp.method.name") == "tools/call"
    ]
    out_span, in_span, body_span = calls[0], calls[1], calls[2]
    assert out_span.attributes["judgment.mcp.outcome"] == "error"
    assert out_span.attributes["judgment.mcp.error_type"] == "invalid_output"
    assert out_span.attributes["error.type"] == "invalid_output"

    assert in_span.attributes["judgment.mcp.outcome"] == "error"
    assert in_span.attributes["judgment.mcp.error_type"] == "invalid_input"
    assert in_span.attributes["error.type"] == "invalid_input"

    assert body_span.attributes["judgment.mcp.outcome"] == "error"
    assert body_span.attributes["judgment.mcp.error_type"] == "ValidationError"
    assert body_span.attributes["error.type"] == "ValidationError"


@pytest.mark.asyncio
@pytest.mark.parametrize("style", styles())
async def test_fastmcp_retry_middleware_recovery_and_latest_error(
    style, tracer, collecting_exporter
):
    if style != "fastmcp":
        pytest.skip("RetryMiddleware retry loop applies to FastMCP")

    from fastmcp import FastMCP

    try:
        from fastmcp.server.middleware.error_handling import RetryMiddleware
    except ImportError:
        pytest.skip("FastMCP RetryMiddleware unavailable")

    if not hasattr(FastMCP, "call_tool"):
        pytest.skip("FastMCP 2.x has no outer call_tool middleware loop")

    class PermanentFailureError(RuntimeError):
        pass

    attempts = {"flaky": 0, "exhaust": 0}

    def flaky_tool() -> str:
        attempts["flaky"] += 1
        if attempts["flaky"] == 1:
            raise TimeoutError("transient timeout")
        return "recovered"

    def exhaust_tool() -> str:
        attempts["exhaust"] += 1
        if attempts["exhaust"] == 1:
            raise TimeoutError("transient timeout")
        raise PermanentFailureError("permanent error")

    server = FastMCP(
        "orders",
        middleware=[
            RetryMiddleware(
                max_retries=2,
                base_delay=0.0,
                retry_exceptions=(TimeoutError,),
            )
        ],
    )
    server.tool()(flaky_tool)
    server.tool()(exhaust_tool)
    orders = Orders(server, style)
    instrument_mcp_server(orders.server)

    async with connect(orders) as client:
        await client.call("flaky_tool", {})
        await client.call("exhaust_tool", {})
    tracer.force_flush()

    calls = [
        span
        for span in collecting_exporter.spans
        if span.attributes.get("mcp.method.name") == "tools/call"
    ]
    recovered_span, exhausted_span = calls[0], calls[1]

    assert recovered_span.attributes["judgment.mcp.outcome"] == "success"
    assert "error.type" not in recovered_span.attributes
    assert "judgment.mcp.error_type" not in recovered_span.attributes
    assert [e for e in recovered_span.events if e.name == "exception"] == []

    assert exhausted_span.attributes["judgment.mcp.outcome"] == "error"
    assert (
        exhausted_span.attributes["judgment.mcp.error_type"] == "PermanentFailureError"
    )
    assert exhausted_span.attributes["error.type"] == "PermanentFailureError"
    event = next(e for e in exhausted_span.events if e.name == "exception")
    assert event.attributes["exception.type"].endswith("PermanentFailureError")


@pytest.mark.asyncio
@pytest.mark.parametrize("style", styles())
async def test_real_server_late_registered_tool_and_double_instrumentation(
    style, tracer, collecting_exporter
):
    if style in LOW_LEVEL:
        pytest.skip("high-level tool registration after instrument_mcp_server")
    if style == "mcp1-fastmcp":
        from mcp.server.fastmcp import FastMCP
    elif style == "mcp2-mcpserver":
        from mcp.server.mcpserver import MCPServer as FastMCP
    else:
        from fastmcp import FastMCP

    secret = "secret-late-tool-999"

    class LateToolError(RuntimeError):
        pass

    server = FastMCP("orders")
    instrument_mcp_server(server)
    # Second call must be idempotent and not double-wrap error hooks.
    instrument_mcp_server(server)

    @server.tool()
    def late_fail() -> str:
        raise LateToolError(f"late {secret}")

    orders = Orders(server, style)
    async with connect(orders) as client:
        await client.call("late_fail", {})
    tracer.force_flush()

    span = next(
        s
        for s in collecting_exporter.spans
        if s.attributes.get("mcp.method.name") == "tools/call"
    )
    event = next(e for e in span.events if e.name == "exception")
    assert span.attributes["judgment.mcp.error_type"] == "LateToolError"
    assert event.attributes["exception.type"].endswith("LateToolError")
    assert "exception.message" not in event.attributes
    assert secret not in str(event.attributes.get("exception.stacktrace", ""))


@pytest.mark.asyncio
@pytest.mark.parametrize("style", styles())
async def test_real_server_is_error_result_and_nested_caught_call_tool(
    style, tracer, collecting_exporter
):
    if style in LOW_LEVEL:
        pytest.skip("high-level CallToolResult return test")
    if style == "mcp1-fastmcp":
        from mcp.server.fastmcp import FastMCP
        from mcp.server.fastmcp.utilities.func_metadata import FuncMetadata

        if not hasattr(FuncMetadata, "convert_result"):
            pytest.skip("mcp 1.6 FastMCP does not pass through CallToolResult returns")
    elif style == "mcp2-mcpserver":
        from mcp.server.mcpserver import MCPServer as FastMCP
    else:
        from fastmcp import FastMCP

        if not hasattr(FastMCP, "call_tool"):
            pytest.skip("FastMCP 2.x does not pass through CallToolResult returns")
    from mcp.types import CallToolResult, TextContent

    secret = "secret-is-error-321"

    class HelperError(RuntimeError):
        pass

    server = FastMCP("orders")

    @server.tool()
    def helper_fail() -> str:
        raise HelperError(f"helper {secret}")

    @server.tool()
    async def outer_returns_is_error() -> CallToolResult:
        try:
            await server.call_tool("helper_fail", {})
        except Exception:
            pass
        return CallToolResult(
            isError=True,
            content=[TextContent(type="text", text=f"business fail {secret}")],
        )

    orders = Orders(server, style)
    instrument_mcp_server(orders.server)
    async with connect(orders) as client:
        response = await client.call("outer_returns_is_error", {})
    if not response.is_error:
        pytest.skip(
            "This server version serializes CallToolResult returns without isError"
        )
    tracer.force_flush()

    span = next(
        s
        for s in collecting_exporter.spans
        if s.attributes.get("mcp.method.name") == "tools/call"
        and s.attributes.get("judgment.mcp.tool_name") == "outer_returns_is_error"
    )
    event = next(e for e in span.events if e.name == "exception")
    assert span.attributes["judgment.mcp.outcome"] == "error"
    assert span.attributes["judgment.mcp.error_type"] == "tool_error"
    assert dict(event.attributes) == {"exception.type": "tool_error"}
