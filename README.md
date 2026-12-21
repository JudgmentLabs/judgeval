<div align="center">

<a href="https://judgmentlabs.ai/">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo_darkmode.svg">
    <img src="assets/logo_lightmode.svg" alt="Judgment Logo" width="400" />
  </picture>
</a>

<br>

## The Continuous-Improvement Stack for Agents

Detect failures, triage root causes, and ship fixes backed by production data.

[![PyPI](https://img.shields.io/pypi/v/judgeval?color=orange)](https://pypi.org/project/judgeval/)
[![Docs](https://img.shields.io/badge/Documentation-orange)](https://docs.judgmentlabs.ai/documentation)

[![X](https://img.shields.io/badge/-X/Twitter-000?logo=x&logoColor=white)](https://x.com/JudgmentLabs)
[![LinkedIn](https://custom-icon-badges.demolab.com/badge/LinkedIn%20-0A66C2?logo=linkedin-white&logoColor=fff)](https://www.linkedin.com/company/judgmentlabs)

</div>

## Overview

Judgeval is an open-source Python SDK for agent improvement. It provides tracing and Agent judge evaluation for LLM-powered applications — so you can detect failures, understand what went wrong, and validate fixes against real production cases before shipping.

To get started, dive into the [docs](https://docs.judgmentlabs.ai/documentation).

## Why Judgeval

**OpenTelemetry-based tracing** -- Instrument any function with `@Tracer.observe()`. Automatically captures inputs, outputs, and LLM token usage. Built on OpenTelemetry for full compatibility with existing observability stacks.

**Agent judges** -- Define prompt-based scorers to evaluate traces at scale. Judges apply labels to traces — a binary judge applies its label when true, and a classification judge applies the chosen option — and those labels accumulate into a searchable record of how your agent acted over time. Run judges against live production traffic or replay them on historical traces to validate fixes before shipping.

**Online monitoring** -- Automatically score live production traffic server-side with no latency impact. When a judge applies a label, that label surfaces as a structured signal — configure Slack alerts so regressions and recurrences never go unnoticed.

**Broad integrations** -- Auto-instrumentation for OpenAI, Anthropic, Google GenAI, and Together AI. Framework support for LangGraph, Claude Agent SDK, and Harbor.

## Quickstart

Install the SDK:

```bash
pip install judgeval
```

Set your credentials:

```bash
export JUDGMENT_API_KEY=...
export JUDGMENT_ORG_ID=...
```

Add observability to your agent with two lines of setup:

```python
from judgeval import Tracer, wrap
from openai import OpenAI

Tracer.init(project_name="my-project")
client = wrap(OpenAI())

@Tracer.observe(span_type="tool")
def search(query: str) -> str:
    results = vector_db.search(query)
    return results

@Tracer.observe(span_type="agent")
def run_agent(question: str) -> str:
    context = search(question)
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": f"{context}\n\n{question}"}],
    )
    return response.choices[0].message.content

run_agent("What is the capital of the United States?")
```

### Trace your MCP server

See which tools agents call, investigate failures, and group related calls into conversations. Supports the official Python MCP SDK and standalone FastMCP.

After initializing your tracer, instrument your existing server before serving requests:

```python
from judgeval.integrations.mcp import instrument_mcp_server

instrument_mcp_server(server)
```

Tool calls appear as standard Judgment traces, with instrumented work inside each tool captured as child spans. Input/output and error-message capture are opt-in.

For legacy stateless Streamable HTTP clients, the SDK returns an opaque `Mcp-Session-Id` to preserve client name/version on later requests. Existing native session IDs are unchanged. This client-reported metadata is not authentication.
Custom ASGI hosts that bypass the server's HTTP app factory can install `McpClientIdentityMiddleware` from `judgeval.integrations.mcp` on their app.

By default, the SDK adds required `intent` and `llm_model` and optional `conversation_id` arguments to compatible tool schemas and removes them before your tool runs. Missing injected telemetry does not fail execution, and existing tool-owned fields keep their original requirements. Clients must refresh their tool list to see the updated schema. Results include a conversation ID for the agent to reuse. To trace without changing tool schemas or results:

```python
instrument_mcp_server(server, inject_agent_arguments=False)
```

To keep conversation tracking while omitting model or intent arguments, set `inject_model=False` or `inject_intent=False`. `inject_conversation_id=False` disables the conversation argument and handoff. These switches do not disable explicitly configured argument mappings.

Conversation handoff uses the provider-neutral `structuredContent._mcp_instructions` field when supported. Refresh cached tool definitions after upgrading and deploy consistently across replicas. New HTTP identity carriers use `mcp-session-v1.`; existing carriers remain accepted.

Call `Tracer.force_flush()` before a serverless return, or `Tracer.shutdown()` when stopping. Export is best-effort and uses your existing tracer.

See the [Judgment documentation](https://docs.judgmentlabs.ai/documentation) for more on tracing and integrations.

### SQL

Use `Judgeval.sql(sql_text)` for read-only queries against Judgment's virtual
schema, which abstracts the underlying storage. The server validates incoming
queries, rejects writes, and enforces organization and project scope. The client
uses its existing API key, organization membership, and resolved project.
Viewer access and the public query rate limit apply.

```python
from judgeval import Judgeval

client = Judgeval(project_name="my-project")
print(client.discover_schema())
result = client.sql("SELECT count() AS run_count FROM telemetry.traces")
print(result["rows"])
```

`client.discover_schema()` returns a Markdown string with the server's generated
tables, column types and descriptions, row semantics, examples, and query limits,
using the same reference as MCP `discover_schema`. It contains no project data
and requires organization viewer access, but no resolved project. The HTTP
equivalent is `GET /v1/sql/schema`, which returns
`{"schema": "...Markdown reference..."}`.

For query execution, use `POST /v1/projects/{projectId}/sql` with
`Authorization: Bearer <api-key>`, `X-Organization-Id: <organization-id>`, and
JSON body `{"sql": "SELECT count() AS run_count FROM telemetry.traces"}`.
Organization and project scope are derived by the server. Use SQL predicates on
supported catalog columns and `LIMIT` to narrow results. Physical tables,
writes, multiple statements, and caller-specified execution limits are
unsupported. DAL catalog allowlists, tenant isolation, and result limits of
1,000 rows and 5 MiB apply; over-limit results return an error. SQL text must
contain a non-whitespace character and cannot exceed 50,000 characters.

The response contains `catalog_version`, `columns` (name, type, nullable),
`rows`, `row_count`, and `elapsed_ms`.
SQL integers outside JavaScript's safe range (`-(2**53 - 1)` to `2**53 - 1`)
arrive as exact decimal strings, including inside nested arrays and objects.
For example, `9007199254740993` arrives as `"9007199254740993"`; use `int(value)`
when you need a Python integer. Small integers and floating-point values remain
numbers, and column types retain their original SQL types.
Validation and execution errors use the SDK's existing exception mapping.

## Integrations

Supports OpenAI, Anthropic, Google GenAI, Together AI, LangGraph, Claude Agent SDK, and Harbor. See the full [integrations docs](https://docs.judgmentlabs.ai/documentation/integrations/introduction).

### Harbor

Send every trial of a [Harbor](https://www.harborframework.com) run (0.27 or later) to Judgment as a trace, with its task, agent, model, score and error. The plugin runs in the Harbor process, not in the sandbox, so tasks and agents need no changes. Set `JUDGMENT_API_KEY` and `JUDGMENT_ORG_ID` in your shell, or add `--env-file .env` to the run:

```bash
uv tool install harbor --with judgeval
harbor run -d terminal-bench@2.0 -a codex -m openai/MODEL \
  --plugin judgment --plugin-kwarg project_name=PROJECT
```

For a run that already finished, use `judgeval harbor import JOB_DIR --project PROJECT`. To run a Judgment test suite in Harbor's containers instead, use `judgeval test run --harbor`.

## CLI

Manage agents, traces, judges, labels, and evaluations from the terminal. Query trace history, deploy judges, review the labels judges applied, and run evals against production data — all without leaving your shell. See the [CLI repo](https://github.com/JudgmentLabs/cli/) and [docs](https://docs.judgmentlabs.ai/documentation/cli).

## MCP Server

Connect Judgment to any MCP-compatible AI tool. Query agent traces, invoke judges, browse the labels judges applied, and surface failures directly inside your AI assistant or IDE. See the [docs](https://docs.judgmentlabs.ai/documentation/mcp-server).

## Links

- [Documentation](https://docs.judgmentlabs.ai/documentation)

---

Judgeval is created and maintained by [Judgment Labs](https://judgmentlabs.ai/).
