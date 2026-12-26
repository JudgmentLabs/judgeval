from __future__ import annotations

import asyncio
import io
import json
from unittest.mock import MagicMock, patch

import pytest
from opentelemetry.sdk.trace import TracerProvider
from typer.testing import CliRunner

from judgeval import testing
from judgeval.cli import app
from judgeval.judgment_attribute_keys import AttributeKeys
from judgeval.testing import _runner
from judgeval.trace.judgment_tracer_provider import (
    JudgmentTracerProvider,
    _active_tracer_var,
)
from judgeval.trace.tracer import Tracer
from tests.trace.conftest import CollectingExporter, CollectingProcessor


def _check(passed: bool) -> dict:
    return {
        "judge_id": "j1",
        "judge_name": "Refund issued",
        "op": "eq",
        "passed": passed,
        "expected": "Issued",
        "judge_output": "Issued" if passed else "Not attempted",
        "error_message": None,
    }


def _result(case_id: str, passed: bool | None) -> dict:
    checks = [] if passed is None else [_check(passed)]
    return {"case_id": case_id, "passed": passed, "checks": checks}


def _case(case_id: str, environment: str | None = None) -> dict:
    return {
        "case_id": case_id,
        "input": case_id,
        "headers": {},
        "environment": environment,
    }


def _runs(*responses: dict) -> testing.TestRunsFactory:
    client = MagicMock()
    client.base_url = "https://api.example.com"
    client._request.side_effect = list(responses)
    return testing.TestRunsFactory(client, "p1", "proj")


def _started(*cases: dict, **extra) -> dict:
    return {"run_id": "r1", "test_suite_version": 1, "cases": list(cases), **extra}


SCORED = {"cases_total": 2, "cases_with_output": 2, "cases_scored": 2}


def test_run_gives_each_case_its_own_copy_of_its_environment_and_returns_the_results(
    monkeypatch,
):
    monkeypatch.setattr(testing.time, "sleep", lambda seconds: None)
    definition = {"tools": {"lookup_order": [{"return": {"status": "shipped"}}]}}
    environments = {"down@1": {"description": None, "definition": definition}}
    unscored = {"cases_total": 2, "cases_with_output": 2, "cases_scored": 1}
    results = [_result("c1", True), _result("c2", False)]
    runs = _runs(
        _started(_case("c1", "down@1"), _case("c2"), environments=environments),
        unscored,
        SCORED,
        {"results": results},
    )
    seen = {}
    progress = []

    finished = runs.run(
        "t1",
        lambda case, environment: seen.update({case["case_id"]: environment}),
        candidate="sonnet",
        on_progress=lambda *step: progress.append(step),
    )

    assert progress == [
        ("ran", 0, 2),
        ("ran", 1, 2),
        ("ran", 2, 2),
        ("scored", 1, 2),
        ("scored", 2, 2),
    ]
    assert seen == {"c1": definition, "c2": None}
    assert seen["c1"] is not definition
    assert finished == {"run_id": "r1", "summary": SCORED, "results": results}
    assert runs._api._client._request.call_args_list[0].args[2] == {
        "candidate": "sonnet"
    }


def test_run_answers_mockable_tools_from_each_cases_environment_sync_or_async():
    urgent_is_down = [{"match": {"priority": "urgent"}, "return": {"error": "down"}}]
    environments = {
        "down@1": {
            "description": None,
            "definition": {"tools": {"create_ticket": urgent_is_down}},
        }
    }
    runs = _runs(
        _started(_case("c1", "down@1"), _case("c2"), environments=environments),
        SCORED,
        {"results": []},
    )

    @testing.mockable
    def create_ticket(summary, priority="normal"):
        return {"ticket": summary}

    @testing.mockable(name="create_ticket")
    async def file_ticket(summary, priority="normal"):
        return {"ticket": summary}

    seen = {}

    async def run_case(case, environment):
        seen[case["case_id"]] = [
            create_ticket("a", priority="urgent"),
            create_ticket("b"),
            await file_ticket("c", "urgent"),
        ]

    runs.run("t1", run_case)

    assert seen == {
        "c1": [{"error": "down"}, {"ticket": "b"}, {"error": "down"}],
        "c2": [{"ticket": "a"}, {"ticket": "b"}, {"ticket": "c"}],
    }
    assert create_ticket("d", "urgent") == {"ticket": "d"}
    with testing.use_environment({"tools": {"create_ticket": urgent_is_down}}):
        assert testing.current_environment() is not None
        with pytest.raises(TypeError, match=r"create_ticket\(\) missing"):
            create_ticket()
    with pytest.raises(TypeError, match="generator"):
        testing.mockable(lambda: (yield))


def test_mockable_raises_a_canned_error_the_way_the_tool_does():
    class ToolError(Exception):
        pass

    @testing.mockable(raises=ToolError)
    def get_menu(restaurant):
        return {"items": []}

    @testing.mockable(name="get_menu", raises=ToolError)
    async def fetch_menu(restaurant):
        return {"items": []}

    down = {
        "tools": {
            "get_menu": [
                {"match": {"restaurant": "Cedar"}, "return": {"error": "504"}},
                {"return": {"error": "504", "retry": True}},
            ]
        }
    }
    with testing.use_environment(down):
        with pytest.raises(ToolError, match="504"):
            get_menu("Cedar")
        with pytest.raises(ToolError, match="504"):
            asyncio.run(fetch_menu("Cedar"))
        # Only a result that is exactly {"error": ...} raises.
        assert get_menu("Olive") == {"error": "504", "retry": True}
    assert get_menu("Cedar") == {"items": []}


@pytest.fixture
def exported_spans():
    """A real tracer whose finished spans are collected instead of sent."""
    JudgmentTracerProvider._instance = None
    _active_tracer_var.set(None)
    exporter = CollectingExporter()
    with patch("judgeval.trace.tracer.resolve_project_id", return_value="proj-123"):
        tracer = Tracer.init(
            project_name="test-project",
            api_key="test-key",
            organization_id="test-org",
            api_url="http://localhost:1234",
        )
    provider: TracerProvider = tracer._tracer_provider
    provider._active_span_processor._span_processors = ()  # type: ignore[attr-defined]
    provider.add_span_processor(CollectingProcessor(exporter))
    yield exporter.spans
    _active_tracer_var.set(None)
    JudgmentTracerProvider._instance = None


def test_run_tags_each_concurrent_case_as_its_own_trace_sync_or_async(exported_spans):
    case_ids = [f"c{n}" for n in range(6)]
    runs = _runs(
        _started(*map(_case, case_ids)),
        {"cases_total": 6, "cases_with_output": 6, "cases_scored": 6},
        {"results": []},
    )

    @Tracer.observe(span_type="agent")
    def agent(case_id: str) -> str:
        return case_id

    async def run_case(case, environment):
        agent(case["input"])

    runs.run("t1", run_case, max_concurrency=3)

    tagged = {
        span.attributes[AttributeKeys.JUDGMENT_TEST_CASE_ID]: span.context.trace_id
        for span in exported_spans
    }
    assert sorted(tagged) == case_ids
    assert len(set(tagged.values())) == 6


def test_run_plays_every_case_then_raises_naming_the_first_that_raised():
    case_ids = [f"c{n}" for n in range(8)]
    runs = _runs(_started(*map(_case, case_ids)))
    played = []

    def run_case(case, environment):
        played.append(case["case_id"])
        if case["case_id"] in ("c0", "c5"):
            raise ZeroDivisionError("agent bug")

    with pytest.raises(
        RuntimeError, match="2 of 8 cases in run r1, first on case c0"
    ) as raised:
        runs.run("t1", run_case, max_concurrency=2)

    assert sorted(played) == case_ids
    assert isinstance(raised.value.__cause__, ZeroDivisionError)


def test_run_times_out_saying_how_many_traces_arrived():
    runs = _runs(
        _started(),
        {"cases_total": 5, "cases_with_output": 2, "cases_scored": 1},
    )

    with pytest.raises(
        TimeoutError, match="2/5 traces arrived and 1/5 cases are scored"
    ):
        runs.run("t1", lambda case, environment: None, timeout_seconds=-1)


def test_init_writes_a_folder_that_load_run_can_read_and_refuses_to_replace_it(
    tmp_path, monkeypatch
):
    (tmp_path / "my_agent.py").write_text("def run_agent(input): return input\n")
    monkeypatch.syspath_prepend(str(tmp_path))  # undoes load_run's own insert

    _runner.init(tmp_path, "support-agent", ["Baseline"])

    assert _runner.load_config(tmp_path) == ("support-agent", ["Baseline"])
    # Returns what the agent returns, so an async agent's coroutine gets awaited.
    assert _runner.load_run(tmp_path)({"input": "hi"}, None) == "hi"
    template = (tmp_path / ".judgment" / "run.py").read_text()
    assert 'environment["seed"]' in template
    assert "current_environment()" in template
    with pytest.raises(FileExistsError):
        _runner.init(tmp_path, "support-agent", [])


@pytest.fixture
def credentials(monkeypatch):
    monkeypatch.setenv("JUDGMENT_API_KEY", "key")
    monkeypatch.setenv("JUDGMENT_ORG_ID", "org")


def test_test_init_on_a_terminal_asks_for_the_project_and_baseline_suite_not_given(
    tmp_path, monkeypatch, credentials
):
    monkeypatch.setattr("judgeval.cli._stdin_is_a_terminal", lambda: True)
    projects = {"projects": [{"project_name": "support"}, {"project_name": "billing"}]}
    client = MagicMock()
    client.test_suites.list.return_value = {
        "test_suites": [{"test_suite_id": "s1", "name": "Nightly"}],
        "next_offset": None,
    }

    def init(folder: str, *args: str, answers: str = ""):
        (tmp_path / folder).mkdir()
        monkeypatch.chdir(tmp_path / folder)
        with (
            patch("judgeval.cli.JudgmentApiClient") as api,
            patch("judgeval.Judgeval", return_value=client) as judgeval,
        ):
            api.return_value.list_projects.return_value = projects
            result = CliRunner().invoke(app, ["test", "init", *args], input=answers)
        assert result.exit_code == 0, result.output
        return result.output, judgeval, _runner.load_config(tmp_path / folder)

    # Projects are listed by name; "2" is support, then "1" is the existing suite.
    output, judgeval, config = init("picked", answers="2\n1\n")
    assert "1. billing" in output and "2. Create a new test suite" in output
    assert judgeval.call_args.kwargs["project_name"] == "support"
    assert config == ("support", ["Nightly"])
    client.test_suites.create.assert_not_called()

    # "2" is "Create a new test suite"; an empty answer takes the default name.
    _, _, config = init("created", "-p", "support", answers="2\n\n")
    assert config == ("support", ["Baseline"])
    client.test_suites.create.assert_called_once_with("Baseline")

    output, judgeval, config = init("given", "-p", "support", "--suite", "Nightly")
    assert "Baseline test suite" not in output
    judgeval.assert_not_called()
    assert config == ("support", ["Nightly"])


def test_test_init_off_a_terminal_never_asks_and_names_the_flag_it_needs(
    tmp_path, monkeypatch, credentials
):
    monkeypatch.chdir(tmp_path)
    cli = CliRunner()

    no_project = cli.invoke(app, ["test", "init"])
    no_suite = cli.invoke(app, ["test", "init", "-p", "support-agent"])

    assert no_project.exit_code == 2
    assert "Pass --project" in no_project.output
    assert no_suite.exit_code == 0
    assert "Baseline test suite" not in no_suite.output
    assert 'add its name or ID to "suites"' in no_suite.output
    assert _runner.load_config(tmp_path) == ("support-agent", [])


def test_test_init_without_credentials_names_the_variables_to_set(
    tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("JUDGMENT_API_KEY", raising=False)
    monkeypatch.delenv("JUDGMENT_ORG_ID", raising=False)

    result = CliRunner().invoke(app, ["test", "init", "-p", "support-agent"])

    assert result.exit_code == 2
    assert "Set JUDGMENT_API_KEY and JUDGMENT_ORG_ID" in result.output
    assert not (tmp_path / ".judgment").exists()


def test_test_run_exits_2_with_a_message_when_there_is_nothing_it_can_run(
    tmp_path, monkeypatch, credentials
):
    monkeypatch.chdir(tmp_path)
    cli = CliRunner()

    missing = cli.invoke(app, ["test", "run"])
    cli.invoke(app, ["test", "init", "--project", "support-agent"])
    no_suites = cli.invoke(app, ["test", "run"])

    assert (missing.exit_code, no_suites.exit_code) == (2, 2)
    assert "Run `judgeval test init` here first." in missing.output
    assert "No test suites to run" in no_suites.output


def test_ci_metadata_names_the_pull_request_its_head_commit_and_the_job(
    tmp_path, monkeypatch
):
    event = tmp_path / "event.json"
    pull = {"number": 17, "html_url": "https://gh/pull/17", "head": {"sha": "head1"}}
    event.write_text(json.dumps({"pull_request": pull}))
    for key, value in {
        "GITHUB_ACTIONS": "true",
        "GITHUB_REPOSITORY": "acme/agent",
        "GITHUB_SHA": "merge1",
        "GITHUB_SERVER_URL": "https://github.com",
        "GITHUB_RUN_ID": "9",
        "GITHUB_EVENT_PATH": str(event),
    }.items():
        monkeypatch.setenv(key, value)

    assert _runner.ci_metadata() == {
        "repo": "acme/agent",
        "sha": "head1",
        "job_url": "https://github.com/acme/agent/actions/runs/9",
        "pr": 17,
        "pr_url": "https://gh/pull/17",
    }
    monkeypatch.delenv("GITHUB_ACTIONS")
    assert _runner.ci_metadata() == {}


def _client(runs: list[dict]) -> MagicMock:
    client = MagicMock()
    client._internal_client.base_url = "https://api.judgmentlabs.ai"
    client._organization_id, client._project_id = "o1", "p1"
    client.test_runs.run.side_effect = runs
    client.test_suites.list_cases.return_value = {
        "cases": [{"case_id": "c2", "name": "Legacy order, unused backpack"}],
        "next_offset": None,
    }
    return client


def test_run_suite_reports_failed_checks_and_retries_them_only_when_asked():
    first = {
        "run_id": "r1",
        "results": [_result("c1", True), _result("c2", False), _result("c3", None)],
    }
    retry = {"run_id": "r2", "results": [_result("c2", True)]}

    first["results"][1]["checks"][0]["reason"] = "The agent never called issue_refund."
    score_only = {"op": None, "expected": None, "reason": None}
    first["results"][1]["checks"] += [
        {**_check(True), **score_only, "judge_name": "Tone", "passed": None},
        {
            **_check(False),
            **score_only,
            "judge_name": "Grade",
            "error_message": "Timed out",
        },
    ]
    url = "https://app.judgmentlabs.ai/org/o1/project/p1/offline-tests/t1/runs"

    markdown, text, failures = _runner.run_suite(
        _client([first]), "t1", "Refund capability", lambda c, e: None, False
    )

    assert failures == 1
    assert markdown == (
        f"### Refund capability: 1/3 passed ([run]({url}/r1))\n"
        "- **Legacy order, unused backpack**\n"
        "  - Refund issued: expected eq `Issued`, got `Not attempted`\n"
        "    - The agent never called issue_refund.\n"
        "  - Grade: expected a result, got `Timed out`"
    )
    assert text == (
        "Refund capability: 1 passed, 1 failed, 1 with no pass condition, 3 total\n"
        "  FAILED Legacy order, unused backpack\n"
        "    Refund issued: expected eq Issued, got Not attempted\n"
        "      The agent never called issue_refund.\n"
        "    Grade: expected a result, got Timed out\n"
        f"  Run: {url}/r1"
    )

    client = _client([first, retry])
    markdown, text, failures = _runner.run_suite(
        client, "t1", "Refund capability", lambda c, e: None, True, candidate="x"
    )

    assert failures == 0
    assert "2/3 passed" in markdown and "retry of failed cases" in markdown
    assert text == (
        "Refund capability: 2 passed, 0 failed, 1 with no pass condition, 3 total\n"
        f"  Run: {url}/r1\n"
        f"  Retry of failed cases: {url}/r2"
    )
    kwargs = client.test_runs.run.call_args.kwargs
    assert callable(kwargs.pop("on_progress"))
    assert kwargs == {
        "candidate": "x",
        "case_filter": {"kind": "case_ids", "case_ids": ["c2"]},
    }


def test_run_suite_with_a_baseline_reports_each_metric_against_it_or_says_there_is_none():
    first = {"run_id": "r1", "results": [_result("c1", True), _result("c2", False)]}
    url = "https://app.judgmentlabs.ai/org/o1/project/p1/offline-tests/t1/runs"
    client = _client([first])
    client.test_runs.get.return_value = {"baseline_run_id": "r0"}
    client.test_runs.compare.return_value = {
        "run_id": "r1",
        "baseline_run_id": "r0",
        "cases_compared": 2,
        "pass_rate": {"value": 0.625, "baseline_value": 0.5},
        "metrics": [
            {
                "name": "judgment.cost_usd",
                "rollup": "sum",
                "cases_compared": 2,
                "value": 0.0123,
                "baseline_value": 0.01,
                "delta": 0.0023,
                "delta_pct": 0.125,
            },
            {
                "name": "cost_usd",
                "rollup": "sum",
                "cases_compared": 2,
                "value": 0.0123,
                "baseline_value": 0.01,
                "delta": 0.0023,
                "delta_pct": 0.125,
            },
            {
                "name": "judgment.tool_calls",
                "rollup": "mean",
                "cases_compared": 2,
                "value": 5,
                "baseline_value": 4,
                "delta": 1,
                "delta_pct": 0.25,
            },
            {
                "name": "tool_calls",
                "rollup": "mean",
                "cases_compared": 2,
                "value": 6,
                "baseline_value": 4,
                "delta": 2,
                "delta_pct": 0.5,
            },
            {
                "name": "P(success | retry)",
                "rollup": "mean",
                "cases_compared": 2,
                "value": 2.5,
                "baseline_value": 0,
                "delta": 2.5,
                "delta_pct": None,
            },
        ],
        "newly_failing": ["c2"],
        "newly_passing": [],
        "cases": [],
    }

    markdown, text, _ = _runner.run_suite(
        client,
        "t1",
        "Refund capability",
        lambda c, e: None,
        False,
        candidate="x",
        baseline={"candidate_prefix": "main-"},
    )

    assert markdown == (
        f"### Refund capability: 1/2 passed ([run]({url}/r1))\n"
        "- **Legacy order, unused backpack**\n"
        "  - Refund issued: expected eq `Issued`, got `Not attempted`\n"
        "\n"
        f"Compared with the [baseline run]({url}/r0) over 2 cases:\n"
        "\n"
        "| Metric | This run | Baseline | Change |\n"
        "|---|---|---|---|\n"
        "| Pass rate | 63% | 50% | +13 pts |\n"
        "| judgment.cost_usd (sum) | 0.0123 | 0.01 | +13% |\n"
        "| judgment.tool_calls (mean) | 5 | 4 | +25% |\n"
        "| tool_calls (mean) | 6 | 4 | +50% |\n"
        "| P(success \\| retry) (mean) | 2.5 | 0 | +2.5 |\n"
        "\n"
        "Newly failing: Legacy order, unused backpack"
    )
    assert text == (
        "Refund capability: 1 passed, 1 failed, 2 total\n"
        "  FAILED Legacy order, unused backpack\n"
        "    Refund issued: expected eq Issued, got Not attempted\n"
        f"  Run: {url}/r1\n"
        f"  Compared with the baseline run over 2 cases: {url}/r0\n"
        "    Pass rate: 63% (baseline 50%, +13 pts)\n"
        "    judgment.cost_usd (sum): 0.0123 (baseline 0.01, +13%)\n"
        "    judgment.tool_calls (mean): 5 (baseline 4, +25%)\n"
        "    tool_calls (mean): 6 (baseline 4, +50%)\n"
        "    P(success | retry) (mean): 2.5 (baseline 0, +2.5)\n"
        "    Newly failing: Legacy order, unused backpack"
    )
    client.test_runs.compare.assert_called_once_with("r1")

    client = _client([first])
    client.test_runs.get.return_value = {"baseline_run_id": None}
    markdown, text, _ = _runner.run_suite(
        client,
        "t1",
        "Refund capability",
        lambda c, e: None,
        False,
        baseline={"candidate_prefix": "main-"},
    )
    assert markdown == (
        f"### Refund capability: 1/2 passed ([run]({url}/r1))\n"
        "- **Legacy order, unused backpack**\n"
        "  - Refund issued: expected eq `Issued`, got `Not attempted`\n"
        "\n"
        "No baseline run to compare with yet."
    )
    assert text == (
        "Refund capability: 1 passed, 1 failed, 2 total\n"
        "  FAILED Legacy order, unused backpack\n"
        "    Refund issued: expected eq Issued, got Not attempted\n"
        f"  Run: {url}/r1\n"
        "  No baseline run to compare with yet."
    )

    client = _client([first])
    _runner.run_suite(
        client, "t1", "Refund capability", lambda c, e: None, False, baseline=None
    )
    client.test_runs.get.assert_not_called()


def test_progress_is_a_line_per_change_in_a_log_and_one_rewritten_line_on_a_terminal():
    def shown(is_terminal: bool) -> str:
        stream = io.StringIO()
        stream.isatty = lambda: is_terminal
        with _runner.progress("Baseline", stream) as show:
            show("ran", 0, 2)
            show("ran", 2, 2)
            show("scored", 0, 2)
            show("scored", 0, 2)
            show("scored", 2, 2)
        return stream.getvalue()

    assert shown(False) == (
        "Baseline: 0/2 cases ran\n"
        "Baseline: 2/2 cases ran\n"
        "Baseline: 0/2 cases scored\n"
        "Baseline: 2/2 cases scored\n"
    )
    assert shown(True).startswith("\r\x1b[KBaseline: 0/2 cases ran\r\x1b[K")
    assert shown(True).endswith("Baseline: 2/2 cases scored\r\x1b[K")
    assert "\n" not in shown(True)


def test_run_suite_does_not_retry_when_the_only_unpassed_case_has_no_checks():
    client = _client([{"run_id": "r1", "results": [_result("c3", None)]}])

    _, _, failures = _runner.run_suite(
        client, "t1", "Refund capability", lambda c, e: None, True
    )

    assert failures == 0
    assert client.test_runs.run.call_count == 1


def _suite_cases(*cases: tuple[str, str]) -> MagicMock:
    """A client whose suite has these (ID, name) cases, a page each."""
    pages = [
        {
            "cases": [{"case_id": case_id, "name": name}],
            "next_offset": offset + 1 if offset + 1 < len(cases) else None,
        }
        for offset, (case_id, name) in enumerate(cases)
    ]
    client = MagicMock()
    client.test_suites.list_cases.side_effect = lambda test_suite_id, offset: pages[
        offset
    ]
    return client


def _case_ids(case_ids: list[str]) -> dict:
    return {"kind": "case_ids", "case_ids": case_ids}


def test_select_cases_takes_ids_or_names_in_the_suites_order_then_the_first_limit():
    client = _suite_cases(("c1", "Refund"), ("c2", "Exchange"), ("c3", "Refund late"))

    def select(wanted, limit):
        return _runner.select_cases(client, "t1", "Baseline", wanted, limit)

    assert select([], None) is None
    assert select(["Refund late", "c1"], None) == _case_ids(["c1", "c3"])
    assert select([], 2) == _case_ids(["c1", "c2"])
    assert select(["c3", "Exchange", "c1"], 2) == _case_ids(["c1", "c2"])

    empty = MagicMock()
    empty.test_suites.list_cases.return_value = {"cases": [], "next_offset": None}
    assert _runner.select_cases(empty, "t1", "Baseline", [], 3) is None


def test_select_cases_refuses_an_unknown_case_and_a_name_two_cases_share():
    client = _suite_cases(("c1", "Refund"), ("c2", "Refund"))

    with pytest.raises(
        _runner.RunnerError,
        match="No case with the name or ID 'Nope' in the test suite 'Baseline'",
    ):
        _runner.select_cases(client, "t1", "Baseline", ["c1", "Nope"], None)
    with pytest.raises(
        _runner.RunnerError,
        match="2 cases are named 'Refund' .* Pass one by its ID: c1, c2",
    ):
        _runner.select_cases(client, "t1", "Baseline", ["Refund"], None)


def test_run_suite_plays_only_the_picked_cases_and_retries_only_the_failed_ones():
    first = {"run_id": "r1", "results": [_result("c1", True), _result("c2", False)]}
    retry = {"run_id": "r2", "results": [_result("c2", True)]}
    client = _client([first, retry])

    _, text, failures = _runner.run_suite(
        client, "t1", "Baseline", lambda c, e: None, True, _case_ids(["c1", "c2"])
    )

    assert failures == 0 and "2 passed, 0 failed, 2 total" in text
    assert [
        call.kwargs["case_filter"] for call in client.test_runs.run.call_args_list
    ] == [_case_ids(["c1", "c2"]), _case_ids(["c2"])]


def test_test_run_passes_case_limit_and_baseline_on_and_exits_2_for_a_case_no_suite_has(
    tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    _runner.init(tmp_path, "support-agent", ["Baseline"])
    client = _suite_cases(("c1", "Refund"), ("c2", "Exchange"))
    client.test_suites.list.return_value = {
        "test_suites": [{"test_suite_id": "t1", "name": "Baseline"}],
        "next_offset": None,
    }
    client._internal_client.base_url = "https://api.judgmentlabs.ai"
    client.test_runs.run.return_value = {"run_id": "r1", "results": []}
    client.test_runs.get.return_value = {"baseline_run_id": None}
    cli = CliRunner()

    with (
        patch("judgeval.Judgeval", return_value=client),
        patch.object(_runner, "_load_traced_run"),
    ):
        picked = cli.invoke(
            app,
            ["test", "run", "--case", "Exchange", "--case", "c1", "--limit", "1"]
            + ["--baseline", "main-"],
        )
        unknown = cli.invoke(app, ["test", "run", "--case", "Nope"])

    assert picked.exit_code == 0, picked.output
    kwargs = client.test_runs.run.call_args.kwargs
    assert (kwargs["case_filter"], kwargs["baseline"]) == (
        _case_ids(["c1"]),
        {"candidate_prefix": "main-"},
    )
    assert unknown.exit_code == 2
    assert "Error: No case with the name or ID 'Nope'" in unknown.output
    assert client.test_runs.run.call_count == 1


def test_resolve_suites_takes_an_id_or_a_name_and_refuses_an_unknown_one():
    pages = {
        0: {
            "test_suites": [{"test_suite_id": "t1", "name": "Baseline"}],
            "next_offset": 1,
        },
        1: {
            "test_suites": [{"test_suite_id": "t2", "name": "Refunds"}],
            "next_offset": None,
        },
    }
    client = MagicMock()
    client.test_suites.list.side_effect = lambda offset: pages[offset]

    assert _runner.resolve_suites(client, ["Refunds", "t1"]) == {
        "t2": "Refunds",
        "t1": "Baseline",
    }
    with pytest.raises(
        _runner.RunnerError, match="No test suite with the name or ID 'Nope'"
    ):
        _runner.resolve_suites(client, ["Nope"])


HANDED_OVER_RUN = """
from judgeval.testing import mockable
from judgeval.trace.tracer import Tracer

@mockable
def get_menu(restaurant):
    return {"items": []}

@Tracer.observe(span_type="agent")
def run(case, environment):
    return get_menu(case["input"])
"""


def test_a_case_started_here_is_played_from_its_file_as_test_run_would_play_it(
    tmp_path, monkeypatch, exported_spans
):
    monkeypatch.syspath_prepend(str(tmp_path))  # undoes load_run's own insert
    _runner.init(tmp_path, "lunch-agent", ["Baseline"])
    (tmp_path / ".judgment" / "run.py").write_text(HANDED_OVER_RUN)
    definition = {"tools": {"get_menu": [{"return": {"error": "504"}}]}}
    client = _client([])
    client.test_runs.start.return_value = _started(
        _case("c1", "down@1"),
        _case("c2"),
        environments={"down@1": {"description": None, "definition": definition}},
    )
    out = tmp_path / "cases"

    line = _runner.hand_over(client, "t1", "Baseline", out, candidate="abc")
    _runner.play(tmp_path, out / "c1.json")
    _runner.play(tmp_path, out / "c2.json")

    assert line == (
        f"Baseline: 2 cases in {out}, run "
        "https://app.judgmentlabs.ai/org/o1/project/p1/offline-tests/t1/runs/r1"
    )
    client.test_runs.start.assert_called_once_with("t1", candidate="abc")
    assert json.loads((out / "c1.json").read_text()) == {
        "run_id": "r1",
        "case": _case("c1", "down@1"),
        "environment": definition,
    }
    played = {
        span.attributes[AttributeKeys.JUDGMENT_TEST_CASE_ID]: (
            span.attributes[AttributeKeys.JUDGMENT_TEST_RUN_ID],
            json.loads(span.attributes[AttributeKeys.JUDGMENT_OUTPUT]),
        )
        for span in exported_spans
    }
    assert played == {
        "c1": ("r1", {"error": "504"}),
        "c2": ("r1", {"items": []}),
    }


def test_start_refuses_a_folder_that_already_holds_case_files(tmp_path):
    _runner.init(tmp_path, "lunch-agent", ["Baseline"])
    out = tmp_path / "cases"
    out.mkdir()
    (out / "c1.json").write_text("{}")

    with patch("judgeval.Judgeval") as judgeval:
        with pytest.raises(_runner.RunnerError, match="is not empty"):
            list(_runner.start_suites(tmp_path, [], None, out))

    judgeval.assert_not_called()
    assert (out / "c1.json").read_text() == "{}"


def test_hand_over_never_replaces_a_case_file(tmp_path):
    client = _client([])
    client.test_runs.start.return_value = _started(_case("c1"))
    out = tmp_path / "cases"
    out.mkdir()
    (out / "c1.json").write_text("{}")

    with pytest.raises(FileExistsError):
        _runner.hand_over(client, "t1", "Baseline", out)

    assert (out / "c1.json").read_text() == "{}"


def _handed_over(case_id: str) -> dict:
    return {"run_id": "r1", "case": _case(case_id), "environment": None}


def test_wait_for_result_returns_the_cases_own_result_once_it_is_scored(monkeypatch):
    monkeypatch.setattr(_runner.time, "sleep", lambda seconds: None)
    unscored = {**_result("c2", None), "scored_at": None}
    scored = {**_result("c2", False), "scored_at": "2026-12-02T15:00:00Z"}
    other = {**_result("c1", True), "scored_at": "2026-12-02T15:00:00Z"}
    client = MagicMock()
    client.test_runs.results.side_effect = [
        {"results": [other, unscored]},
        {"results": [other, scored]},
    ]

    result = _runner.wait_for_result(client, _handed_over("c2"), timeout_seconds=60)

    assert result == scored
    assert _runner.failed_check_lines(result) == [
        "Refund issued: expected eq Issued, got Not attempted"
    ]


def test_wait_for_result_times_out_naming_the_case_and_the_run():
    client = MagicMock()
    client.test_runs.results.return_value = {
        "results": [{**_result("c1", None), "scored_at": None}]
    }

    with pytest.raises(TimeoutError, match="Case c1 of run r1 is unscored"):
        _runner.wait_for_result(client, _handed_over("c1"), timeout_seconds=-1)


def test_test_result_exits_1_with_the_failed_checks_and_takes_the_file_from_the_environment(
    tmp_path, monkeypatch
):
    case_file = tmp_path / "c1.json"
    case_file.write_text(json.dumps(_handed_over("c1")))
    monkeypatch.setenv("JUDGMENT_TEST_CASE", str(case_file))
    client = MagicMock()
    client.test_runs.results.return_value = {
        "results": [{**_result("c1", False), "scored_at": "2026-12-02T15:00:00Z"}]
    }
    cli = CliRunner()

    with patch("judgeval.cli._project_client", return_value=client):
        failed = cli.invoke(app, ["test", "result"])

    assert failed.exit_code == 1
    assert "Refund issued: expected eq Issued, got Not attempted" in failed.output


def test_test_play_exits_2_with_a_message_for_a_missing_or_half_written_case_file(
    tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    _runner.init(tmp_path, "lunch-agent", [])
    half_written = tmp_path / "c1.json"
    half_written.write_text('{"run_id": "r1", "case"')
    cli = CliRunner()

    missing = cli.invoke(app, ["test", "play", str(tmp_path / "absent.json")])
    truncated = cli.invoke(app, ["test", "play", str(half_written)])

    assert (missing.exit_code, truncated.exit_code) == (2, 2)
    assert "No test case file at" in missing.output
    assert "is not valid JSON" in truncated.output
