from __future__ import annotations

import json
from unittest.mock import MagicMock

import pytest

from judgeval import testing
from judgeval.testing import runner


def _check(passed: bool) -> dict:
    return {
        "passed": passed,
        "expected": "Refunded",
        "judge_output": "Refunded" if passed else "Handed off",
        "error_message": None,
    }


def _result(case_id: str, passed: bool) -> dict:
    return {"case_id": case_id, "passed": passed, "checks": [_check(passed)]}


def test_run_plays_each_case_in_its_environment_and_returns_the_scored_results(
    monkeypatch,
):
    monkeypatch.setattr(testing.time, "sleep", lambda seconds: None)
    definition = {"tools": {"lookup_order": [{"return": {"status": "shipped"}}]}}
    started = {
        "run_id": "r1",
        "test_suite_version": 1,
        "cases": [
            {"case_id": "c1", "input": "hi", "headers": {}, "environment": "down@1"},
            {"case_id": "c2", "input": "yo", "headers": {}, "environment": None},
        ],
        "environments": {"down@1": {"description": None, "definition": definition}},
    }
    unscored = {"cases_total": 2, "cases_scored": 1}
    scored = {"cases_total": 2, "cases_scored": 2}
    results = [_result("c1", True), _result("c2", False)]
    client = MagicMock()
    client.base_url = "https://api.example.com"
    client._request.side_effect = [started, unscored, scored, {"results": results}]
    played = {}

    finished = testing.TestRunsFactory(client, "p1", "proj").run(
        "t1",
        lambda case, environment: played.update({case["case_id"]: environment}),
        candidate="sonnet",
    )

    assert played == {"c1": definition, "c2": None}
    assert finished == {"run_id": "r1", "summary": scored, "results": results}
    assert client._request.call_args_list[0].args[2] == {"candidate": "sonnet"}


def test_run_times_out_when_a_case_is_never_scored(monkeypatch):
    client = MagicMock()
    client.base_url = "https://api.example.com"
    client._request.side_effect = [
        {"run_id": "r1", "test_suite_version": 1, "cases": []},
        {"cases_total": 1, "cases_scored": 0},
    ]

    with pytest.raises(TimeoutError, match="0/1 cases scored in run r1"):
        testing.TestRunsFactory(client, "p1", "proj").run(
            "t1", lambda case, environment: None, timeout_seconds=-1
        )


def test_init_writes_a_folder_that_load_play_can_read_and_refuses_to_replace_it(
    tmp_path, monkeypatch
):
    (tmp_path / "my_agent.py").write_text("def run_agent(input): return input\n")
    monkeypatch.syspath_prepend(str(tmp_path))  # undoes load_play's own insert

    runner.init(tmp_path, "support-agent", ["Baseline"])

    config = json.loads((tmp_path / ".judgment" / "judgment.json").read_text())
    assert config == {"project": "support-agent", "suites": ["Baseline"]}
    assert callable(runner.load_play(tmp_path))
    with pytest.raises(FileExistsError):
        runner.init(tmp_path, "support-agent", [])


def test_ci_metadata_names_the_pull_request_and_job(tmp_path, monkeypatch):
    event = tmp_path / "event.json"
    event.write_text(
        json.dumps({"pull_request": {"number": 17, "html_url": "https://gh/pull/17"}})
    )
    for key, value in {
        "GITHUB_REPOSITORY": "acme/agent",
        "GITHUB_SHA": "abc",
        "GITHUB_SERVER_URL": "https://github.com",
        "GITHUB_RUN_ID": "9",
        "GITHUB_EVENT_PATH": str(event),
    }.items():
        monkeypatch.setenv(key, value)

    assert runner.ci_metadata() == {
        "repo": "acme/agent",
        "sha": "abc",
        "job_url": "https://github.com/acme/agent/actions/runs/9",
        "pr": 17,
        "pr_url": "https://gh/pull/17",
    }
    monkeypatch.delenv("GITHUB_REPOSITORY")
    assert runner.ci_metadata() == {}


def _client(runs: list[dict]) -> MagicMock:
    client = MagicMock()
    client._internal_client.base_url = "https://api.judgmentlabs.ai"
    client._organization_id, client._project_id = "o1", "p1"
    client.test_runs.run.side_effect = runs
    client.test_suites.list_cases.return_value = {
        "cases": [{"case_id": "c2", "name": "Refund over the limit"}],
        "next_offset": None,
    }
    return client


def test_run_suite_reports_failed_checks_and_retries_them_only_when_asked():
    first = {"run_id": "r1", "results": [_result("c1", True), _result("c2", False)]}
    retry = {"run_id": "r2", "results": [_result("c2", True)]}

    text, failures = runner.run_suite(
        _client([first]), "t1", "Refund capability", lambda c, e: None, False
    )

    assert failures == 1
    assert text == (
        "### Refund capability: 1/2 passed ([run](https://app.judgmentlabs.ai"
        "/org/o1/project/p1/offline-tests/t1/runs/r1))\n"
        "- **Refund over the limit**\n"
        "  - expected `Refunded`, got `Handed off`"
    )

    client = _client([first, retry])
    text, failures = runner.run_suite(
        client, "t1", "Refund capability", lambda c, e: None, True, candidate="x"
    )

    assert failures == 0
    assert "2/2 passed" in text and "retry of failed cases" in text
    assert client.test_runs.run.call_args.kwargs == {
        "candidate": "x",
        "case_filter": {"kind": "last_failures", "run_id": "r1"},
    }


def test_resolve_suites_takes_an_id_or_a_name_and_refuses_an_unknown_one():
    client = MagicMock()
    client.test_suites.list.side_effect = lambda offset: {
        0: {
            "test_suites": [{"test_suite_id": "t1", "name": "Baseline"}],
            "next_offset": 1,
        },
        1: {
            "test_suites": [{"test_suite_id": "t2", "name": "Refunds"}],
            "next_offset": None,
        },
    }[offset]

    assert runner.resolve_suites(client, ["Refunds", "t1"]) == {
        "t2": "Refunds",
        "t1": "Baseline",
    }
    with pytest.raises(ValueError, match="0 test suites match 'Nope'"):
        runner.resolve_suites(client, ["Nope"])
