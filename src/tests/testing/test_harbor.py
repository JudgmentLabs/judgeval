from __future__ import annotations

import json
import os
from unittest.mock import MagicMock, patch

import pytest

from judgeval.testing import _harbor, _runner


def _case(case_id: str) -> dict:
    return {"case_id": case_id, "input": f"lunch for {case_id}", "headers": {}}


@pytest.fixture
def agent(tmp_path, monkeypatch):
    """An agent folder with .judgment/, a Dockerfile and a .env holding a secret."""
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-secret")
    monkeypatch.setenv("JUDGMENT_API_KEY", "jk-secret")
    monkeypatch.setenv("JUDGMENT_ORG_ID", "o1")
    monkeypatch.delenv("JUDGMENT_API_URL", raising=False)
    _runner.init(tmp_path, "Lunch Agent", ["Baseline"])
    (tmp_path / "Dockerfile").write_text("FROM python:3.13-slim\n")
    (tmp_path / ".env").write_text("ANTHROPIC_API_KEY=sk-secret\n")
    return tmp_path


def _client(scored_at: str | None = "2026-12-02T15:00:00Z") -> MagicMock:
    client = MagicMock()
    client._internal_client.base_url = "https://api.judgmentlabs.ai"
    client._organization_id, client._project_id = "o1", "p1"
    client.test_suites.list.return_value = {
        "test_suites": [{"test_suite_id": "t1", "name": "Baseline"}],
        "next_offset": None,
    }
    client.test_suites.list_cases.return_value = {
        "cases": [{"case_id": "c2", "name": "Thai lunch for 8"}],
        "next_offset": None,
    }
    client.test_runs.start.return_value = {
        "run_id": "r1",
        "test_suite_version": 1,
        "cases": [_case("c1"), _case("c2")],
    }
    client.test_runs.results.return_value = {
        "results": [
            {"case_id": "c1", "passed": True, "checks": [], "scored_at": scored_at},
            {
                "case_id": "c2",
                "passed": False,
                "scored_at": scored_at,
                "checks": [
                    {
                        "judge_id": "j1",
                        "judge_name": "Order priced",
                        "op": "eq",
                        "passed": False,
                        "expected": True,
                        "judge_output": False,
                        "error_message": None,
                        "reason": "No total given.",
                    }
                ],
            },
        ]
    }
    return client


def _run(agent, client, retry_failures=False):
    with (
        patch("judgeval.Judgeval", return_value=client),
        patch.object(_harbor.shutil, "which", return_value="/usr/bin/tool"),
        patch.object(_harbor.subprocess, "run") as run,
    ):
        failures = _harbor.run_suites(agent, [], None, retry_failures, concurrency=3)
    return failures, [call.args[0] for call in run.call_args_list]


def test_run_suites_builds_the_image_plays_a_task_per_case_and_counts_failures(agent):
    client = _client()

    failures, commands = _run(agent, client)

    assert failures == 1
    assert commands[0] == [
        "docker",
        "build",
        "-q",
        "-t",
        "judgment-test-lunch-agent",
        str(agent),
    ]
    tasks = agent / ".judgment" / "harbor" / "tasks"
    assert commands[1] == [
        "harbor",
        "run",
        "--yes",
        "--agent",
        "oracle",
        "--path",
        str(tasks),
        "--jobs-dir",
        str(agent / ".judgment" / "harbor" / "jobs"),
        "--n-concurrent",
        "3",
    ]
    assert sorted(path.name for path in tasks.iterdir()) == ["c1", "c2"]
    # tomllib is 3.11+, and judgeval supports 3.10.
    config = (tasks / "c2" / "task.toml").read_text()
    assert 'docker_image = "judgment-test-lunch-agent"' in config
    for name in ["ANTHROPIC_API_KEY", "JUDGMENT_API_KEY", "JUDGMENT_ORG_ID"]:
        assert f'{name} = "${{{name}:-}}"' in config
    # Unset here, so the container keeps judgeval's default URL.
    assert "JUDGMENT_API_URL" not in config
    for folder in ("solution", "tests"):
        handed_over = json.loads((tasks / "c2" / folder / "case.json").read_text())
        assert (handed_over["run_id"], handed_over["case"]["case_id"]) == ("r1", "c2")
    assert (
        "test play /solution/case.json"
        in (tasks / "c2" / "solution" / "solve.sh").read_text()
    )
    assert (
        "test result /tests/case.json"
        in (tasks / "c2" / "tests" / "test.sh").read_text()
    )
    written = "".join(path.read_text() for path in tasks.rglob("*") if path.is_file())
    assert "sk-secret" not in written and "jk-secret" not in written
    assert (agent / ".judgment" / "harbor" / ".gitignore").read_text() == "*\n"


def test_run_suites_prints_the_failed_checks_as_test_run_does(agent, capsys):
    _run(agent, _client())

    out = capsys.readouterr().out
    assert "Baseline: 1 passed, 1 failed, 2 total" in out
    assert "FAILED Thai lunch for 8" in out
    assert "No total given." in out


def test_retry_failures_plays_only_the_failed_cases_again_and_counts_the_retry(
    agent, capsys
):
    client = _client()
    first, results = client.test_runs.start.return_value, client.test_runs.results
    passed = {"case_id": "c2", "passed": True, "checks": [], "scored_at": "later"}
    client.test_runs.start.side_effect = [
        first,
        {"run_id": "r2", "test_suite_version": 1, "cases": [_case("c2")]},
    ]
    results.side_effect = [results.return_value, {"results": [passed]}]

    failures, commands = _run(agent, client, retry_failures=True)

    assert failures == 0
    assert [command[:2] for command in commands] == [
        ["docker", "build"],
        ["harbor", "run"],
        ["harbor", "run"],
    ]
    assert client.test_runs.start.call_args.kwargs["case_filter"] == {
        "kind": "case_ids",
        "case_ids": ["c2"],
    }
    tasks = agent / ".judgment" / "harbor" / "tasks"
    assert [path.name for path in tasks.iterdir()] == ["c2"]
    out = capsys.readouterr().out
    assert "Baseline: 2 passed, 0 failed, 2 total" in out
    assert "runs/r2" in out


def test_case_and_limit_start_the_run_with_only_the_picked_cases(agent):
    client = _client()
    with (
        patch("judgeval.Judgeval", return_value=client),
        patch.object(_harbor.shutil, "which", return_value="/usr/bin/tool"),
        patch.object(_harbor.subprocess, "run"),
    ):
        _harbor.run_suites(agent, [], None, False, 3, ["Thai lunch for 8"], 1)

    assert client.test_runs.start.call_args.kwargs["case_filter"] == {
        "kind": "case_ids",
        "case_ids": ["c2"],
    }


def test_compose_overlays_reach_every_container_harbor_starts(agent):
    overlay = agent / "host-network.yaml"
    overlay.write_text("services:\n  main:\n    network_mode: host\n")
    with (
        patch("judgeval.Judgeval", return_value=_client()),
        patch.object(_harbor.shutil, "which", return_value="/usr/bin/tool"),
        patch.object(_harbor.subprocess, "run") as run,
    ):
        _harbor.run_suites(agent, [], None, False, 3, compose=[overlay])

    assert run.call_args_list[1].args[0][-2:] == [
        "--extra-docker-compose",
        str(overlay),
    ]


def test_run_suites_refuses_to_report_a_run_with_unscored_cases(agent):
    with pytest.raises(_runner.RunnerError, match="2 of 2 cases were not scored"):
        _run(agent, _client(scored_at=None))


def test_run_suites_needs_a_dockerfile(agent):
    (agent / "Dockerfile").unlink()

    with pytest.raises(_runner.RunnerError, match="needs a Dockerfile"):
        _run(agent, _client())


def test_harbor_is_fetched_with_uvx_when_it_is_not_installed():
    with patch.object(_harbor.shutil, "which", side_effect=lambda name: name == "uvx"):
        assert _harbor.harbor_command() == ["uvx", "--from", "harbor", "harbor"]
    with patch.object(_harbor.shutil, "which", return_value=None):
        with pytest.raises(_runner.RunnerError, match="needs Harbor"):
            _harbor.harbor_command()


def test_run_suites_reads_the_agents_env_file_so_harbor_can_pass_its_values_on(
    agent, monkeypatch
):
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    (agent / ".env").write_text("ANTHROPIC_API_KEY=sk-from-file\n")

    with patch.dict(os.environ):
        _run(agent, _client())
        assert os.environ["ANTHROPIC_API_KEY"] == "sk-from-file"


def test_run_suites_passes_on_an_api_url_that_is_set(agent, monkeypatch):
    monkeypatch.setenv("JUDGMENT_API_URL", "https://staging.api.judgmentlabs.ai")

    _run(agent, _client())

    config = (agent / ".judgment" / "harbor" / "tasks" / "c1" / "task.toml").read_text()
    assert 'JUDGMENT_API_URL = "${JUDGMENT_API_URL:-}"' in config
