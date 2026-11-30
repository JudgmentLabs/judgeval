from __future__ import annotations

import json
from unittest.mock import MagicMock

import pytest
from typer.testing import CliRunner

from judgeval.cli import app
from judgeval.testing import _environments
from judgeval.testing._runner import RunnerError

DOWN = {"tools": {"create_ticket": [{"return": {"error": "service unavailable"}}]}}


def _client(stored: dict[str, tuple[int, dict]]) -> MagicMock:
    """A client whose project has `stored`: each name's latest version and definition."""
    client = MagicMock()
    environments = client.test_environments
    environments.list.return_value = {
        "test_environments": [
            {"name": name, "version": version} for name, (version, _) in stored.items()
        ]
    }
    environments.get.side_effect = lambda name, version: {
        "name": name,
        "version": version,
        "description": f"About {name}.",
        "definition": stored[name][1],
    }
    environments.create.return_value = {"version": 1}
    environments.add_version.side_effect = lambda name, *_: {
        "version": stored[name][0] + 1
    }
    return client


def _write(root, name: str, data: dict) -> None:
    folder = root / ".judgment" / "environments"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{name}.json").write_text(json.dumps(data))


def test_push_creates_a_new_environment_adds_a_changed_one_and_leaves_the_rest(
    tmp_path,
):
    _write(tmp_path, "baseline", {"seed": {"orders": [1]}})
    _write(tmp_path, "ticket-down", {**DOWN, "description": "Ticket filing is down."})
    _write(tmp_path, "edge", {"seed": {"orders": [2]}})
    client = _client({"baseline": (3, {"seed": {"orders": [1]}}), "edge": (1, {})})

    lines = _environments.push(client, tmp_path, [])

    assert lines == [
        "baseline@3 unchanged",
        "edge@2 added; cases that name edge@1 stay on it until you change them",
        "ticket-down@1 created",
    ]
    client.test_environments.create.assert_called_once_with(
        "ticket-down", DOWN, "Ticket filing is down."
    )
    client.test_environments.add_version.assert_called_once_with(
        "edge", {"seed": {"orders": [2]}}, None
    )


def test_push_publishes_only_the_named_files_and_refuses_a_name_with_no_file(tmp_path):
    _write(tmp_path, "baseline", {"seed": {}})
    _write(tmp_path, "ticket-down", DOWN)
    client = _client({})

    assert _environments.push(client, tmp_path, ["ticket-down"]) == [
        "ticket-down@1 created"
    ]
    with pytest.raises(
        RunnerError, match="No file in .judgment/environments/ for: nope"
    ):
        _environments.push(client, tmp_path, ["nope"])


def test_push_refuses_a_file_with_a_key_an_environment_does_not_take(tmp_path):
    _write(tmp_path, "baseline", {"seeds": {}})

    with pytest.raises(RunnerError, match="does not take: seeds"):
        _environments.push(_client({}), tmp_path, [])


def test_pull_writes_each_environment_as_a_file_that_push_sees_as_unchanged(tmp_path):
    client = _client({"ticket-down": (2, DOWN)})
    _write(tmp_path, "baseline", {"seed": {"mine": True}})
    client.test_environments.list.return_value["test_environments"].append(
        {"name": "baseline", "version": 1}
    )

    lines = _environments.pull(client, tmp_path)

    assert lines == [
        "ticket-down@2 written to .judgment/environments/ticket-down.json",
        "baseline@1 skipped: .judgment/environments/baseline.json exists",
    ]
    written = tmp_path / ".judgment" / "environments" / "ticket-down.json"
    assert json.loads(written.read_text()) == {
        "description": "About ticket-down.",
        **DOWN,
    }
    assert _environments.push(client, tmp_path, ["ticket-down"]) == [
        "ticket-down@2 unchanged"
    ]


def test_env_push_exits_2_with_a_message_outside_a_judgment_folder(
    tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)

    result = CliRunner().invoke(app, ["test", "env", "push"])

    assert result.exit_code == 2
    assert "Run `judgeval test init` here first." in result.output
