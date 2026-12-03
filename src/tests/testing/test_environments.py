from __future__ import annotations

import json
from unittest.mock import MagicMock

import pytest
from typer.testing import CliRunner

from judgeval.cli import app
from judgeval.testing import _environments
from judgeval.testing._runner import RunnerError

NO_VERSION_SKIPPED = (
    "skipped: .judgment/environments/baseline.json exists "
    '(it has no "version"; add --force to replace it)'
)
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


def _judgment(history: dict[str, list[dict]]) -> MagicMock:
    """A client that publishes into `history`: each name's definitions, @1 first."""
    client = MagicMock()
    environments = client.test_environments
    environments.list.side_effect = lambda: {
        "test_environments": [
            {"name": name, "version": len(versions)}
            for name, versions in history.items()
        ]
    }
    environments.get.side_effect = lambda name, version: {
        "version": version,
        "definition": history[name][version - 1],
    }

    def publish(name, definition, description):
        history.setdefault(name, []).append(definition)
        return {"version": len(history[name])}

    environments.create.side_effect = publish
    environments.add_version.side_effect = publish
    return client


def _write(root, name: str, data: dict) -> None:
    folder = root / ".judgment" / "environments"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{name}.json").write_text(json.dumps(data))


def _file(root, name: str) -> dict:
    return json.loads(
        (root / ".judgment" / "environments" / f"{name}.json").read_text()
    )


def test_push_creates_a_new_environment_adds_a_changed_one_and_leaves_the_rest(
    tmp_path,
):
    _write(tmp_path, "baseline", {"version": 3, "seed": {"orders": [1]}})
    _write(tmp_path, "ticket-down", {**DOWN, "description": "Ticket filing is down."})
    _write(tmp_path, "edge", {"version": 1, "seed": {"orders": [2]}})
    client = _client({"baseline": (3, {"seed": {"orders": [1]}}), "edge": (1, {})})

    lines = list(_environments.push(client, tmp_path, []))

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

    assert list(_environments.push(client, tmp_path, ["ticket-down"])) == [
        "ticket-down@1 created"
    ]
    with pytest.raises(
        RunnerError, match="No file in .judgment/environments/ for: nope"
    ):
        list(_environments.push(client, tmp_path, ["nope"]))


def test_push_refuses_a_file_with_a_key_an_environment_does_not_take(tmp_path):
    _write(tmp_path, "baseline", {"seeds": {}})

    with pytest.raises(RunnerError, match="does not take: seeds"):
        list(_environments.push(_client({}), tmp_path, []))


def test_pull_writes_each_environment_as_a_file_that_push_sees_as_unchanged(tmp_path):
    client = _client({"ticket-down": (2, DOWN)})
    _write(tmp_path, "baseline", {"seed": {"mine": True}})
    client.test_environments.list.return_value["test_environments"].append(
        {"name": "baseline", "version": 1}
    )

    lines = list(_environments.pull(client, tmp_path, []))

    assert lines == [
        "ticket-down@2 written to .judgment/environments/ticket-down.json",
        f"baseline@1 {NO_VERSION_SKIPPED}",
    ]
    written = tmp_path / ".judgment" / "environments" / "ticket-down.json"
    assert json.loads(written.read_text()) == {
        "version": 2,
        "description": "About ticket-down.",
        **DOWN,
    }
    assert list(_environments.push(client, tmp_path, ["ticket-down"])) == [
        "ticket-down@2 unchanged"
    ]


def test_pull_keeps_a_file_saved_while_its_version_was_being_fetched(tmp_path):
    client = _client({"baseline": (1, DOWN)})
    fetch = client.test_environments.get.side_effect

    def save_then_fetch(name, version):
        _write(tmp_path, name, {"seed": {"mine": True}})
        return fetch(name, version)

    client.test_environments.get.side_effect = save_then_fetch

    assert list(_environments.pull(client, tmp_path, [])) == [
        f"baseline@1 {NO_VERSION_SKIPPED}"
    ]
    saved = tmp_path / ".judgment" / "environments" / "baseline.json"
    assert json.loads(saved.read_text()) == {"seed": {"mine": True}}


def test_push_adds_a_version_when_a_value_changes_from_true_to_1(tmp_path):
    published = {"tools": {"lookup": [{"return": {"found": True}}]}}
    _write(
        tmp_path,
        "edge",
        {"version": 1, "tools": {"lookup": [{"return": {"found": 1}}]}},
    )
    client = _client({"edge": (1, published)})

    assert list(_environments.push(client, tmp_path, ["edge"]))[0].startswith(
        "edge@2 added"
    )


def test_push_publishes_nothing_when_any_file_cannot_be_published(tmp_path):
    _write(tmp_path, "baseline", DOWN)
    _write(tmp_path, "Bad.Name", DOWN)
    client = _client({})

    with pytest.raises(RunnerError, match="Bad.Name"):
        list(_environments.push(client, tmp_path, []))

    client.test_environments.create.assert_not_called()


def test_push_publishes_a_repeated_name_once_and_says_when_only_a_description_differs(
    tmp_path,
):
    _write(tmp_path, "edge", {"version": 1, **DOWN, "description": "New words."})
    _write(tmp_path, "new", DOWN)
    client = _client({"edge": (1, DOWN)})

    assert list(_environments.push(client, tmp_path, ["new", "new", "edge"])) == [
        "new@1 created",
        "edge@1 unchanged; its description differs and is published with the "
        "next change to the definition",
    ]
    client.test_environments.add_version.assert_not_called()


def test_pull_says_so_when_the_project_has_no_environments(tmp_path):
    assert list(_environments.pull(_client({}), tmp_path, [])) == [
        "This project has no test environments."
    ]
    assert not (tmp_path / ".judgment").exists()


def test_env_push_exits_2_with_a_message_outside_a_judgment_folder(
    tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)

    result = CliRunner().invoke(app, ["test", "env", "push"])

    assert result.exit_code == 2
    assert "Run `judgeval test init` here first." in result.output


def test_status_says_how_each_file_stands_and_changes_nothing(tmp_path):
    old, new = {"seed": {"orders": [1]}}, {"seed": {"orders": [2]}}
    _write(tmp_path, "current", {"version": 2, **new})
    _write(tmp_path, "behind", {"version": 1, **old})
    _write(tmp_path, "edited", {"version": 2, "seed": {"mine": True}})
    _write(tmp_path, "local", DOWN)
    client = _client(
        {"current": (2, new), "behind": (2, new), "edited": (2, new), "cloud": (1, {})}
    )
    client.test_environments.get.side_effect = lambda name, version: {
        "definition": new if version == 2 else old
    }
    folder = tmp_path / ".judgment" / "environments"
    before = {path.name: path.read_text() for path in folder.iterdir()}

    assert list(_environments.status(client, tmp_path)) == [
        "behind: @1, unchanged; Judgment has @2 (pull behind to update)",
        "cloud: only in Judgment (@1); pull writes it",
        "current: @2, unchanged (latest)",
        "edited: @2 with changes; push adds @3",
        "local: only local; push creates @1",
    ]
    client.test_environments.create.assert_not_called()
    client.test_environments.add_version.assert_not_called()
    assert {path.name: path.read_text() for path in folder.iterdir()} == before


def test_pull_with_force_replaces_only_the_named_file(tmp_path):
    mine = {"seed": {"mine": True}}
    _write(tmp_path, "baseline", mine)
    _write(tmp_path, "edge", mine)
    client = _client({"baseline": (2, DOWN), "edge": (1, DOWN)})

    assert list(_environments.pull(client, tmp_path, ["baseline"], force=True)) == [
        "baseline@2 written to .judgment/environments/baseline.json"
    ]
    folder = tmp_path / ".judgment" / "environments"
    assert json.loads((folder / "baseline.json").read_text()) == {
        "version": 2,
        "description": "About baseline.",
        **DOWN,
    }
    assert json.loads((folder / "edge.json").read_text()) == mine


BASELINE = {
    "seed": {"kb": ["stove"], "orders": [1]},
    "tools": {"lookup": [{"return": 1}]},
}


def test_push_resolves_extends_sends_the_base_first_and_writes_each_version(tmp_path):
    _write(tmp_path, "baseline", BASELINE)
    _write(tmp_path, "down", {"extends": "baseline", "seed": {"kb": None}, **DOWN})
    history: dict[str, list[dict]] = {}
    client = _judgment(history)

    assert list(_environments.push(client, tmp_path, ["down"])) == [
        "baseline@1 created",
        "down@1 created",
    ]
    _write(tmp_path, "baseline", {"version": 1, "seed": {"kb": [], "orders": [2]}})
    add = client.test_environments.add_version.side_effect

    def someone_publishes_the_base_first(name, definition, description):
        if name == "baseline" and len(history["baseline"]) == 1:
            history["baseline"].append({})
        return add(name, definition, description)

    client.test_environments.add_version.side_effect = someone_publishes_the_base_first
    assert list(_environments.push(client, tmp_path, ["baseline"])) == [
        "baseline@3 added, but someone published @2 since you checked; "
        "check with judgeval test env status",
        "down@2 added; cases that name down@1 stay on it until you change them",
    ]

    assert history["down"] == [
        {
            "seed": {"orders": [1]},
            "tools": {**BASELINE["tools"], **DOWN["tools"]},
            "extends": "baseline@1",
        },
        {"seed": {"orders": [2]}, **DOWN, "extends": "baseline@3"},
    ]
    assert _file(tmp_path, "baseline") == {
        "version": 3,
        "seed": {"kb": [], "orders": [2]},
    }
    assert _file(tmp_path, "down") == {
        "version": 2,
        "extends": "baseline",
        "seed": {"kb": None},
        **DOWN,
    }


def test_push_refuses_a_file_behind_with_changes_and_sends_nothing(tmp_path):
    history = {name: [{"seed": {"n": n}} for n in (1, 2, 3)] for name in ("a", "b")}
    _write(tmp_path, "a", {"version": 2, "seed": {"n": "mine"}})
    _write(tmp_path, "b", {"version": 2, "seed": {"n": 2}})
    client = _judgment(history)

    with pytest.raises(RunnerError) as refused:
        list(_environments.push(client, tmp_path, []))
    assert str(refused.value) == (
        "a.json was pulled as @2 and has changes, but Judgment has @3. Save your "
        "changes, run judgeval test env pull a --force, and make them again."
    )
    client.test_environments.add_version.assert_not_called()
    assert list(_environments.push(client, tmp_path, ["b"])) == [
        "b@2 unchanged; Judgment has @3 (judgeval test env pull b to update)"
    ]


def test_pull_writes_a_version_as_its_changes_to_the_base_and_push_sees_it_unchanged(
    tmp_path,
):
    _write(tmp_path, "baseline", BASELINE)
    _write(tmp_path, "edge", {"extends": "baseline", "seed": {"orders": [2]}})
    client = _judgment({})
    list(_environments.push(client, tmp_path, []))
    _write(
        tmp_path,
        "edge",
        {"version": 1, "extends": "baseline", "seed": {"kb": None, "orders": [3]}},
    )
    list(_environments.push(client, tmp_path, ["edge"]))
    _write(tmp_path, "edge", {"version": 2, "extends": "baseline", "seed": {}})

    assert list(_environments.pull(client, tmp_path, ["edge@2"], force=True)) == [
        "edge@2 written to .judgment/environments/edge.json"
    ]
    assert _file(tmp_path, "edge") == {
        "version": 2,
        "extends": "baseline",
        "seed": {"kb": None, "orders": [3]},
    }
    assert list(_environments.push(client, tmp_path, ["edge"])) == [
        "baseline@1 unchanged",
        "edge@2 unchanged",
    ]


def test_pull_of_a_child_alone_writes_its_base_at_the_version_it_is_built_on(tmp_path):
    base_v1 = {"seed": {"orders": [1], "coupon": "x"}}
    client = _judgment(
        {
            "baseline": [base_v1, {"seed": {}}],
            "child": [{"seed": {"orders": [1]}, "extends": "baseline@1"}],
        }
    )

    assert list(_environments.pull(client, tmp_path, ["child"])) == [
        "child@1 written to .judgment/environments/child.json",
        "baseline@1 written to .judgment/environments/baseline.json; "
        "child@1 is built on it",
    ]
    assert _file(tmp_path, "baseline") == {"version": 1, **base_v1}
    assert list(_environments.status(client, tmp_path)) == [
        "baseline: @1, unchanged; Judgment has @2 (pull baseline to update)",
        "child: @1, unchanged (latest)",
    ]


def test_status_adopts_a_matching_version_and_sees_a_child_built_on_an_older_base(
    tmp_path,
):
    moved = {"seed": {"kb": ["stove", "oven"], "orders": [1]}}
    changes = {"seed": {"orders": [2]}}
    _write(tmp_path, "baseline", moved)
    _write(tmp_path, "edge", {"version": 1, "extends": "baseline", **changes})
    client = _judgment(
        {
            "baseline": [BASELINE, moved],
            "edge": [
                {
                    **BASELINE,
                    "seed": {"kb": ["stove"], "orders": [2]},
                    "extends": "baseline@1",
                }
            ],
        }
    )

    assert list(_environments.status(client, tmp_path)) == [
        'baseline: no "version"; same as @2, push writes "version": 2',
        "edge: @1, unchanged; built on baseline@1, baseline.json is @2, push adds @2",
    ]
    assert _file(tmp_path, "baseline") == moved
    assert list(_environments.push(client, tmp_path, ["baseline"]))[0] == (
        'baseline@2 unchanged; "version": 2 written to baseline.json'
    )
    assert _file(tmp_path, "baseline") == {"version": 2, **moved}
    client.test_environments.create.assert_not_called()
