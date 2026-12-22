from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from judgeval_harbor import _trials as trials
from judgeval_harbor._upload import otlp

RESULT = {
    "id": "trial-1",
    "started_at": "2026-12-21T00:00:00Z",
    "task_name": "fix-bug",
    "trial_name": "fix-bug__a",
    "finished_at": "2026-12-21T00:01:00Z",
    "agent_info": {"name": "codex", "version": "1", "model_info": {"name": "gpt"}},
    "verifier_result": {"rewards": {"reward": 0.0}},
}
RUN = trials.run_labels("bench@1", None, "acme", "sam")
LABELS = {
    **RUN,
    "judgment.agent_version": "codex 1",
    "harbor.agent": "codex",
    "harbor.model": "gpt",
    "harbor.task": "fix-bug",
    "harbor.trial": "fix-bug__a",
    "harbor.reward.reward": 0.0,
}
CHILD = {
    "trajectory_id": "child",
    "agent": {"name": "helper", "model_name": "gpt"},
    "steps": [
        {
            "step_id": 1,
            "source": "agent",
            "message": "found it",
            "timestamp": "2026-12-21T00:00:03Z",
        }
    ],
}
TRAJECTORY = {
    "agent": {"name": "codex", "model_name": "gpt"},
    "subagent_trajectories": [CHILD],
    "steps": [
        {
            "step_id": 1,
            "source": "user",
            "message": "Fix it",
            "timestamp": "2026-12-21T00:00:00Z",
        },
        {
            "step_id": 2,
            "source": "agent",
            "message": "",
            "timestamp": "2026-12-21T00:00:02Z",
            "tool_calls": [
                {
                    "tool_call_id": "c1",
                    "function_name": "spawn",
                    "arguments": {"task": "look"},
                }
            ],
            "observation": {
                "results": [
                    {
                        "source_call_id": "c1",
                        "content": "found it",
                        "subagent_trajectory_ref": [{"trajectory_id": "child"}],
                    }
                ]
            },
            "metrics": {
                "prompt_tokens": 100,
                "cached_tokens": 60,
                "completion_tokens": 5,
            },
        },
        {
            "step_id": 3,
            "source": "agent",
            "message": "Done",
            "timestamp": "2026-12-21T00:00:09Z",
        },
    ],
}


def write_trial(trial: Path, result=RESULT, trajectory=TRAJECTORY, antigravity_log=""):
    agent = trial / "agent"
    agent.mkdir(parents=True, exist_ok=True)
    (agent / "trajectory.json").unlink(missing_ok=True)
    if trajectory:
        (agent / "trajectory.json").write_text(json.dumps(trajectory))
    (agent / "antigravity-stream.jsonl").write_text(antigravity_log)
    (trial / "config.json").write_text(json.dumps({"trial_name": trial.name}))
    (trial / "result.json").write_text(json.dumps(result))


@pytest.fixture
def spans_of(tmp_path):
    def convert(result=RESULT, trajectory=TRAJECTORY, antigravity_log=""):
        write_trial(tmp_path / "trial", result, trajectory, antigravity_log)
        [spans] = trials.trial_traces(tmp_path / "trial", RUN)
        return spans

    return convert


def test_a_trial_becomes_one_labelled_trace_with_its_subagent_nested(spans_of):
    spans = spans_of()
    names = {s["spanId"]: s["name"] for s in spans}
    assert [(s["name"], names.get(s["parentSpanId"])) for s in spans] == [
        ("codex", None),
        ("gpt", "codex"),
        ("spawn", "codex"),
        ("helper", "spawn"),
        ("gpt", "helper"),
        ("gpt", "codex"),
    ]
    for span in spans:
        assert {key: span["attributes"].get(key) for key in LABELS} == LABELS
    assert json.loads(spans[-1]["attributes"]["judgment.conversation.observation"])[
        "input"
    ] == [
        {
            "type": "message",
            "role": "user",
            "content": [{"type": "text", "text": "Fix it"}],
        },
        {
            "type": "tool_call",
            "call_id": "c1",
            "name": "spawn",
            "arguments": {"task": "look"},
        },
        {
            "type": "tool_result",
            "call_id": "c1",
            "output": [{"type": "text", "text": "found it"}],
        },
    ]


def test_importing_twice_produces_the_same_spans(spans_of):
    assert spans_of() == spans_of()


def test_claude_subagent_steps_get_their_own_conversation(spans_of):
    trajectory = copy.deepcopy(TRAJECTORY)
    sidechain = {"is_sidechain": True, "agent_id": "a1"}
    trajectory["steps"][2:2] = [
        {
            "step_id": 8,
            "source": "user",
            "message": "look",
            "extra": sidechain,
            "timestamp": "2026-12-21T00:00:04Z",
        },
        {
            "step_id": 9,
            "source": "agent",
            "message": "secret",
            "extra": sidechain,
            "timestamp": "2026-12-21T00:00:05Z",
        },
    ]
    spans = spans_of(RESULT, trajectory)
    names = {s["spanId"]: s["name"] for s in spans}
    assert spans[:-3] == spans_of()[:-1]
    assert [(s["name"], names.get(s["parentSpanId"])) for s in spans[-3:]] == [
        ("gpt", "codex"),
        ("subagent", "codex"),
        ("model", "subagent"),
    ]
    seen = [
        json.loads(s["attributes"]["judgment.conversation.observation"])["input"]
        for s in spans[-3::2]
    ]
    assert "secret" not in json.dumps(seen[0])
    assert seen[1] == [
        {
            "type": "message",
            "role": "user",
            "content": [{"type": "text", "text": "look"}],
        }
    ]


def test_a_trial_without_a_trajectory_still_becomes_a_trace(spans_of):
    failure = {"exception_type": "SetupError", "exception_message": "needs python3"}
    crashed = {**RESULT, "exception_info": failure}
    silent = {
        **RESULT,
        "exception_info": {"exception_type": "CancelledError", "exception_message": ""},
    }
    failed_step = {
        **RESULT,
        "step_results": [
            {"step_name": "one", "exception_info": None},
            {"step_name": "two", "exception_info": failure},
        ],
    }
    roots = [
        otlp(span)
        for result in (crashed, failed_step, silent, RESULT)
        for span in spans_of(result, trajectory=None)
    ]
    error = {"code": 2, "message": "needs python3"}
    assert [(r["name"], r.get("status")) for r in roots] == [
        ("codex", error),
        ("codex", error),
        ("codex", {"code": 2, "message": "CancelledError"}),
        ("codex", None),
    ]


def test_steps_without_a_time_stay_within_the_trial(spans_of):
    first_missing, all_missing = copy.deepcopy(TRAJECTORY), copy.deepcopy(TRAJECTORY)
    del first_missing["steps"][0]["timestamp"]
    for step in all_missing["steps"] + all_missing["subagent_trajectories"][0]["steps"]:
        del step["timestamp"]
    starts = [
        spans_of(RESULT, trajectory)[0]["begin"]
        for trajectory in (first_missing, all_missing)
    ]
    assert starts == [
        trials.nanos("2026-12-21T00:00:02Z"),
        trials.nanos("2026-12-21T00:00:00Z"),
    ]


@pytest.mark.parametrize(
    "reasoning",
    [
        pytest.param({"reasoning_output_tokens": 7}, id="codex"),
        pytest.param({"thoughts_tokens": 7}, id="gemini-cli"),
        pytest.param(
            {"completion_tokens_details": {"reasoning_tokens": 7}}, id="mini-swe-agent"
        ),
    ],
)
def test_cache_writes_and_reasoning_are_counted_apart(reasoning):
    extra = {"cache_write_input_tokens": 50, **reasoning}
    metrics = {
        "prompt_tokens": 100,
        "cached_tokens": 20,
        "completion_tokens": 10,
        "extra": extra,
    }
    assert trials.usage(metrics) == {
        "judgment.usage.non_cached_input_tokens": 30,
        "judgment.usage.cache_read_input_tokens": 20,
        "judgment.usage.cache_creation_input_tokens": 50,
        "judgment.usage.output_tokens": 3,
        "judgment.usage.reasoning_tokens": 7,
        "judgment.usage.total_cost_usd": None,
    }


def test_antigravity_token_counts_come_from_its_log_even_when_it_is_cut_off(spans_of):
    def row(index, **usage):
        return json.dumps(
            {
                "event": "step_update",
                "step_update": {"step_index": index, "usage": usage},
            }
        )

    first = {
        "input_tokens": 10,
        "cache_read_tokens": 5,
        "output_tokens": 4,
        "thinking_tokens": 1,
    }
    log = [
        row(1, input_tokens=3, output_tokens=None),
        row(1, **first),
        row(1, input_tokens=0),
        row(3, input_tokens=30, output_tokens=3),
    ]
    trajectory = copy.deepcopy(TRAJECTORY)
    del trajectory["steps"][1]["metrics"]
    spans = spans_of(RESULT, trajectory, "\n".join([*log, '{"event": "step_up']))
    keys = (
        "non_cached_input_tokens",
        "cache_read_input_tokens",
        "output_tokens",
        "reasoning_tokens",
    )
    calls = [
        [s["attributes"].get(f"judgment.usage.{k}") for k in keys]
        for s in spans
        if s["name"] == "gpt"
    ]
    assert calls == [[10, 5, 3, 1], [None] * 4, [30, 0, 3, None]]


def test_a_link_to_another_run_is_not_followed(tmp_path):
    private, trial = tmp_path / "private.json", tmp_path / "trial"
    private.write_text(json.dumps(TRAJECTORY))
    write_trial(trial, trajectory=None)
    (trial / "agent" / "trajectory.json").symlink_to(private)
    [spans] = trials.trial_traces(trial, RUN)
    assert [s["attributes"]["judgment.output"] for s in spans] == [
        "The agent recorded no trajectory."
    ]


def test_a_long_history_is_cut_and_marked(spans_of):
    trajectory = copy.deepcopy(TRAJECTORY)
    trajectory["steps"][0]["message"] = "x" * trials.WINDOW_LIMIT
    last = json.loads(
        spans_of(RESULT, trajectory)[-1]["attributes"][
            "judgment.conversation.observation"
        ]
    )
    assert last["truncated"]
    assert [item["type"] for item in last["input"]] == ["tool_result"]


def test_outputs_logged_without_a_call_id_stay_paired(spans_of):
    trajectory = copy.deepcopy(TRAJECTORY)
    step = trajectory["steps"][1]
    step["tool_calls"] = [
        {"tool_call_id": "", "function_name": "", "arguments": {}} for _ in range(2)
    ]
    step["observation"]["results"] = [{"content": "one"}, {"content": "two"}]
    spans = spans_of(RESULT, trajectory)
    tools = [s for s in spans if s["name"] == "tool"]
    assert [s["attributes"]["judgment.output"] for s in tools] == ["one", "two"]
    assert len({s["spanId"] for s in spans}) == len(spans)
    last = json.loads(
        next(
            s
            for s in reversed(spans)
            if s["name"] == "gpt" and s["parentSpanId"] == spans[0]["spanId"]
        )["attributes"]["judgment.conversation.observation"]
    )
    assert [i.get("call_id") for i in last["input"]] == [
        None,
        "step-2-0",
        "step-2-1",
        "step-2-0",
        "step-2-1",
    ]


def test_a_subagent_that_no_tool_call_names_is_kept(spans_of):
    trajectory = copy.deepcopy(TRAJECTORY)
    del trajectory["steps"][1]["observation"]["results"][0]["subagent_trajectory_ref"]
    spans = spans_of(RESULT, trajectory)
    helpers = [s for s in spans if s["name"] == "helper"]
    assert [s["parentSpanId"] for s in helpers] == [spans[0]["spanId"]]


def test_a_trajectory_with_only_copied_steps_is_still_sent(spans_of):
    trajectory = {
        "agent": {"name": "codex"},
        "steps": [{**TRAJECTORY["steps"][0], "is_copied_context": True}],
    }
    assert [s["name"] for s in spans_of(RESULT, trajectory)] == ["codex"]


def test_a_resumed_run_sends_only_its_new_calls_with_the_earlier_ones_as_input(
    tmp_path,
):
    """Codex logs the whole session again in each step of a multi-step trial."""
    first = copy.deepcopy(TRAJECTORY)
    resumed = copy.deepcopy(TRAJECTORY)
    resumed["steps"] += [
        {
            "step_id": 4,
            "source": "user",
            "message": "Now test it",
            "timestamp": "2026-12-21T00:01:00Z",
        },
        {
            "step_id": 5,
            "source": "agent",
            "message": "Tested",
            "timestamp": "2026-12-21T00:01:05Z",
        },
    ]
    # Named so that they sort in the wrong order. The last one failed before its agent
    # ran, so Harbor saved the log it already had.
    runs = {"c-first": first, "b-second": resumed, "a-failed": resumed}
    result = {**RESULT, "step_results": [{"step_name": name} for name in runs]}
    write_trial(tmp_path, result, trajectory=None)
    for name, trajectory in runs.items():
        write_trial(tmp_path / "steps" / name, trajectory=trajectory)
    first_spans, second_spans, failed_spans = trials.trial_traces(tmp_path, RUN)

    assert len(first_spans) == 6
    assert [s["name"] for s in failed_spans] == ["codex"]
    assert [s["name"] for s in second_spans] == ["codex", "gpt"]
    root, call = second_spans
    assert root["begin"] == trials.nanos("2026-12-21T00:01:00Z")
    assert root["attributes"]["judgment.input"] == "Now test it"
    seen = json.loads(call["attributes"]["judgment.conversation.observation"])["input"]
    assert [item["type"] for item in seen] == [
        "message",
        "tool_call",
        "tool_result",
        "message",
        "message",
    ]


@pytest.mark.parametrize(
    "recorded, system_prompt",
    [([], "Be careful"), ([{"content": "Be quick"}], "Be quick")],
    ids=["vibe records no new context", "the new context is recorded"],
)
def test_calls_after_a_compaction_do_not_show_the_context_it_replaced(
    spans_of, recorded, system_prompt
):
    trajectory = copy.deepcopy(TRAJECTORY)
    trajectory["steps"].insert(
        0, {"step_id": 7, "source": "system", "message": "Be careful"}
    )
    trajectory["steps"][3:3] = [
        {
            "step_id": 8,
            "source": "system",
            "message": "Compacted",
            "extra": {"context_management": {"boundary": "replace"}},
            "observation": {"results": recorded},
        },
        {"step_id": 9, "source": "user", "message": "Summary"},
    ]
    last = spans_of(RESULT, trajectory)[-1]["attributes"]
    system, summary = (
        {"type": "message", "role": role, "content": [{"type": "text", "text": text}]}
        for role, text in (("system", system_prompt), ("user", "Summary"))
    )
    observation = json.loads(last["judgment.conversation.observation"])
    assert observation["input"] == [system, summary]
    assert json.loads(last["judgment.input"]) == ([system] if recorded else []) + [
        summary
    ]
