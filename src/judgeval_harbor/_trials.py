"""Turn a finished Harbor trial into Judgment spans.

Reads the trial's result.json and the trajectory.json Harbor saves for its agent, and makes one trace
per trajectory. Ids are derived from the trial, so sending it again replaces the same spans.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import datetime
from itertools import takewhile
from pathlib import Path
from typing import Any, Iterator, Optional

Json = dict[str, Any]

# Past this size a call carries only what is new since the last one. Resending a long
# run's whole history on every call would grow with the square of its length.
WINDOW_LIMIT = 400_000
SHORTEST_SPAN = 1_000_000
# Judgment refuses a tool call with a blank name, which Codex can log.
UNNAMED_TOOL = "tool"


def digest(size: int, *parts: object) -> str:
    return hashlib.sha256("\0".join(map(str, parts)).encode()).hexdigest()[:size]


def nanos(iso: str) -> int:
    return (
        int(datetime.fromisoformat(iso.replace("Z", "+00:00")).timestamp() * 1e6) * 1000
    )


def parts(content: Any) -> list[Json]:
    if not content:
        return []
    if isinstance(content, str):
        return [{"type": "text", "text": content}]
    return [
        {"type": "text", "text": p["text"]}
        if p["type"] == "text"
        else {"type": "custom", "kind": f"harbor:{p['type']}", "data": p["source"]}
        for p in content
    ]


def plain(content: Any) -> str:
    return "\n".join(p.get("text") or f"[{p['type']}]" for p in parts(content))


def with_named_calls(step: Json) -> Json:
    """Codex can log an output with no call, which Harbor keeps as a call with a blank id and name."""
    logged = step.get("tool_calls") or []
    calls = [
        {
            **call,
            "tool_call_id": call["tool_call_id"] or f"step-{step['step_id']}-{index}",
            "function_name": call["function_name"] or UNNAMED_TOOL,
        }
        for index, call in enumerate(logged)
    ]
    unpaired = iter(
        [
            call["tool_call_id"]
            for call, old in zip(calls, logged)
            if not old["tool_call_id"]
        ]
    )
    results = [
        {
            **result,
            "source_call_id": result.get("source_call_id") or next(unpaired, None),
        }
        for result in (step.get("observation") or {}).get("results") or []
    ]
    return {**step, "tool_calls": calls, "observation": {"results": results}}


def step_items(step: Json) -> tuple[list[Json], list[Json]]:
    """What a step adds to the conversation: what was said, then what its tools returned."""
    said, returned = [], []
    if step.get("reasoning_content"):
        said.append({"type": "reasoning", "text": step["reasoning_content"]})
    if step.get("message"):
        role = "assistant" if step["source"] == "agent" else step["source"]
        said.append(
            {"type": "message", "role": role, "content": parts(step["message"])}
        )
    for call in step["tool_calls"]:
        said.append(
            {
                "type": "tool_call",
                "call_id": call["tool_call_id"],
                "name": call["function_name"],
                "arguments": call["arguments"],
            }
        )
    for result in step["observation"]["results"]:
        if result["source_call_id"]:
            returned.append(
                {
                    "type": "tool_result",
                    "call_id": result["source_call_id"],
                    "output": parts(result.get("content")),
                }
            )
        elif result.get("content"):
            returned.append(
                {"type": "message", "role": "user", "content": parts(result["content"])}
            )
    return said, returned


def reasoning_tokens(extra: Json) -> Optional[int]:
    """The part of a call's completion tokens spent on reasoning.

    Covers only the names used by agents that count it in completion tokens. OpenCode, for one, reports
    a `reasoning_tokens` that is not, so subtracting that would undercount its output.
    """
    details = extra.get("completion_tokens_details") or {}
    return (
        extra.get("reasoning_output_tokens")
        or extra.get("thoughts_tokens")
        or details.get("reasoning_tokens")
    )


def usage(metrics: Optional[Json]) -> Json:
    if not metrics or metrics.get("prompt_tokens") is None:
        return {}
    extra = metrics.get("extra") or {}
    cached = metrics.get("cached_tokens") or 0
    # Claude Code and Codex name this count differently.
    created = (
        extra.get("cache_creation_input_tokens")
        or extra.get("cache_write_input_tokens")
        or 0
    )
    output, reasoning = metrics.get("completion_tokens"), reasoning_tokens(extra)
    return {
        "judgment.usage.non_cached_input_tokens": max(
            metrics["prompt_tokens"] - cached - created, 0
        ),
        "judgment.usage.cache_read_input_tokens": cached,
        "judgment.usage.cache_creation_input_tokens": created,
        "judgment.usage.output_tokens": max(output - reasoning, 0)
        if output and reasoning
        else output,
        "judgment.usage.reasoning_tokens": reasoning,
        "judgment.usage.total_cost_usd": metrics.get("cost_usd"),
    }


@dataclass(frozen=True)
class Trace:
    """What every span of one trace shares."""

    trace_id: str
    session_id: str
    started: int
    labels: Json

    def span(
        self,
        span_id: str,
        parent_id: Optional[str],
        name: str,
        kind: str,
        conversation_id: Optional[str],
        begin: int,
        finish: int,
        attributes: Json,
    ) -> Json:
        return {
            "traceId": self.trace_id,
            "spanId": span_id,
            "parentSpanId": parent_id,
            "name": name,
            "begin": begin,
            "finish": max(finish, begin + SHORTEST_SPAN),
            "attributes": {
                "judgment.span_kind": kind,
                "judgment.session_id": self.session_id,
                "gen_ai.conversation.id": conversation_id,
                **self.labels,
                **attributes,
            },
        }


def split_subagents(trajectory: Json) -> tuple[list[Json], list[Json]]:
    """Separate the main agent's steps from those of the Claude Code subagents Harbor mixes in with them."""
    steps: list[Json] = []
    subagents: dict[str, list[Json]] = {}
    for step in trajectory["steps"]:
        extra = step.get("extra") or {}
        step = with_named_calls(step)
        if extra.get("is_sidechain"):
            subagents.setdefault(extra.get("agent_id") or "subagent", []).append(
                {**step, "extra": None}
            )
        else:
            steps.append(step)
    return steps, [
        {"trajectory_id": agent_id, "agent": {"name": "subagent"}, "steps": own_steps}
        for agent_id, own_steps in subagents.items()
    ]


def is_new(step: Json) -> bool:
    """False for a step from an earlier run, which is only context for this one."""
    return not step.get("is_copied_context")


def every_step(trajectory: Json) -> Iterator[Json]:
    yield from trajectory["steps"]
    for child in trajectory.get("subagent_trajectories") or []:
        yield from every_step(child)


def mark_repeated_steps(trajectories: list[Json]) -> None:
    """Mark the steps that a resumed run logged again, given the trajectories in the order they ran.

    Some agents, such as Pi, mark their own.
    """
    seen: set[tuple[str, str, str]] = set()
    for trajectory in trajectories:
        keys = set()
        for step in every_step(trajectory):
            if not step.get("timestamp"):
                continue
            key = (step["timestamp"], step["source"], json.dumps(step.get("message")))
            if key in seen:
                step["is_copied_context"] = True
            keys.add(key)
        seen |= keys


def step_times(steps: list[Json], fallback: int) -> list[int]:
    """When each step happened. A step without a time takes the one before it, or else the first one known."""
    latest = next(
        (nanos(step["timestamp"]) for step in steps if step.get("timestamp")), fallback
    )
    times = []
    for step in steps:
        latest = nanos(step["timestamp"]) if step.get("timestamp") else latest
        times.append(latest)
    return times


def is_model_call(step: Json) -> bool:
    return step["source"] == "agent" and step.get("llm_call_count") != 0


def replaced_context(step: Json) -> Optional[list[Json]]:
    """What the agent's context became, if this step records that it was compacted."""
    management = (step.get("extra") or {}).get("context_management") or {}
    if management.get("boundary") != "replace":
        return None
    return [
        {"type": "message", "role": "system", "content": parts(result["content"])}
        for result in step["observation"]["results"]
        if result.get("content")
    ]


def conversation_steps(
    steps: list[Json],
) -> Iterator[tuple[Json, list[Json], list[Json], Optional[list[Json]]]]:
    """Each step with what it said, what is new since the last model call, and the history before it.

    The history is None once it is too long to resend.
    """
    history: list[Json] = []
    fresh: list[Json] = []
    size = 0
    # Vibe logs its system prompt once and still sends it after a compaction, whose record is empty.
    system_prompt = [
        item
        for step in takewhile(
            lambda s: s["source"] == "system" and replaced_context(s) is None, steps
        )
        for item in step_items(step)[0]
    ]
    for step in steps:
        said, returned = step_items(step)
        yield step, said, fresh, history if size <= WINDOW_LIMIT else None
        replacement = replaced_context(step)
        if replacement is not None:
            history, fresh = replacement or system_prompt, replacement
            size = len(json.dumps(history))
            continue
        history = history + said + returned
        fresh = returned if is_model_call(step) else fresh + said + returned
        size += len(json.dumps(said + returned))


def model_attributes(
    step: Json,
    model: Optional[str],
    conversation_id: str,
    said: list[Json],
    fresh: list[Json],
    history: Optional[list[Json]],
) -> Json:
    observation: Json = {
        "conversation_id": conversation_id,
        "input": fresh if history is None else history,
        "output": said,
    }
    if model:
        observation["model"] = model
    if history is None:
        observation["truncated"] = True
    return {
        "judgment.conversation.observation": json.dumps(observation),
        "judgment.llm.model": model,
        "judgment.input": json.dumps(fresh),
        "judgment.output": json.dumps(said),
        **usage(step.get("metrics")),
    }


def tool_spans(
    trace: Trace,
    step: Json,
    children: dict[str, Json],
    conversation_id: str,
    root_id: str,
    begin: int,
    finish: int,
) -> list[Json]:
    spans: list[Json] = []
    results = {r["source_call_id"]: r for r in step["observation"]["results"]}
    for call in step["tool_calls"]:
        result = results.get(call["tool_call_id"]) or {}
        tool_id = digest(16, root_id, step["step_id"], call["tool_call_id"])
        attributes = {
            "judgment.input": json.dumps(call["arguments"]),
            "judgment.output": plain(result.get("content")),
        }
        spans.append(
            trace.span(
                tool_id,
                root_id,
                call["function_name"],
                "tool",
                conversation_id,
                begin,
                finish,
                attributes,
            )
        )
        for ref in result.get("subagent_trajectory_ref") or []:
            child = children.pop(ref.get("trajectory_id"), None)
            if child:
                child_id = f"{conversation_id}/{child['trajectory_id']}"
                spans += trajectory_spans(
                    trace, child, child_id, tool_id, (begin, finish)
                )
    return spans


def trajectory_spans(
    trace: Trace,
    trajectory: Json,
    conversation_id: str,
    parent_id: Optional[str] = None,
    bounds: tuple[int, ...] = (),
) -> list[Json]:
    """The agent's span, then its model calls, tools and subagents."""
    steps, subagents = split_subagents(trajectory)
    agent = trajectory["agent"]
    children = {
        t["trajectory_id"]: t for t in trajectory.get("subagent_trajectories") or []
    }
    times = step_times(steps, bounds[0] if bounds else trace.started)
    own = [(step, time) for step, time in zip(steps, times) if is_new(step)]
    known = [*(time for _, time in own), *bounds] or [trace.started]
    start, end = min(known), max(known)
    end = max(end, start + SHORTEST_SPAN)
    root_id = digest(16, trace.trace_id, conversation_id, "root")
    prompts, answers = (
        [s for s, _ in own if s["source"] == source and s.get("message")]
        for source in ("user", "agent")
    )
    attributes = {
        "judgment.is_agent_entry_point": parent_id is None,
        "judgment.agent_id": conversation_id,
        "judgment.input": plain(prompts[0]["message"]) if prompts else None,
        "judgment.output": plain(answers[-1]["message"]) if answers else None,
    }
    spans = [
        trace.span(
            root_id,
            parent_id,
            agent["name"],
            "agent",
            conversation_id,
            start,
            end,
            attributes,
        )
    ]

    for index, (step, said, fresh, history) in enumerate(conversation_steps(steps)):
        if not is_new(step):
            continue
        # Harbor records one time per step, so durations are the gaps between steps.
        at, after = times[index], [*times, end][index + 1]
        before = times[index - 1] if index and is_new(steps[index - 1]) else at
        if is_model_call(step):
            model = step.get("model_name") or agent.get("model_name")
            attributes = model_attributes(
                step, model, conversation_id, said, fresh, history
            )
            span_id = digest(16, root_id, step["step_id"])
            spans.append(
                trace.span(
                    span_id,
                    root_id,
                    model or "model",
                    "llm",
                    conversation_id,
                    before,
                    at,
                    attributes,
                )
            )
        spans += tool_spans(trace, step, children, conversation_id, root_id, at, after)
    # Harbor never says which tool call started a Claude Code subagent, and cannot always tell for Codex.
    for subagent in [*subagents, *children.values()]:
        if any(map(is_new, subagent["steps"])):
            subagent_id = f"{conversation_id}/{subagent['trajectory_id']}"
            spans += trajectory_spans(trace, subagent, subagent_id, root_id)
    return spans


def add_antigravity_usage(trajectory: Json, log: Path) -> None:
    """Harbor keeps only the total of the tokens that Antigravity logs per call, so read them back."""
    calls: dict[int, Json] = {}
    for line in log.read_text(errors="replace").splitlines():
        try:
            update = json.loads(line)["step_update"]
            index, counts = update["step_index"], update["usage"].items()
        except (ValueError, KeyError, TypeError, AttributeError):
            continue  # Not a finished call, or cut off when the run was stopped.
        used = calls.setdefault(index, {})
        # A call can be logged again, with more tokens or with zeros, so the largest count is the real one.
        used.update(
            {
                name: max(used.get(name, 0), count)
                for name, count in counts
                if count is not None
            }
        )
    steps = [step for step in trajectory["steps"] if step["source"] == "agent"]
    if len(calls) != len(steps):
        return
    for step, (_, used) in zip(steps, sorted(calls.items())):
        if not step.get("metrics"):
            cached = used.get("cache_read_tokens", 0)
            step["metrics"] = {
                "prompt_tokens": used.get("input_tokens", 0) + cached,
                "cached_tokens": cached,
                "completion_tokens": used.get("output_tokens"),
                "extra": {"thoughts_tokens": used.get("thinking_tokens")},
            }


def run_labels(
    benchmark: Optional[str],
    experiment: Optional[str],
    customer: Optional[str],
    user: Optional[str],
) -> Json:
    """The labels every trial of a run shares."""
    labels = {
        "harbor.benchmark": benchmark,
        "harbor.experiment": experiment,
        "judgment.customer_id": customer,
        "judgment.customer_user_id": user,
    }
    # Judgment refuses a blank customer or user.
    return {
        name: str(value) for name, value in labels.items() if value not in (None, "")
    }


def trial_labels(result: Json, run: Json) -> Json:
    """What traces are grouped by."""
    info = result.get("agent_info") or {}
    return {
        "harbor.benchmark": result.get("source"),
        **run,
        # Judgment breaks usage down by this field, so it names the agent as well as its version.
        "judgment.agent_version": " ".join(
            filter(None, (info.get("name"), info.get("version")))
        )
        or None,
        "harbor.task": result["task_name"],
        "harbor.trial": result["trial_name"],
        "harbor.agent": info.get("name"),
        "harbor.agent_version": info.get("version"),
        # Oddish adds a provider prefix on some routes, which would split one model into two groups.
        "harbor.model": ((info.get("model_info") or {}).get("name") or "").rsplit(
            "/", 1
        )[-1]
        or None,
        # Antigravity reports only a total, so per-call usage cannot give its cost.
        "harbor.cost_usd": (result.get("agent_result") or {}).get("cost_usd"),
        "harbor.exception": (first_failure(result) or {}).get("exception_type"),
        **{
            f"harbor.reward.{name}": value
            for name, value in (
                (result.get("verifier_result") or {}).get("rewards") or {}
            ).items()
        },
    }


def first_failure(result: Json) -> Optional[Json]:
    """A multi-step trial records a failure on the step it happened in."""
    found = [
        result.get("exception_info"),
        *(s.get("exception_info") for s in result.get("step_results") or []),
    ]
    failure = next(filter(None, found), None)
    # Some errors, such as a cancelled run, have no message.
    return failure and {
        **failure,
        "exception_message": failure["exception_message"] or failure["exception_type"],
    }


def unrecorded_trial_span(result: Json, labels: Json, failure: Optional[Json]) -> Json:
    """Stands in for a trial that left no trajectory, so that it is not missing without a word."""
    trace_id = digest(32, result["id"], "failed")
    output = "The agent recorded no trajectory."
    if failure:
        output = (
            "The trial failed before the agent recorded anything.\n\n"
            + failure["exception_message"]
        )
    attributes = {
        "judgment.is_agent_entry_point": True,
        "judgment.input": f"Run task {result['task_name']}",
        "judgment.output": output,
    }
    started = nanos(result["started_at"])
    return Trace(trace_id, result["id"], started, labels).span(
        digest(16, trace_id, "root"),
        None,
        labels["harbor.agent"] or "agent",
        "agent",
        None,
        started,
        nanos(result["finished_at"]),
        attributes,
    )


def readable(path: Path, folder: Path) -> bool:
    """The agent can write to its log folder, so a link there could point at another run's files."""
    return path.is_file() and path.resolve().is_relative_to(folder.resolve())


def trial_traces(folder: Path, run: Json) -> list[list[Json]]:
    """One list of spans, root first, per trajectory in a finished trial."""
    result = json.loads((folder / "result.json").read_text())
    labels, failure = trial_labels(result, run), first_failure(result)
    traces: list[list[Json]] = []
    trajectories: dict[str, Json] = {}
    run_order = [step["step_name"] for step in result.get("step_results") or []]

    def position(path: Path) -> tuple[int, Path]:
        step_name = path.parent.parent.name
        known = step_name in run_order
        return run_order.index(step_name) if known else len(run_order), path

    # Oddish's pull also puts a copy at the top of each trial, and a judge can leave one in verifier/.
    for path in sorted(folder.rglob("agent/trajectory.json"), key=position):
        if not readable(path, folder):
            continue
        trajectory = json.loads(path.read_text())
        antigravity_log = path.with_name("antigravity-stream.jsonl")
        if readable(antigravity_log, folder):
            add_antigravity_usage(trajectory, antigravity_log)
        trajectories[path.relative_to(folder).as_posix()] = trajectory
    mark_repeated_steps(list(trajectories.values()))
    for path_in_trial, trajectory in trajectories.items():
        # A multi-step trial saves one trajectory per step, so the path is part of the identity.
        identity = (result["id"], path_in_trial)
        trace = Trace(
            digest(32, *identity), result["id"], nanos(result["started_at"]), labels
        )
        traces.append(
            trajectory_spans(trace, trajectory, digest(32, "conversation", *identity))
        )
    if not traces:
        traces.append([unrecorded_trial_span(result, labels, failure)])
    if failure:
        for spans in traces:
            spans[0]["error"] = failure["exception_message"]
    return traces
