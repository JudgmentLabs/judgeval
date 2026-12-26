"""Turn an ATIF agent trajectory into a conversation snapshot.

An ATIF trajectory lists the agent's steps; each agent step is one model
call. Judgment shows a conversation as its model calls, each with exactly
the items the model was given and what it produced. ATIF does not record
what each call was given, so a call's input is rebuilt as every earlier
step's message, reasoning, tool calls and tool results, in order, honoring
the context-management boundaries a system step may record.

The snapshot is what `POST /v1/projects/{id}/conversation-snapshots` takes:
each distinct item once, and each call as the positions of its input and
output items in that list.
"""

from __future__ import annotations

import datetime
import hashlib
import json
import math
from typing import Any, Dict, List, Optional


def is_atif(value: Any) -> bool:
    """Whether a decoded cell is an ATIF trajectory."""
    return isinstance(value, dict) and str(value.get("schema_version", "")).startswith(
        "ATIF"
    )


def _parts(value: Any) -> List[Dict[str, Any]]:
    """ATIF content (a string or a list of parts) as conversation parts.

    An image with a web URL stays an image; any other part is kept as a
    custom part, so nothing is dropped and nothing is fetched.
    """
    if isinstance(value, str):
        return [{"type": "text", "text": value}]
    if not isinstance(value, list):
        raise ValueError("Step content must be a string or a list of parts")
    result: List[Dict[str, Any]] = []
    for part in value:
        if not isinstance(part, dict):
            raise ValueError("Step content parts must be objects")
        if part.get("type") == "text" and isinstance(part.get("text"), str):
            result.append({"type": "text", "text": part["text"]})
            continue
        source = part.get("source") if part.get("type") == "image" else None
        url = source.get("path") if isinstance(source, dict) else None
        if isinstance(url, str) and url.startswith(("https://", "http://")):
            image: Dict[str, Any] = {
                "type": "image",
                "source": {"type": "url", "url": url},
            }
            if isinstance(source, dict) and source.get("media_type"):
                image["media_type"] = source["media_type"]
            result.append(image)
        else:
            result.append({"type": "custom", "kind": "atif:content", "data": part})
    return result


def _message(role: str, content: Any) -> Dict[str, Any]:
    if role not in ("system", "user", "assistant"):
        raise ValueError(f"Unknown step source '{role}'")
    return {"type": "message", "role": role, "content": _parts(content)}


def _step_output(step: Dict[str, Any]) -> List[Dict[str, Any]]:
    """What a step produced: its reasoning, its message and its tool calls."""
    output: List[Dict[str, Any]] = []
    if step.get("reasoning_content") is not None:
        output.append({"type": "reasoning", "text": step["reasoning_content"]})
    role = "assistant" if step["source"] == "agent" else step["source"]
    output.append(_message(role, step["message"]))
    for call in step.get("tool_calls") or []:
        item: Dict[str, Any] = {
            "type": "tool_call",
            "name": call["function_name"],
            "arguments": call["arguments"],
        }
        if call.get("tool_call_id"):
            item["call_id"] = call["tool_call_id"]
        output.append(item)
    return output


def _step_results(step: Dict[str, Any]) -> List[Dict[str, Any]]:
    """The tool results a step's observation recorded."""
    results: List[Dict[str, Any]] = []
    for source in (step.get("observation") or {}).get("results", []):
        is_error = (source.get("extra") or {}).get("is_error") is True
        if source.get("content") is None and not is_error:
            continue
        item: Dict[str, Any] = {
            "type": "tool_result",
            "output": _parts(source["content"])
            if source.get("content") is not None
            else [],
        }
        if is_error:
            item["error"] = {}
        if source.get("source_call_id"):
            item["call_id"] = source["source_call_id"]
        results.append(item)
    return results


def _advance(
    history: List[Dict[str, Any]],
    step: Dict[str, Any],
    output: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """The context after a step: its output and results appended, or, at a
    recorded context-management boundary, the context it replaced it with."""
    management = (step.get("extra") or {}).get("context_management")
    if management is None:
        return [*history, *output, *_step_results(step)]
    boundary = management.get("boundary") if isinstance(management, dict) else None
    if boundary not in ("replace", "append") or step["source"] != "system":
        raise ValueError("Unsupported context_management boundary")
    replacement = [
        _message("system", result["content"])
        for result in (step.get("observation") or {}).get("results", [])
        if result.get("content") is not None
    ]
    return replacement if boundary == "replace" else [*history, *replacement]


def _usage(metrics: Dict[str, Any]) -> Dict[str, Any]:
    """The usage fields whose ATIF meaning is unambiguous. ATIF's completion
    tokens include reasoning without a split, so they are left out."""
    usage: Dict[str, Any] = {}
    cost = metrics.get("cost_usd")
    if (
        isinstance(cost, (int, float))
        and not isinstance(cost, bool)
        and math.isfinite(cost)
        and cost >= 0
    ):
        usage["total_cost_usd"] = cost
    prompt, cached = metrics.get("prompt_tokens"), metrics.get("cached_tokens")
    if type(cached) is int and cached >= 0:
        usage["cache_read_input_tokens"] = cached
        if type(prompt) is int and prompt >= cached:
            usage["non_cached_input_tokens"] = prompt - cached
    return usage


def _times(steps: List[Dict[str, Any]], start: str) -> List[str]:
    """Each step's time, strictly increasing.

    Calls are ordered by time, so a step with no timestamp, or one no later
    than the step before, is placed one millisecond after that step. Steps
    before the first timestamp are placed just before it.
    """
    previous = _parse_time(start)
    if previous is None:
        index, first = next(
            (
                (index, time)
                for index, step in enumerate(steps)
                if (time := _parse_time(step.get("timestamp"))) is not None
            ),
            (0, None),
        )
        if first is not None:
            previous = first - datetime.timedelta(milliseconds=index + 1)
    times: List[str] = []
    for step in steps:
        current = _parse_time(step.get("timestamp"))
        if previous is not None and (current is None or current <= previous):
            current = previous + datetime.timedelta(milliseconds=1)
        if current is None:
            current = datetime.datetime(2000, 1, 1, tzinfo=datetime.timezone.utc)
        times.append(current.isoformat(timespec="milliseconds").replace("+00:00", "Z"))
        previous = current
    return times


def _parse_time(value: Any) -> Optional[datetime.datetime]:
    if not isinstance(value, str) or not value:
        return None
    try:
        parsed = datetime.datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=datetime.timezone.utc)
    # Times are sent in milliseconds, so they are compared in milliseconds.
    parsed = parsed.astimezone(datetime.timezone.utc)
    return parsed.replace(microsecond=parsed.microsecond // 1000 * 1000)


def _is_call(step: Dict[str, Any]) -> bool:
    """Whether a step is one model call."""
    if (
        step["source"] != "agent"
        or step.get("is_copied_context") is True
        or step.get("llm_call_count") == 0
    ):
        return False
    if step.get("llm_call_count") not in (None, 1):
        raise ValueError(
            f"Step {step.get('step_id')} records {step['llm_call_count']} model "
            "calls in one step, which cannot be split"
        )
    return True


def atif_snapshot(trajectory: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """The conversation snapshot of an ATIF trajectory.

    Its `conversation_id` is derived from the trajectory's content, so the
    same trajectory always becomes the same conversation. Returns None for
    a trajectory with no steps, such as a placeholder for a missing one.

    Raises:
        ValueError: If the trajectory uses what this conversion does not
            support yet (recorded provider requests, subagent trajectories,
            several model calls in one step), or has steps but no model call.
    """
    steps = trajectory.get("steps")
    if not isinstance(steps, list):
        raise ValueError("An ATIF trajectory must have a list of steps")
    if not steps:
        return None
    # File references need no embedded trajectory and may be the entire result.
    if trajectory.get("subagent_trajectories") or any(
        result.get("subagent_trajectory_ref")
        for step in steps
        for result in (step.get("observation") or {}).get("results", [])
    ):
        raise ValueError("Subagent trajectories are not supported yet")

    agent = trajectory.get("agent") or {}
    tools = [
        {
            key: value
            for key, value in (entry.get("function") or entry).items()
            if key in ("name", "description", "parameters") and value is not None
        }
        for entry in agent.get("tool_definitions") or []
    ]
    times = _times(steps, (trajectory.get("extra") or {}).get("session_timestamp", ""))

    items: List[Dict[str, Any]] = []
    positions: Dict[str, int] = {}

    def position(item: Dict[str, Any]) -> int:
        key = json.dumps(item, sort_keys=True, ensure_ascii=False)
        if key not in positions:
            positions[key] = len(items)
            items.append(item)
        return positions[key]

    calls: List[Dict[str, Any]] = []
    history: List[Dict[str, Any]] = []
    for index, step in enumerate(steps):
        if "llm_request" in (step.get("extra") or {}):
            raise ValueError("Recorded provider requests are not supported yet")
        output = _step_output(step)
        if _is_call(step):
            call: Dict[str, Any] = {"metadata": {"atif_step_id": step.get("step_id")}}
            model = step.get("model_name") or agent.get("model_name")
            if model:
                call["model"] = model
            if tools:
                call["tools"] = tools
            usage = _usage(step.get("metrics") or {})
            if usage:
                call["usage"] = usage
            calls.append(
                {
                    "call": call,
                    "input": [position(item) for item in history],
                    "output": [position(item) for item in output],
                    "started_at": times[index - 1] if index else times[index],
                    "observed_at": times[index],
                }
            )
        history = _advance(history, step, output)
    if not calls:
        raise ValueError("The trajectory has no model calls")

    digest = hashlib.sha256(
        json.dumps(trajectory, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()
    return {"conversation_id": f"atif-{digest[:32]}", "items": items, "calls": calls}
