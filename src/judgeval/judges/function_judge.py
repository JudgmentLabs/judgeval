"""Function judges: one Python file defining `judge(example)`, run in Monty.

The local test runs a judge the way Judgment's code-judge runner does, with the same
Monty limits, upload check and result check, so a judge that passes here
behaves the same once uploaded.
"""

from __future__ import annotations

import ast
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

from judgeval.api import JudgmentApiClient
from judgeval.internal.api.models import CreateJudgeRequestJudge1, UpdateJudgeRequest

OutputType = Literal["binary", "numeric", "categorical"]

# Keep in step with judgment-mono services/code-judge-runner/src/sandbox.ts:
# the limits, type-check stubs, judge-call check and result rules must match.
_LIMITS = {
    "max_memory": 256 * 1024 * 1024,
    "max_feed_duration_secs": 10,
    "max_total_sleep_secs": 0,
}
_REQUEST_TIMEOUT_SECONDS = 30
# The upload check: type-check against the globals a judge gets, and fail if
# `judge(example)` is missing or has the wrong shape. `criteria` is a Mapping:
# dict types are invariant, so a dict[str, str] constant would not pass as
# dict[Any, str | None]. A stub is left out when the judge binds that name
# itself, since `decision`, `llm` and `llm_many` are ordinary words a
# judge may use for its own helper.
_BUILTIN_STUBS = {
    "decision": "def decision(state: dict[str, Any], instructions: str, criteria: Mapping[Any, str | None] | None = None) -> Any: ...",
    "llm": 'def llm(prompt: str, model: str, effort: Literal["low", "medium", "high"] = "medium", schema: Mapping[str, Any] | None = None) -> Any: ...',
    "llm_many": "def llm_many(calls: Sequence[Mapping[str, Any]]) -> list[Any]: ...",
}


def _top_level_names(source: str) -> set:
    """Names the judge binds at the top level: a def, class or assignment."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return set()
    names: set = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.Assign):
            names.update(
                child.id
                for target in node.targets
                for child in ast.walk(target)
                if isinstance(child, ast.Name)
            )
        elif isinstance(node, (ast.AnnAssign, ast.AugAssign)):
            if isinstance(node.target, ast.Name):
                names.add(node.target.id)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            names.update(
                alias.asname or alias.name.split(".")[0] for alias in node.names
            )
    return names


def _type_check_stubs(source: str) -> str:
    """The upload-check stubs, less any builtin name the judge defines itself."""
    defined = _top_level_names(source)
    stubs = [stub for name, stub in _BUILTIN_STUBS.items() if name not in defined]
    imports = ["Any"]  # `example` always needs it
    if stubs:
        imports.append("Mapping")
    if "llm" not in defined:
        imports.append("Literal")
    if "llm_many" not in defined:
        imports.append("Sequence")
    header = f"from typing import {', '.join(sorted(imports))}\nexample: dict[str, Any]"
    return "\n".join([header, *stubs]) + "\n"


# `decision()` records each call and returns its arguments wrapped in this key;
# Judgment's eval worker sends them to the decision model. `llm()` and
# `llm_many()` are answered by Judgment too, so `judgeval scorer test` can't run
# them locally and raises a clear message.
_DECISION_MARKER = "__judgment_decision__"
_RUNS_ON_JUDGMENT = (
    "{name}() is answered by Judgment; `judgeval scorer test` can't run it. "
    "Run this judge on a saved trace in the Judgment app."
)
_DECISION_USED_INLINE = (
    "This judge uses a decision() result in its own logic, so `judgeval scorer "
    "test` can't produce a verdict for it. Run the judge on a saved trace in "
    "the Judgment app."
)
_BUILTIN_DEFINITIONS = {
    "decision": (
        "def decision(state, instructions, criteria=None):\n"
        '    _request = {"state": state, "instructions": instructions, "criteria": criteria}\n'
        "    _DECISIONS.append(_request)\n"
        f'    return {{"{_DECISION_MARKER}": _request}}\n'
    ),
    "llm": (
        'def llm(prompt, model, effort="medium", schema=None):\n'
        f'    raise RuntimeError("{_RUNS_ON_JUDGMENT.format(name="llm")}")\n'
    ),
    "llm_many": (
        "def llm_many(calls):\n"
        f'    raise RuntimeError("{_RUNS_ON_JUDGMENT.format(name="llm_many")}")\n'
    ),
}


def _builtin_definitions(source: str) -> str:
    """The builtins to inject, less any the judge binds itself.

    These run after the judge's source, so its line numbers are unchanged. A
    judge that defines `decision`, `llm` or `llm_many` keeps its own: the
    builtin is left out, as the upload-check stub is.
    """
    defined = _top_level_names(source)
    bodies = [
        body for name, body in _BUILTIN_DEFINITIONS.items() if name not in defined
    ]
    return "_DECISIONS = []\n" + "".join(bodies)


_JEV_MAX_STATE_BYTES = 100 * 1024
_JUDGE_CALL_CHECK = "\ndef _check_judge_call():\n    judge(example)\n"
_RESULT_KEYS = {"value", "reason", "citations", "metrics"}
_MAX_METRICS = 50
_MAX_RESULT_BYTES = 256 * 1024


class JudgeFailed(Exception):
    """The judge itself failed: it raised, hit a limit or returned a bad result."""


def is_function_judge(source: str) -> bool:
    """Whether the file defines a top-level `judge` function."""
    tree = ast.parse(source)
    return any(
        isinstance(node, ast.FunctionDef) and node.name == "judge" for node in tree.body
    )


def _monty() -> Any:
    try:
        import pydantic_monty
    except ImportError as error:
        raise RuntimeError(
            "Running a function judge needs Monty: pip install 'judgeval[monty]'"
        ) from error
    return pydantic_monty


def _print_to_stderr(_stream: str, text: str) -> None:
    sys.stderr.write(text)


def source_problems(source: str) -> Optional[str]:
    """The upload check: each problem with its line, or None when Monty can run it."""
    monty = _monty()
    with monty.Monty(max_processes=1, request_timeout=_REQUEST_TIMEOUT_SECONDS) as pool:
        with pool.checkout(
            script_name="judge.py",
            limits=_LIMITS,
            type_check=True,
            type_check_stubs=_type_check_stubs(source),
            type_check_format="concise",
        ) as session:
            try:
                session.feed_run(
                    source + _JUDGE_CALL_CHECK,
                    inputs={"example": {}},
                    print_callback=lambda *_: None,
                )
            except monty.MontyTypingError as error:
                return str(error.display()).strip()
            except monty.MontyRuntimeError as error:
                frames = error.traceback()
                where = f"judge.py:{frames[-1].line}" if frames else "judge.py"
                return f"{where}: {error.display('type-msg')}"
            except monty.MontySyntaxError as error:
                return str(error.display("traceback"))
            except monty.MontyCrashedError as error:
                # The same answer the hosted check gives; any other crash is ours.
                if error.timed_out:
                    return "Module-level code exceeded its time limit"
                raise
    return None


def run_judge(source: str, example: Dict[str, Any]) -> Any:
    """Runs `judge(example)` in Monty and returns what it returned.

    `decision()` records each call. A judge whose whole body is a single
    `return decision(...)` returns that marker, so `check_result` can show what
    Judgment would ask. A judge that uses a decision result in its own logic
    cannot be graded locally (the result comes from Judgment), so this raises
    rather than return a verdict the decision never informed.
    """
    monty = _monty()
    definitions = _builtin_definitions(source)
    with monty.Monty(max_processes=1, request_timeout=_REQUEST_TIMEOUT_SECONDS) as pool:
        try:
            with pool.checkout(script_name="judge.py", limits=_LIMITS) as session:
                returned, decisions = session.feed_run(
                    f"{source}\n{definitions}\n[judge(example), _DECISIONS]",
                    inputs={"example": example},
                    print_callback=_print_to_stderr,
                )
        except (
            monty.MontyRuntimeError,
            monty.MontySyntaxError,
            monty.MontyTypingError,
        ) as error:
            raise JudgeFailed(error.display("traceback")) from error
        except monty.MontyCrashedError as error:
            if error.timed_out:
                raise JudgeFailed("Judge exceeded its time limit") from error
            raise
    returns_decision = (
        len(decisions) == 1
        and isinstance(returned, dict)
        and _DECISION_MARKER in returned
    )
    if decisions and not returns_decision:
        raise JudgeFailed(_DECISION_USED_INLINE)
    return returned


def _output_value_problem(
    value: Any, output: OutputType, labels: List[str]
) -> Optional[str]:
    is_number = (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )
    if output == "binary" and not isinstance(value, bool):
        return "value must be True or False"
    if output == "numeric" and not is_number:
        return "value must be a finite number"
    if output == "categorical" and value not in labels:
        return f"value must be one of {labels}"
    return None


def _output_fields_problem(fields: Dict[str, Any]) -> Optional[str]:
    unknown = sorted(set(fields) - _RESULT_KEYS)
    if unknown:
        return f"unknown keys {unknown}; allowed: value, reason, citations, metrics"
    if "reason" in fields and not isinstance(fields["reason"], str):
        return "reason must be a string"
    citations = fields.get("citations", [])
    if not isinstance(citations, list) or not all(
        isinstance(c, dict)
        and isinstance(c.get("span_id"), str)
        and isinstance(c.get("span_attribute"), str)
        for c in citations
    ):
        return "citations must be a list of {'span_id': str, 'span_attribute': str}"
    metrics = fields.get("metrics", {})
    if not isinstance(metrics, dict) or len(metrics) > _MAX_METRICS:
        return f"metrics must be a dict of at most {_MAX_METRICS} numbers"
    for key, number in metrics.items():
        if isinstance(number, bool) or not isinstance(number, (int, float)):
            return f"metrics[{key!r}] must be a number"
        if not abs(number) <= 1e100:
            return f"metrics[{key!r}] must be within ±1e100"
    return None


def _json_size(value: Any) -> int:
    # Measured as compact UTF-8 JSON, as the runner's JSON.stringify does.
    return len(json.dumps(value, separators=(",", ":"), ensure_ascii=False).encode())


_JEV_STATE_TYPES = (
    "dicts, lists, strings, bools, None, finite floats and ints up to 2**53"
)


def _is_json(value: Any) -> bool:
    """Whether the runner can send `value` to JEV unchanged, as plain JSON."""
    if isinstance(value, dict):
        return all(_is_json(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return all(_is_json(item) for item in value)
    if value is None or isinstance(value, (str, bool)):
        return True
    # Monty hands the runner ints past 2**53 as values JSON can't hold.
    if isinstance(value, int):
        return abs(value) <= 2**53
    return isinstance(value, float) and math.isfinite(value)


def _check_jev_request(
    args: Dict[str, Any], output: OutputType, labels: List[str]
) -> Dict[str, Any]:
    """Checks what a judge passed `decision()`, as the code-judge runner does.

    JEV may always choose any of the judge's outputs: given criteria only
    describe some of them.
    """
    if output == "numeric":
        raise JudgeFailed("decision() needs a binary or categorical judge")
    choices = ["true", "false"] if output == "binary" else labels
    criteria = args["criteria"] or {}
    if not isinstance(args["state"], dict):
        raise JudgeFailed(
            "Judge called decision() with invalid arguments: state must be a dict"
        )
    if not isinstance(args["instructions"], str) or not args["instructions"]:
        raise JudgeFailed(
            "Judge called decision() with invalid arguments: instructions must be a non-empty string"
        )
    if not isinstance(criteria, dict):
        raise JudgeFailed(
            "Judge called decision() with invalid arguments: criteria must be a dict"
        )
    # Python's True and False reach the runner as "true" and "false".
    criteria = {
        **{choice: None for choice in choices},
        **{
            (str(key).lower() if isinstance(key, bool) else key): description
            for key, description in criteria.items()
        },
    }
    unknown = next((key for key in criteria if key not in choices), None)
    if unknown is not None:
        raise JudgeFailed(
            f'decision() criteria name "{unknown}", which is not one of the judge\'s outputs'
        )
    if not _is_json(args["state"]):
        raise JudgeFailed(f"decision() state may hold only {_JEV_STATE_TYPES}")
    if _json_size(args["state"]) > _JEV_MAX_STATE_BYTES:
        raise JudgeFailed(
            f"decision() state is over {_JEV_MAX_STATE_BYTES // 1024} KiB"
        )
    return {
        "state": args["state"],
        "instructions": args["instructions"],
        "criteria": criteria,
    }


def check_result(
    returned: Any, output: OutputType, labels: List[str]
) -> Dict[str, Any]:
    """Checks a judge's return value as the code-judge runner does.

    A judge returns its value, or a dict with `value` and optional `reason`,
    `citations` and `metrics`. A judge that returns `decision(...)` gets back
    `{"decision_request": ...}`: what Judgment would ask the decision model,
    which runs only there.
    """
    if isinstance(returned, dict) and _DECISION_MARKER in returned:
        return {
            "decision_request": _check_jev_request(
                returned[_DECISION_MARKER], output, labels
            )
        }
    fields = returned if isinstance(returned, dict) else {"value": returned}
    if "value" not in fields:
        raise JudgeFailed("Judge returned an invalid result: missing value")
    problem = _output_value_problem(
        fields["value"], output, labels
    ) or _output_fields_problem(fields)
    if problem:
        raise JudgeFailed(f"Judge returned an invalid result: {problem}")
    if _json_size(fields) > _MAX_RESULT_BYTES:
        raise JudgeFailed(f"Judge returned more than {_MAX_RESULT_BYTES // 1024} KiB")
    return fields


def load_rows(path: Path, key: str) -> List[Dict[str, Any]]:
    """Reads saved records: a JSON list, {key: [...]}, or NDJSON.

    Spans for a trace (key "spans"), or a conversation's log (key
    "conversation"): each model call and item, item content as objects.
    """
    text = path.read_text()
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    if (
        isinstance(data, dict)
        and key not in data
        and len(text.strip().splitlines()) == 1
    ):
        return [data]  # NDJSON with a single record
    rows = data.get(key) if isinstance(data, dict) else data
    if not isinstance(rows, list):
        raise ValueError(f"{path} must hold a list or {{'{key}': [...]}}")
    return rows


def upload_function_judge(
    client: JudgmentApiClient,
    project_id: str,
    name: str,
    source: str,
    categories: List[str],
    bump_major: bool,
    conversation: bool = False,
) -> str:
    """Creates the judge, or a new production version of an existing one.

    A new judge is categorical and needs at least two categories, and grades
    whole conversations when `conversation` is set. A new version keeps the
    judge's score type, outputs and what it grades; `categories` are ignored,
    and `conversation` is refused because what a judge grades can't change.
    """
    listed = client.list_judges(project_id)["judges"]
    existing = next((judge for judge in listed if judge["name"] == name), None)

    if existing is None:
        if len(categories) < 2:
            raise ValueError(
                "A new function judge needs at least two categories, e.g. "
                "--category Pass --category Fail"
            )
        judge: CreateJudgeRequestJudge1 = {
            "name": name,
            "judgeType": "custom",
            "initialVersion": {
                "scoreType": "categorical",
                "outputs": [{"name": c, "description": ""} for c in categories],
            },
            "config": {"functionSource": source},
        }
        if conversation:
            judge["conversation"] = True
        client.create_judge(project_id, {"judge": judge})
        return f"Created function judge '{name}'"

    if existing["judge_type"] != "custom":
        raise ValueError(f"Judge '{name}' exists and is not a Code judge")
    if conversation:
        raise ValueError(
            f"Judge '{name}' exists; --conversation only applies when creating "
            "a judge, and what a judge grades can't change"
        )
    # The list endpoint types versions as numbers; the update needs integers.
    major = int(existing["judge_major_version"])
    minor = int(existing["judge_minor_version"])
    target_major, target_minor = (major + 1, 0) if bump_major else (major, minor + 1)
    update: UpdateJudgeRequest = {
        "update": {
            "newVersionFromSource": {
                "sourceVersion": {"major": major, "minor": minor},
                "targetVersion": {"major": target_major, "minor": target_minor},
                "promoteToProduction": True,
                "config": {"functionSource": source},
            }
        }
    }
    client.update_judge(project_id, existing["id"], update)
    return f"Uploaded '{name}' as version {target_major}.{target_minor}"
