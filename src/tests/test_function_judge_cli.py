from __future__ import annotations

import json
import logging
from pathlib import Path

import pytest
from typer.testing import CliRunner

from judgeval.cli import app
from judgeval.api import JudgmentApiClient
from judgeval.judges.function_judge import load_rows

AUTH = {"JUDGMENT_API_KEY": "api-key", "JUDGMENT_ORG_ID": "org-1"}


def test_a_scaffolded_judge_passes_its_test_in_monty(tmp_path: Path) -> None:
    runner = CliRunner()
    init = runner.invoke(
        app, ["scorer", "init", "-n", "ToolUse", "-p", str(tmp_path), "-y"]
    )
    result = runner.invoke(
        app,
        [
            "scorer",
            "test",
            str(tmp_path / "tool_use.py"),
            "--trace",
            str(tmp_path / "tool_use_trace.json"),
            "-c",
            "Pass",
            "-c",
            "Fail",
        ],
    )

    assert (init.exit_code, result.exit_code, json.loads(result.output)) == (
        0,
        0,
        {
            "value": "Pass",
            "reason": "The agent called search_flights",
            "citations": [{"span_id": "search", "span_attribute": "span_name"}],
            "metrics": {"tool_calls": 1},
        },
    ), result.output


def test_a_conversation_judge_reads_the_conversation_it_is_given(
    tmp_path: Path,
) -> None:
    judge = tmp_path / "asked_twice.py"
    judge.write_text(
        "def judge(example):\n"
        "    asks = [row for row in example['conversation']\n"
        "            if row['content']['role'] == 'user']\n"
        "    return len(asks) > 1\n"
    )
    conversation = tmp_path / "conversation.ndjson"
    conversation.write_text(
        "\n".join(
            json.dumps({"kind": "item", "content": {"role": role, "text": "hi"}})
            for role in ("user", "assistant", "user")
        )
    )

    result = CliRunner().invoke(
        app,
        [
            "scorer",
            "test",
            str(judge),
            "--conversation",
            str(conversation),
            "-o",
            "binary",
        ],
    )

    assert (result.exit_code, json.loads(result.output)) == (
        0,
        {"value": True},
    ), result.output


def test_a_judge_that_returns_jev_prints_what_judgment_would_ask_jev(
    tmp_path: Path,
) -> None:
    judge = tmp_path / "refunded.py"
    judge.write_text(
        "CRITERIA = {True: 'It was'}\n\n"
        "def judge(example):\n"
        "    return jev({'reply': example['reply']}, 'Was a refund issued?',\n"
        "               criteria=CRITERIA)\n"
    )
    example = tmp_path / "example.json"
    example.write_text(json.dumps({"reply": "Refunded $20"}))

    result = CliRunner().invoke(
        app, ["scorer", "test", str(judge), "--example", str(example), "-o", "binary"]
    )

    assert (result.exit_code, json.loads(result.output)) == (
        0,
        {
            "jev_request": {
                "state": {"reply": "Refunded $20"},
                "instructions": "Was a refund issued?",
                "criteria": {"true": "It was", "false": None},
            }
        },
    ), result.output


@pytest.mark.parametrize(
    "state", ["{'tools': {'search'}}", "{'id': 2**60}", "{'score': float('nan')}"]
)
def test_a_jev_state_that_is_not_json_fails_the_judge(
    tmp_path: Path, state: str
) -> None:
    judge = tmp_path / "judge.py"
    judge.write_text(f"def judge(example):\n    return jev({state}, 'Ok?')\n")
    example = tmp_path / "example.json"
    example.write_text("{}")

    result = CliRunner().invoke(
        app, ["scorer", "test", str(judge), "--example", str(example), "-o", "binary"]
    )

    assert (result.exit_code, result.output.strip()) == (
        1,
        "jev() state may hold only dicts, lists, strings, bools, None, "
        "finite floats and ints up to 2**53",
    )


def test_the_local_test_rejects_code_monty_cannot_run(tmp_path: Path) -> None:
    judge = tmp_path / "judge.py"
    judge.write_text(
        "class Base:\n    pass\n\nclass Child(Base):\n    pass\n\n"
        "def judge(example):\n    return True\n"
    )
    trace = tmp_path / "trace.json"
    trace.write_text("[]")

    result = CliRunner().invoke(
        app, ["scorer", "test", str(judge), "--trace", str(trace), "-o", "binary"]
    )

    assert (result.exit_code, result.output.splitlines()[0]) == (
        1,
        "Judgment would reject this judge at upload:",
    )


def test_a_new_function_judge_uploads_as_a_categorical_judge(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = 'def judge(example):\n    return "Pass"\n'
    judge = tmp_path / "always_pass.py"
    judge.write_text(source)
    calls = []

    def fake_request(self, method, url, payload, params=None):  # type: ignore[no-untyped-def]
        calls.append((method, url, payload))
        return {"judges": []} if method == "GET" else {}

    monkeypatch.setattr("judgeval.cli.resolve_project_id", lambda *_: "project-1")
    monkeypatch.setattr(JudgmentApiClient, "_request", fake_request)

    result = CliRunner().invoke(
        app,
        [
            "scorer",
            "upload",
            str(judge),
            "-p",
            "demo",
            "-c",
            "Pass",
            "-c",
            "Fail",
            "-y",
        ],
        env=AUTH,
    )

    # Calls with the base URL dropped.
    sent = [(method, url[url.index("/v1/") :], body) for method, url, body in calls]
    judges_url = "/v1/projects/project-1/judges"
    assert (result.exit_code, sent) == (
        0,
        [
            ("GET", judges_url, {}),
            (
                "POST",
                judges_url,
                {
                    "judge": {
                        "name": "always_pass",
                        "judgeType": "custom",
                        "initialVersion": {
                            "scoreType": "categorical",
                            "outputs": [
                                {"name": "Pass", "description": ""},
                                {"name": "Fail", "description": ""},
                            ],
                        },
                        "config": {"functionSource": source},
                    }
                },
            ),
        ],
    ), result.output


def test_a_class_judge_upload_warns_that_class_judges_are_deprecated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    judge = tmp_path / "old_judge.py"
    judge.write_text(
        "from judgeval.judges import Judge\n"
        "from judgeval.hosted.responses import BinaryResponse\n\n"
        "class OldJudge(Judge[BinaryResponse]):\n"
        "    async def score(self, data):\n"
        "        return BinaryResponse(value=True, reason='ok')\n"
    )
    monkeypatch.setattr("judgeval.cli.resolve_project_id", lambda *_: "project-1")
    monkeypatch.setattr(
        JudgmentApiClient,
        "post_projects_scorers_custom_bundle",
        lambda self, project_id, payload: {"status": "success"},
    )
    monkeypatch.chdir(tmp_path)

    with caplog.at_level(logging.WARNING, logger="judgeval"):
        result = CliRunner().invoke(
            app, ["scorer", "upload", str(judge), "-p", "demo", "-y"], env=AUTH
        )

    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert (result.exit_code, warnings) == (
        0,
        [
            "Class judges are deprecated. Rewrite this one as a function judge, "
            "`def judge(example)` in one file; run `judgeval scorer init` for an example."
        ],
    ), result.output


def test_a_single_record_ndjson_trace_is_one_span(tmp_path: Path) -> None:
    trace = tmp_path / "trace.ndjson"
    trace.write_text('{"span_id": "root", "span_kind": "agent"}\n')

    assert load_rows(trace, "spans") == [{"span_id": "root", "span_kind": "agent"}]


def test_init_prints_a_test_command_that_runs_from_the_current_directory(
    tmp_path: Path,
) -> None:
    result = CliRunner().invoke(
        app, ["scorer", "init", "-n", "ToolUse", "-p", str(tmp_path), "-y"]
    )

    assert f"--trace {tmp_path / 'tool_use_trace.json'}" in result.output


def test_a_judge_that_calls_models_is_tested_with_sample_answers(
    tmp_path: Path,
) -> None:
    judge = tmp_path / "consensus.py"
    judge.write_text(
        "def judge(example):\n"
        "    calls = [{'prompt': 'Correct?', 'model': 'gpt-6-luna'}] * 2\n"
        "    votes = llm_many(calls)\n"
        "    votes.append(llm('Correct?', model='gpt-6-luna', effort='high'))\n"
        "    return votes.count('yes') >= 2\n"
    )
    example = tmp_path / "example.json"
    example.write_text("{}")
    answers = tmp_path / "answers.json"
    answers.write_text('["yes", "no", "yes"]')
    command = ["scorer", "test", str(judge), "--example", str(example), "-o", "binary"]

    passed = CliRunner().invoke(app, [*command, "--llm-answers", str(answers)])
    unanswered = CliRunner().invoke(app, command)

    assert (passed.exit_code, json.loads(passed.output)) == (0, {"value": True})
    assert unanswered.exit_code == 1
    assert "one answer per call with --llm-answers" in unanswered.output


@pytest.mark.parametrize(
    ("calls", "problem"),
    [
        ("[{'prompt': 'Correct?'}]", "model must be a non-empty string"),
        (
            "[{'prompt': 'Correct?', 'model': 'gpt-6-luna'}] * 21",
            "Judge made more than 20 model calls",
        ),
    ],
)
def test_a_judge_cannot_catch_an_error_in_how_it_calls_models(
    tmp_path: Path, calls: str, problem: str
) -> None:
    judge = tmp_path / "judge.py"
    judge.write_text(
        "def judge(example):\n"
        "    try:\n"
        f"        return llm_many({calls})[0] == 'yes'\n"
        "    except Exception:\n"
        "        return False\n"
    )
    example = tmp_path / "example.json"
    example.write_text("{}")
    answers = tmp_path / "answers.json"
    answers.write_text('["yes"]')

    result = CliRunner().invoke(
        app,
        [
            *["scorer", "test", str(judge), "--example", str(example)],
            *["-o", "binary", "--llm-answers", str(answers)],
        ],
    )

    assert result.exit_code == 1
    assert problem in result.output
