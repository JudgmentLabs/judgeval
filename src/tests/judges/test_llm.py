from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any, Dict, Iterator, List

import pytest

from judgeval.judges import llm, llm_many


class _Judgment(BaseHTTPRequestHandler):
    """Stands in for Judgment: answers a prompt with itself in capitals."""

    received: List[Dict[str, Any]] = []

    def log_message(self, format: str, *args: Any) -> None:
        pass

    def do_POST(self) -> None:
        calls = json.loads(self.rfile.read(int(self.headers["Content-Length"])))[
            "calls"
        ]
        self.received.extend(calls)
        refused = any(call["model"] == "unknown" for call in calls)
        body = (
            {"error": 'llm() has no model "unknown"'}
            if refused
            else {
                "answers": [
                    {"error": "gpt-6-luna: no answer"}
                    if call["prompt"] == "fail"
                    else {"value": call["prompt"].upper()}
                    for call in calls
                ]
            }
        )
        data = json.dumps(body).encode()
        self.send_response(400 if refused else 200)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


@pytest.fixture
def judgment(monkeypatch: pytest.MonkeyPatch) -> Iterator[List[Dict[str, Any]]]:
    _Judgment.received = []
    server = HTTPServer(("127.0.0.1", 0), _Judgment)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv("JUDGMENT_LLM_URL", f"http://127.0.0.1:{server.server_port}")
    yield _Judgment.received
    server.shutdown()
    server.server_close()


def test_a_judge_gets_its_answers_and_the_calls_that_failed(
    judgment: List[Dict[str, Any]],
) -> None:
    answer = llm("hi", model="gpt-6-luna", schema={"type": "string"})
    answers = llm_many(
        [
            {"prompt": "fail", "model": "gpt-6-luna"},
            {"prompt": "ok", "model": "gpt-6-luna"},
        ]
    )

    assert (answer, str(answers[0]), answers[1]) == (
        "HI",
        "gpt-6-luna: no answer",
        "OK",
    )
    assert judgment[0] == {
        "prompt": "hi",
        "model": "gpt-6-luna",
        "effort": "medium",
        "schema": {"type": "string"},
    }
    with pytest.raises(RuntimeError, match="gpt-6-luna: no answer"):
        llm("fail", model="gpt-6-luna")
    with pytest.raises(RuntimeError, match='no model "unknown"'):
        llm("hi", model="unknown")


def test_llm_says_it_needs_judgment_when_run_elsewhere(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("JUDGMENT_LLM_URL", raising=False)
    with pytest.raises(RuntimeError, match="only while Judgment runs the judge"):
        llm("hi", model="gpt-6-luna")
