from __future__ import annotations

import asyncio
import gzip
import json
import shlex
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from importlib.metadata import entry_points
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

from judgeval.cli import app
from judgeval_harbor import _upload
from judgeval_harbor.plugin import JudgmentPlugin

from .test_trials import RESULT, write_trial


class Judgment:
    """A stand-in server that answers each request with the next status."""

    def __init__(self):
        self.replies, self.received, self.projects = [], [], []
        test = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                assert self.headers["Authorization"] == "Bearer key"
                assert self.headers["X-Organization-Id"] == "org"
                body = self.rfile.read(int(self.headers["Content-Length"]))
                status, reply = test.replies.pop(0), {}
                if self.path == "/v1/projects/resolve/":
                    test.projects.append(json.loads(body)["project_name"])
                    reply = {"project_id": "p1"} if status == 200 else {}
                elif status == 200:
                    assert self.path == "/otel/v1/traces"
                    assert self.headers["X-Project-Id"] == "p1"
                    [resource] = json.loads(gzip.decompress(body))["resourceSpans"]
                    test.received += resource["scopeSpans"][0]["spans"]
                self.send_response(status)
                self.send_header("Retry-After", "3")
                self.end_headers()
                self.wfile.write(json.dumps(reply).encode())

            def log_message(self, *_):
                pass

        self.server = HTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}"

    def labels(self):
        """The labels of each span received."""
        return [
            {a["key"]: a["value"].get("stringValue") for a in span["attributes"]}
            for span in self.received
        ]

    def attempts(self):
        """The attempt each span received came from."""
        return [labels["judgment.session_id"] for labels in self.labels()]


@pytest.fixture
def judgment(monkeypatch):
    judgment = Judgment()
    monkeypatch.setenv("JUDGMENT_API_KEY", "key")
    monkeypatch.setenv("JUDGMENT_ORG_ID", "org")
    monkeypatch.setenv("JUDGMENT_API_URL", judgment.url)
    thread = threading.Thread(target=judgment.server.serve_forever)
    thread.start()
    yield judgment
    judgment.server.shutdown()
    thread.join()
    judgment.server.server_close()


@pytest.fixture
def run_job(tmp_path):
    """Runs one trial, given the errors that each of its attempts recorded."""

    async def run(plugin, attempts, max_retries, trial):
        callbacks: list = []
        config = SimpleNamespace(
            job_name="job-1",
            retry=SimpleNamespace(
                max_retries=max_retries, is_retryable=lambda name: name != "Timeout"
            ),
        )
        await plugin.on_job_start(
            SimpleNamespace(config=config, on_trial_ended=callbacks.append)
        )
        for number, errors in enumerate(attempts):
            result = {**trial, "id": f"attempt-{number}", "source": "terminal-bench"}
            write_trial(tmp_path / "trial", result)
            recorded = [SimpleNamespace(exception_type=name) for name in errors]
            await callbacks[0](
                SimpleNamespace(
                    result=SimpleNamespace(recorded_exceptions=lambda: recorded),
                    config=SimpleNamespace(trials_dir=tmp_path, trial_name="trial"),
                )
            )
        await plugin.on_job_end(None)

    return lambda plugin, attempts=((),), max_retries=0, trial=RESULT: asyncio.run(
        run(plugin, attempts, max_retries, trial)
    )


def test_a_failed_upload_does_not_break_the_run_and_is_sent_at_the_end(
    judgment, run_job
):
    judgment.replies = [200, 200, 503, 200]
    run_job(JudgmentPlugin("coding agents", customer="acme", user=""))
    assert judgment.projects == ["coding agents"]
    assert judgment.attempts() == ["attempt-0"] * 6
    names = (
        "harbor.benchmark",
        "harbor.experiment",
        "judgment.customer_id",
        "judgment.customer_user_id",
    )
    assert [judgment.labels()[-1].get(name) for name in names] == [
        "terminal-bench",
        "job-1",
        "acme",
        None,
    ]


def test_a_rate_limited_upload_waits_as_long_as_judgment_asks(
    judgment, run_job, monkeypatch
):
    waits: list = []
    monkeypatch.setattr(_upload.time, "sleep", waits.append)
    judgment.replies = [429, 200, 200, 429, 200]
    run_job(JudgmentPlugin("p"))
    assert waits == [3, 3]
    assert judgment.attempts() == ["attempt-0"] * 6


@pytest.mark.parametrize("last", [(), ("error",)])
def test_a_retried_trial_is_sent_once_with_its_last_attempt(judgment, run_job, last):
    judgment.replies = [200, 200, 200]
    run_job(JudgmentPlugin("p"), attempts=(("error",), last), max_retries=1)
    assert judgment.attempts() == ["attempt-1"] * 6


def test_an_error_harbor_never_retries_is_sent_without_waiting_for_the_job(
    judgment, run_job
):
    # Were it held until the job ended, the 503 would leave it unsent.
    judgment.replies = [200, 200, 503, 200]
    run_job(JudgmentPlugin("p"), attempts=(("Timeout",),), max_retries=1)
    assert judgment.attempts() == ["attempt-0"] * 6


@pytest.mark.parametrize(
    "status, url", [(401, None), (307, None), (200, "api.judgmentlabs.ai")]
)
def test_a_refused_key_or_bad_url_stops_the_job_before_any_trial(
    judgment, run_job, monkeypatch, status, url
):
    judgment.replies = [status]
    monkeypatch.setenv("JUDGMENT_API_URL", url or judgment.url)
    with pytest.raises(SystemExit, match="no trial was started"):
        run_job(JudgmentPlugin("p"))


def test_the_root_arrives_last_when_a_trace_is_split(judgment, run_job, monkeypatch):
    monkeypatch.setattr(_upload, "BATCH_BYTES", 1)
    judgment.replies = [200] * 8
    run_job(JudgmentPlugin("p"))
    assert ["parentSpanId" in span for span in judgment.received] == [True] * 5 + [
        False
    ]


def test_a_trial_that_cannot_be_read_does_not_break_the_run(judgment, run_job, capsys):
    judgment.replies = [200, 200]
    run_job(JudgmentPlugin("p"), trial={})
    assert "1 trials were not sent: trial." in capsys.readouterr().out


def test_a_path_in_the_api_url_is_ignored_as_in_judgeval(
    judgment, run_job, monkeypatch
):
    monkeypatch.setenv("JUDGMENT_API_URL", f"{judgment.url}/api")
    judgment.replies = [200, 200, 200]
    run_job(JudgmentPlugin("p"))
    assert judgment.projects == ["p"]
    assert judgment.attempts() == ["attempt-0"] * 6


def test_a_redirected_upload_is_reported_as_not_sent(judgment, run_job, capsys):
    judgment.replies = [200, 200, 307, 307]
    run_job(JudgmentPlugin("p"))
    assert "1 trials were not sent: trial." in capsys.readouterr().out


def test_trials_missed_in_an_outage_can_be_sent_with_the_printed_command(
    judgment, run_job, monkeypatch, capsys
):
    monkeypatch.setenv("JUDGMENT_API_URL", "http://127.0.0.1:1")
    run_job(JudgmentPlugin("coding agents", customer=0))
    command = shlex.split(capsys.readouterr().out.splitlines()[-1])

    monkeypatch.setenv("JUDGMENT_API_URL", judgment.url)
    judgment.replies = [200, 200]
    assert CliRunner().invoke(app, command[1:]).exit_code == 0
    assert judgment.projects == ["coding agents"]
    labels = judgment.labels()[-1]
    assert (labels["harbor.experiment"], labels["judgment.customer_id"]) == (
        "job-1",
        "0",
    )


def test_an_outage_at_the_start_is_not_retried_until_the_job_ends(judgment, run_job):
    judgment.replies = [503, 200, 200]
    run_job(JudgmentPlugin("p"))
    assert judgment.attempts() == ["attempt-0"] * 6


def test_the_plugin_never_loads_a_dotenv_file(tmp_path):
    """Harbor's agents read its environment, so a value from .env could change the run."""
    (tmp_path / ".env").write_text("CLAUDE_CODE_MAX_OUTPUT_TOKENS=1\n")
    script = (
        "import os, sys\n"
        "before = dict(os.environ)\n"
        "from importlib.metadata import entry_points\n"
        "[plugin] = entry_points(group='harbor.plugins', name='judgment')\n"
        "plugin.load()\n"
        "print(dict(os.environ) == before, 'judgeval' in sys.modules)\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout == "True False\n"


def test_harbor_finds_the_plugin_by_name():
    [plugin] = entry_points(group="harbor.plugins", name="judgment")
    assert plugin.load() is JudgmentPlugin


def test_import_sends_finished_trials_and_skips_the_rest(judgment, tmp_path):
    job = tmp_path / "job-1"
    write_trial(job / "done")
    write_trial(job / "unfinished", {**RESULT, "finished_at": None})
    write_trial(job / "running")
    (job / "running" / "result.json").unlink()
    (job / "result.json").write_text("{}")
    (job / "config.json").write_text('{"job_name": "job-1"}')
    # An agent can save files that look like another trial.
    for trial in ("done", "running"):
        write_trial(job / trial / "artifacts" / "forged", {**RESULT, "id": "forged"})
    command = ["harbor", "import", str(job), "--project", "coding agents"]

    dry = CliRunner().invoke(app, [*command, "--dry-run"])
    assert (dry.exit_code, judgment.projects) == (0, [])

    judgment.replies = [200, 200]
    result = CliRunner().invoke(app, command)
    assert (result.exit_code, judgment.projects) == (0, ["coding agents"])
    assert judgment.attempts() == ["trial-1"] * 6
    assert judgment.labels()[-1]["harbor.experiment"] == "job-1"


def test_import_sends_the_rest_but_fails_when_a_folder_cannot_be_read(
    judgment, tmp_path
):
    (tmp_path / "a-locked").mkdir(mode=0)
    write_trial(tmp_path / "b")
    judgment.replies = [200, 200]
    result = CliRunner().invoke(
        app, ["harbor", "import", str(tmp_path), "--project", "p"]
    )
    assert judgment.attempts() == ["trial-1"] * 6
    assert result.exit_code == 1
    assert "cannot be read, skipped" in result.output


def test_import_stops_when_nothing_can_be_sent_but_not_for_one_refused_trial(
    judgment, tmp_path
):
    for name in ("a", "b", "c"):
        write_trial(tmp_path / name, {**RESULT, "id": name})
    command = ["harbor", "import", str(tmp_path), "--project", "p"]

    judgment.replies = [403, 403]
    result = CliRunner().invoke(app, command)
    assert (result.exit_code, len(judgment.projects)) == (1, 2)
    assert "stopped" in result.output

    # The first trial breaks the server, and the empty upload after it works.
    judgment.replies = [200, 500, 200, 200, 200]
    assert CliRunner().invoke(app, command).exit_code == 1
    assert judgment.attempts() == ["b"] * 6 + ["c"] * 6
