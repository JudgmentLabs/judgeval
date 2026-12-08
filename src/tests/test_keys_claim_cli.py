from __future__ import annotations

import subprocess
from pathlib import Path

import httpx
import pytest
from typer.testing import CliRunner

from judgeval.cli import app

KEY = {"organization_id": "org-1", "name": "my-agent", "api_key": "jli_secret"}


@pytest.fixture
def claimed(monkeypatch: pytest.MonkeyPatch) -> list[dict]:
    calls: list[dict] = []

    def post(url: str, json: dict, timeout: float) -> httpx.Response:
        calls.append({"url": url, "json": json})
        return httpx.Response(200, json=KEY, request=httpx.Request("POST", url))

    monkeypatch.setattr(httpx, "post", post)
    return calls


def test_writes_the_key_to_the_env_file_without_printing_it(
    tmp_path: Path, claimed: list[dict]
) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("OTHER=1\nJUDGMENT_INGEST_KEY='old'\n")

    result = CliRunner().invoke(
        app, ["keys", "claim", "jkc_code", "--env-file", str(env_file)]
    )

    assert result.exit_code == 0, result.output
    assert "jli_secret" not in result.output
    assert claimed[0]["json"] == {"code": "jkc_code"}
    assert env_file.read_text() == (
        "OTHER=1\nJUDGMENT_INGEST_KEY='jli_secret'\nJUDGMENT_ORG_ID='org-1'\n"
    )


def test_refuses_an_env_file_git_would_commit(
    tmp_path: Path, claimed: list[dict]
) -> None:
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)

    result = CliRunner().invoke(
        app, ["keys", "claim", "jkc_code", "--env-file", str(tmp_path / ".env")]
    )

    assert (result.exit_code, claimed) == (2, [])
