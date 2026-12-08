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


def test_refuses_a_symlinked_env_file(tmp_path: Path, claimed: list[dict]) -> None:
    (tmp_path / "real.env").write_text("")
    (tmp_path / ".env").symlink_to(tmp_path / "real.env")

    result = CliRunner().invoke(
        app, ["keys", "claim", "jkc_code", "--env-file", str(tmp_path / ".env")]
    )

    assert (result.exit_code, claimed) == (2, [])


def test_does_not_spend_the_code_when_the_file_cannot_be_written(
    tmp_path: Path, claimed: list[dict]
) -> None:
    result = CliRunner().invoke(
        app,
        ["keys", "claim", "jkc_code", "--env-file", str(tmp_path / "missing" / ".env")],
    )

    assert (result.exit_code, claimed) == (2, [])


def test_does_not_spend_the_code_on_a_directory(
    tmp_path: Path, claimed: list[dict]
) -> None:
    result = CliRunner().invoke(
        app, ["keys", "claim", "jkc_code", "--env-file", str(tmp_path)]
    )

    assert (result.exit_code, claimed) == (2, [])


def test_a_personal_code_goes_to_its_own_route_and_variable(
    tmp_path: Path, claimed: list[dict]
) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("JUDGMENT_INGEST_KEY='jli_kept'\n")

    result = CliRunner().invoke(
        app, ["keys", "claim", "jpc_code", "--env-file", str(env_file)]
    )

    assert result.exit_code == 0, result.output
    assert claimed[0]["url"].endswith("/v1/api-keys/claim")
    assert env_file.read_text() == (
        "JUDGMENT_INGEST_KEY='jli_kept'\n"
        "JUDGMENT_API_KEY='jli_secret'\n"
        "JUDGMENT_ORG_ID='org-1'\n"
    )


def test_refuses_a_code_it_does_not_know(tmp_path: Path, claimed: list[dict]) -> None:
    result = CliRunner().invoke(
        app, ["keys", "claim", "xyz_code", "--env-file", str(tmp_path / ".env")]
    )

    assert (result.exit_code, claimed) == (2, [])


def test_does_not_spend_the_code_when_the_file_cannot_be_read(
    tmp_path: Path, claimed: list[dict]
) -> None:
    env_file = tmp_path / ".env"
    env_file.touch(mode=0o200)

    result = CliRunner().invoke(
        app, ["keys", "claim", "jpc_code", "--env-file", str(env_file)]
    )

    assert (result.exit_code, claimed) == (2, [])


def test_warns_when_the_key_is_for_another_organization(
    tmp_path: Path, claimed: list[dict]
) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("JUDGMENT_ORG_ID=org-0\n")

    result = CliRunner().invoke(
        app, ["keys", "claim", "jpc_code", "--env-file", str(env_file)]
    )

    assert result.exit_code == 0, result.output
    assert "JUDGMENT_ORG_ID=org-0" in result.output
