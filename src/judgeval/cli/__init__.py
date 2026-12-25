#!/usr/bin/env python3

import os
import subprocess
import sys
import traceback
import click
import typer
import re
from contextlib import contextmanager
from pathlib import Path
import json
from typing import Optional
import shlex
from judgeval.utils import resolve_project_id
from judgeval.internal.api import JudgmentSyncClient
from judgeval.api import JudgmentApiClient
from judgeval.env import JUDGMENT_API_URL
from judgeval.logger import judgeval_logger
from judgeval.exceptions import JudgmentAPIError, JudgmentProjectNotFoundError
from judgeval.version import get_version
from judgeval.utils.url import url_for
from judgeval.judges.function_judge import OutputType


app = typer.Typer(
    no_args_is_help=True,
    pretty_exceptions_enable=False,
    pretty_exceptions_show_locals=False,
    pretty_exceptions_short=False,
    rich_help_panel=None,
    rich_markup_mode=None,
)

scorer_app = typer.Typer(
    no_args_is_help=True,
    pretty_exceptions_enable=False,
    pretty_exceptions_show_locals=False,
    pretty_exceptions_short=False,
    rich_help_panel=None,
    rich_markup_mode=None,
)

app.add_typer(scorer_app, name="scorer", help="Commands to manage Code judges")

test_app = typer.Typer(
    no_args_is_help=True,
    pretty_exceptions_enable=False,
    pretty_exceptions_show_locals=False,
    pretty_exceptions_short=False,
    rich_help_panel=None,
    rich_markup_mode=None,
)

app.add_typer(
    test_app, name="test", help="Run test suites against the agent in this folder"
)

env_app = typer.Typer(
    no_args_is_help=True,
    pretty_exceptions_enable=False,
    pretty_exceptions_show_locals=False,
    pretty_exceptions_short=False,
    rich_help_panel=None,
    rich_markup_mode=None,
)

test_app.add_typer(
    env_app,
    name="env",
    help="Keep test environments as files in .judgment/environments/",
)


dataset_app = typer.Typer(
    no_args_is_help=True,
    pretty_exceptions_enable=False,
    rich_markup_mode=None,
)

app.add_typer(
    dataset_app, name="dataset", help="Upload tables and their files as datasets"
)

keys_app = typer.Typer(
    no_args_is_help=True,
    pretty_exceptions_enable=False,
    rich_markup_mode=None,
)

app.add_typer(keys_app, name="keys", help="Write API keys to an env file")

harbor_app = typer.Typer(
    no_args_is_help=True,
    pretty_exceptions_enable=False,
    rich_markup_mode=None,
)

app.add_typer(harbor_app, name="harbor", help="Send Harbor runs to Judgment as traces")


@harbor_app.callback()
def harbor_callback():
    """Keeps `import` a subcommand: Typer drops the name of an only command."""


# By the claim code's prefix: the route that redeems it, and the variable its
# key belongs in. An ingest key goes to the tracer, a personal key to the SDK.
_CLAIMS = {
    "jkc_": ("/v1/ingest-api-keys/claim", "JUDGMENT_INGEST_KEY"),
    "jpc_": ("/v1/api-keys/claim", "JUDGMENT_API_KEY"),
}


@keys_app.command("claim")
def keys_claim(
    code: str = typer.Argument(
        help="Claim code from the create_ingest_api_key or create_personal_api_key tool"
    ),
    env_file: Path = typer.Option(
        Path(".env"), "--env-file", help="The env file to write the key to"
    ),
):
    """Swap a claim code for the API key it reserved and write it to an env file.

    Writes JUDGMENT_INGEST_KEY for an ingest key or JUDGMENT_API_KEY for a
    personal key, with JUDGMENT_ORG_ID, and prints only their names, so the key
    never appears in a terminal or a coding agent's context.
    """
    import httpx
    from dotenv import get_key, set_key

    claim = _CLAIMS.get(code[:4])
    if claim is None:
        typer.echo("Error: not a claim code. One starts with jkc_ or jpc_.", err=True)
        raise typer.Exit(2)
    route, variable = claim

    if env_file.is_symlink():
        typer.echo(f"Error: {env_file} is a symlink. Pass the file itself.", err=True)
        raise typer.Exit(2)
    # Exit 1 means git would commit the file: it is tracked, or not ignored.
    # Exit 128, or no git, means it is outside a repository.
    try:
        ignored = subprocess.run(
            ["git", "check-ignore", "-q", "--", env_file.name],
            cwd=env_file.resolve().parent,
            capture_output=True,
        ).returncode
    except FileNotFoundError:
        ignored = 128
    if ignored == 1:
        typer.echo(f"Error: git would commit {env_file}. Ignore it first.", err=True)
        raise typer.Exit(2)
    # Before redeeming, so a file that cannot be read and written does not spend
    # the code.
    try:
        os.close(os.open(env_file, os.O_RDWR | os.O_CREAT | os.O_APPEND, 0o600))
    except OSError as error:
        typer.echo(f"Error: cannot read and write {env_file}: {error}", err=True)
        raise typer.Exit(2) from None

    try:
        response = httpx.post(url_for(route), json={"code": code}, timeout=30)
    except httpx.RequestError as error:
        typer.echo(f"Error: could not reach Judgment: {error}", err=True)
        raise typer.Exit(2) from None
    if response.is_error:
        typer.echo(f"Error: {response.status_code} {response.text}", err=True)
        raise typer.Exit(2)
    key = response.json()

    replaced = get_key(env_file, "JUDGMENT_ORG_ID")
    set_key(env_file, variable, key["api_key"])
    set_key(env_file, "JUDGMENT_ORG_ID", key["organization_id"])
    typer.echo(
        f"Wrote {variable} and JUDGMENT_ORG_ID for key '{key['name']}' to {env_file}."
    )
    if replaced and replaced != key["organization_id"]:
        typer.echo(
            f"Warning: {env_file} had JUDGMENT_ORG_ID={replaced}. "
            "Other keys in it may belong to that organization.",
            err=True,
        )


def _row_columns(specs: list[str]) -> dict[str, tuple[str, str]]:
    """Parse each COLUMN=DATASET:KEY spec of --rows-column."""
    parsed = {}
    for spec in specs:
        column, _, target = spec.partition("=")
        dataset, _, key = target.rpartition(":")
        if not (column and dataset and key):
            raise ValueError(
                f"--rows-column '{spec}' must look like COLUMN=DATASET:KEY."
            )
        parsed[column] = (dataset, key)
    return parsed


@dataset_app.command("upload")
def dataset_upload(
    source: str = typer.Argument(
        help="A .csv, .tsv, .json, .jsonl or .parquet table: a local path, s3:// URL or https:// URL"
    ),
    name: str = typer.Option(..., "--name", "-n", help="The new dataset's name"),
    project_name: Optional[str] = typer.Option(
        None,
        "--project",
        "-p",
        help="Project name; defaults to the one .judgment/judgment.json names",
    ),
    file_columns: list[str] = typer.Option(
        [],
        "--file-column",
        "-f",
        help="A column of s3://, https:// or local file links to copy into Judgment; repeat for each",
    ),
    inline_file_columns: list[str] = typer.Option(
        [],
        "--inline-file-column",
        help="A column whose content, such as a JSON trajectory, is stored as one file per cell; repeat for each",
    ),
    row_columns: list[str] = typer.Option(
        [],
        "--rows-column",
        help="COLUMN=DATASET:KEY: a column of keys, one or a list per cell, naming rows of another dataset by its KEY column, such as gold=corpus:sample_id; repeat for each",
    ),
    conversation_columns: list[str] = typer.Option(
        [],
        "--conversation-column",
        help="A column of agent trajectories (ATIF), each frozen as a conversation that opens in the conversation view; at most one",
    ),
    name_column: Optional[str] = typer.Option(
        None,
        "--name-column",
        help="A column whose value names each row's inline files, such as sample_id for <sample_id>.json",
    ),
    source_columns: bool = typer.Option(
        True,
        "--source-columns/--no-source-columns",
        help="Keep each file column's original link in a <column>_source column",
    ),
    overwrite: bool = typer.Option(
        False, "--overwrite", help="Replace a dataset of the same name"
    ),
    concurrency: int = typer.Option(
        8, "--concurrency", min=1, help="How many files to read and store at a time"
    ),
):
    """Create a dataset from a table, copying the files it names into Judgment.

    s3:// links, and an s3:// table, are read here with your own AWS
    credentials (pip install 'judgeval[s3]'); Parquet needs
    'judgeval[parquet]'. Judgment never reads your buckets, and the dataset
    keeps no link to them: each file is copied once, and identical files are
    stored once.

    Exits 1 if some files could not be stored (their cells are left empty
    and listed), and 2 if the dataset could not be created.
    """
    from judgeval import Judgeval
    from judgeval.testing._runner import RunnerError, load_config

    try:
        if not project_name:
            project_name, _ = load_config(Path.cwd())
        client = Judgeval(project_name=project_name)
        result = client.datasets.upload_table(
            source,
            name,
            file_columns=file_columns,
            inline_file_columns=inline_file_columns,
            row_columns=_row_columns(row_columns),
            conversation_columns=conversation_columns,
            name_column=name_column,
            source_columns=source_columns,
            overwrite=overwrite,
            concurrency=concurrency,
        )
    except RunnerError:
        typer.echo(
            "Error: pass --project, or run this where .judgment/judgment.json is.",
            err=True,
        )
        raise typer.Exit(2)
    except (
        ValueError,
        ImportError,
        OSError,
        RuntimeError,
        JudgmentAPIError,
    ) as error:
        typer.echo(f"Error: {error}", err=True)
        raise typer.Exit(2)
    if result is None:
        typer.echo(f"Error: project '{project_name}' was not found.", err=True)
        raise typer.Exit(2)
    stored = f"{result.files} files"
    if conversation_columns:
        stored += f" and {result.conversations} conversations"
    typer.echo(f"Created dataset '{name}': {result.rows} rows, {stored} stored.")
    for failure in result.failures:
        typer.echo(
            f"Row {failure.row}, {failure.column}: {failure.source}: {failure.error}",
            err=True,
        )
    if result.failures:
        typer.echo(
            f"{len(result.failures)} cell(s) could not be stored; they are empty.",
            err=True,
        )
        raise typer.Exit(1)


def _stdin_is_a_terminal() -> bool:
    """False for a coding agent or CI, which must never be left waiting on a prompt."""
    return sys.stdin.isatty()


def _choose(label: str, options: list[str]) -> int:
    """Show the options numbered from 1 and ask for one; returns its index."""
    for number, option in enumerate(options, 1):
        typer.echo(f"  {number}. {option}")
    chosen: int = typer.prompt(label, type=click.IntRange(1, len(options)))
    return chosen - 1


def _choose_project(api_key: str, organization_id: str) -> str:
    """Ask which of the organization's projects this agent belongs to."""
    with _exit_2_on_error():
        client = JudgmentApiClient(JUDGMENT_API_URL, api_key, organization_id)
        projects = client.list_projects()["projects"]
    names = sorted(project["project_name"] for project in projects)
    if not names:
        raise typer.BadParameter(
            "This organization has no projects. Create one in Judgment first."
        )
    return names[_choose("Project", names)]


def _choose_baseline_suite(client) -> str:
    """Ask which of the project's test suites is the baseline, or create one."""
    from judgeval.testing._runner import _pages

    with _exit_2_on_error():
        names: list[str] = [
            suite["name"] for suite in _pages(client.test_suites.list, "test_suites")
        ]
    chosen = _choose("Baseline test suite", [*names, "Create a new test suite"])
    if chosen < len(names):
        return names[chosen]
    name: str = typer.prompt("Name for the new test suite", default="Baseline")
    with _exit_2_on_error():
        client.test_suites.create(name)
    return name


@test_app.command("init")
def test_init(
    project_name: Optional[str] = typer.Option(
        None,
        "--project",
        "-p",
        help="Project name; asked for on a terminal when not given",
    ),
    suites: list[str] = typer.Option(
        [],
        "--suite",
        "-s",
        help="A test suite `judgeval test run` runs by default, by ID or name; repeat for each",
    ),
    api_key: str = typer.Option(None, envvar="JUDGMENT_API_KEY"),
    organization_id: str = typer.Option(None, envvar="JUDGMENT_ORG_ID"),
):
    """Create .judgment/ in this folder: judgment.json and a run.py to fill in.

    On a terminal, asks for the project and the baseline test suite when they
    are not given. Without a terminal it never asks.
    """
    from judgeval import Judgeval
    from judgeval.testing import _runner

    if not api_key or not organization_id:
        raise typer.BadParameter(
            "Set JUDGMENT_API_KEY and JUDGMENT_ORG_ID, in the environment or a .env file."
        )
    interactive = _stdin_is_a_terminal()
    if not project_name and not interactive:
        raise typer.BadParameter("Pass --project: there is no terminal to ask on.")
    try:
        _runner.refuse_existing(Path.cwd())
    except FileExistsError as error:
        raise typer.BadParameter(str(error))

    if not project_name:
        project_name = _choose_project(api_key, organization_id)
    if not suites and interactive:
        client = Judgeval(
            project_name=project_name, api_key=api_key, organization_id=organization_id
        )
        suites = [_choose_baseline_suite(client)]
    for path in _runner.init(Path.cwd(), project_name, suites):
        typer.echo(f"Wrote {path.relative_to(Path.cwd())}")
    if not suites:
        typer.echo(
            'No test suite set: add its name or ID to "suites" in '
            ".judgment/judgment.json, or pass --suite to `judgeval test run`."
        )


_SUITES = typer.Option(
    [],
    "--suite",
    "-s",
    help="A test suite, by ID or name, to use instead of the ones in judgment.json; repeat for each",
)
_CANDIDATE = typer.Option(
    None,
    "--candidate",
    help="What is being tested, such as a git SHA or a model name",
)


@test_app.command("run")
def test_run(
    suites: list[str] = _SUITES,
    candidate: str = _CANDIDATE,
    retry_failures: bool = typer.Option(
        False,
        "--retry-failures",
        help="Run failed cases once more and count a case that then passes as passed",
    ),
    concurrency: int = typer.Option(
        4, "--concurrency", min=1, help="How many cases to run at a time"
    ),
    harbor: bool = typer.Option(
        False,
        "--harbor",
        help="Play each case in its own container with Harbor, from the Dockerfile in this folder",
    ),
    harbor_compose: list[Path] = typer.Option(
        [],
        "--harbor-compose",
        exists=True,
        dir_okay=False,
        resolve_path=True,
        help="A Docker Compose overlay for each --harbor container, whose service is main; repeat for each",
    ),
    cases: list[str] = typer.Option(
        [],
        "--case",
        help="Play only this case, by ID or name, of each suite; repeat for each",
    ),
    limit: Optional[int] = typer.Option(
        None,
        "--limit",
        min=1,
        help="Play only the first N cases of each suite, or of the ones --case names",
    ),
    baseline: Optional[str] = typer.Option(
        None,
        "--baseline",
        help="Compare each run with the newest fully scored run whose candidate starts with this, such as main-",
    ),
):
    """Run test suites through .judgment/run.py.

    --case and --limit play only some of each suite's cases, in the suite's
    order, and --retry-failures then retries only among those. Each suite
    must contain every case that --case names. Both work with --harbor.

    With --harbor, each case runs in a fresh container built from the
    Dockerfile here, and Harbor's job logs go to .judgment/harbor/.
    --harbor-compose changes those containers, for example with
    `network_mode: host` so the agent reaches services on this machine.
    Paths inside an overlay, such as an env_file, must be absolute: Compose
    resolves relative ones against each case's own task folder.

    With --baseline, each suite's report adds a table of the pass rate and
    each metric against that run, and the cases whose outcome changed.

    Exits 1 if a case fails, and 2 if the suites could not be run.
    """
    from judgeval.testing import _harbor, _runner

    if harbor_compose and not harbor:
        typer.echo("--harbor-compose needs --harbor", err=True)
        raise typer.Exit(2)
    with _exit_2_on_error():
        if harbor:
            failures = _harbor.run_suites(
                Path.cwd(),
                suites,
                candidate,
                retry_failures,
                concurrency,
                cases,
                limit,
                baseline,
                harbor_compose,
            )
        else:
            failures = _runner.run_suites(
                Path.cwd(),
                suites,
                candidate,
                retry_failures,
                concurrency,
                cases,
                limit,
                baseline,
            )
    if failures:
        typer.echo(f"{failures} test case(s) failed", err=True)
        raise typer.Exit(1)


_CASE_FILE = typer.Argument(
    ...,
    envvar="JUDGMENT_TEST_CASE",
    help="A test case file that `judgeval test start --out` wrote",
)


@test_app.command("start")
def test_start(
    out: Path = typer.Option(
        ...,
        "--out",
        "-o",
        help="A new or empty folder to write one <case ID>.json per case into",
    ),
    suites: list[str] = _SUITES,
    candidate: str = _CANDIDATE,
):
    """Start test runs and write each case to a file, to be played elsewhere.

    Each file holds one case and its test environment. Deliver it to the
    process that runs your agent, such as a container, and there run
    `judgeval test play FILE`, then `judgeval test result FILE` for the score.
    """
    from judgeval.testing import _runner

    with _exit_2_on_error():
        for line in _runner.start_suites(Path.cwd(), suites, candidate, out):
            typer.echo(line)


@test_app.command("play")
def test_play(case_file: Path = _CASE_FILE):
    """Run the agent on one handed-over case, through .judgment/run.py.

    Tags the trace with the case and its run, and applies the case's test
    environment, as `judgeval test run` does. Exits 2 if the agent raised.
    """
    from judgeval.testing import _runner

    with _exit_2_on_error():
        _runner.play(Path.cwd(), case_file)


@test_app.command("result")
def test_result(
    case_file: Path = _CASE_FILE,
    timeout: float = typer.Option(
        900, "--timeout", help="Seconds to wait for the case to be scored"
    ),
):
    """Wait for one handed-over case's score.

    Exits 1 if the case failed, and 2 if it was not scored in time.
    """
    from judgeval.testing import _runner

    with _exit_2_on_error():
        result = _runner.wait_for_result(
            _project_client(), _runner.read_case(case_file), timeout
        )
    if result["passed"] is False:
        for line in _runner.failed_check_lines(result):
            typer.echo(line, err=True)
        raise typer.Exit(1)


@contextmanager
def _exit_2_on_error():
    """Report why a `judgeval test` command could not do its job, and exit 2."""
    from judgeval.testing._runner import RunnerError

    try:
        yield
    except (
        RunnerError,
        TimeoutError,
        JudgmentAPIError,
        JudgmentProjectNotFoundError,
    ) as error:
        typer.echo(f"Error: {error}", err=True)
        raise typer.Exit(2)
    except Exception:
        # The agent's own error, or a bug: the traceback is what the user needs.
        traceback.print_exc()
        raise typer.Exit(2)


def _project_client():
    """A client for the project that .judgment/judgment.json names."""
    from judgeval import Judgeval
    from judgeval.testing._runner import load_config

    project, _ = load_config(Path.cwd())
    return Judgeval(project_name=project)


@env_app.command("push")
def test_env_push(
    names: list[str] = typer.Argument(
        None, help="Environments to publish; every file when none is named"
    ),
):
    """Publish the test environments in .judgment/environments/.

    Creates an environment Judgment does not have, and adds a version when a
    file's definition differs from the latest one. Versions never change.
    """
    from judgeval.testing import _environments

    with _exit_2_on_error():
        for line in _environments.push(_project_client(), Path.cwd(), names or []):
            typer.echo(line)


@env_app.command("pull")
def test_env_pull(
    names: list[str] = typer.Argument(
        None, help="Environments to write; every one the project has when none is named"
    ),
    force: bool = typer.Option(
        False, "--force", help="Replace files that exist, losing their local changes"
    ),
):
    """Write a file in .judgment/environments/ for each of the project's test environments.

    Writes the latest version of each. Replaces a file only with --force.
    """
    from judgeval.testing import _environments

    with _exit_2_on_error():
        for line in _environments.pull(
            _project_client(), Path.cwd(), names or [], force
        ):
            typer.echo(line)


@env_app.command("status")
def test_env_status():
    """Compare the files in .judgment/environments/ with the project's test environments.

    Says, for each, whether the file matches the latest version, matches an
    earlier one, differs from every version, or exists on one side only.
    Changes nothing.
    """
    from judgeval.testing import _environments

    with _exit_2_on_error():
        for line in _environments.status(_project_client(), Path.cwd()):
            typer.echo(line)


@app.command(
    context_settings={"allow_extra_args": True, "ignore_unknown_options": True}
)
def load_otel_env(
    ctx: typer.Context,
    project_name: str = typer.Argument(help="Project name to send telemetry to"),
    api_key: str = typer.Option(None, envvar="JUDGMENT_API_KEY"),
    organization_id: str = typer.Option(None, envvar="JUDGMENT_ORG_ID"),
):
    """Run command with OpenTelemetry environment variables configured for Judgment."""
    if not api_key or not organization_id:
        raise typer.BadParameter("JUDGMENT_API_KEY and JUDGMENT_ORG_ID required")

    client = JudgmentSyncClient(JUDGMENT_API_URL, api_key, organization_id)
    project_id = resolve_project_id(client, project_name)
    if not project_id:
        raise typer.BadParameter(f"Project '{project_name}' not found")

    if not ctx.args:
        raise typer.BadParameter(
            "No command provided. Usage: judgeval load_otel_env PROJECT_NAME -- COMMAND"
        )

    env = os.environ.copy()
    env["OTEL_TRACES_EXPORTER"] = "otlp"
    env["OTEL_EXPORTER_OTLP_TRACES_PROTOCOL"] = "http/protobuf"
    env["OTEL_EXPORTER_OTLP_TRACES_ENDPOINT"] = url_for("/otel/v1/traces")
    env["OTEL_EXPORTER_OTLP_HEADERS"] = (
        f"Authorization=Bearer {api_key},X-Organization-Id={organization_id},X-Project-Id={project_id}"
    )

    result = subprocess.run(ctx.args, env=env)
    sys.exit(result.returncode)


@harbor_app.command("import")
def harbor_import(
    folder: Path = typer.Argument(
        help="A Harbor job folder, or any folder of trials",
        exists=True,
        file_okay=False,
    ),
    project_name: str = typer.Option(
        ..., "--project", help="The project to send to, created if it is new"
    ),
    benchmark: Optional[str] = typer.Option(
        None, help="For example terminal-bench@2.0. Defaults to the dataset's name"
    ),
    experiment: Optional[str] = typer.Option(
        None, help="Defaults to the folder's name"
    ),
    customer: Optional[str] = typer.Option(
        None, help="The customer the benchmark was run for"
    ),
    user: Optional[str] = typer.Option(None, help="Who ran it"),
    dry_run: bool = typer.Option(
        False, "--dry-run", help="Show what would be sent, and send nothing"
    ),
):
    """Send a folder of finished Harbor trials to Judgment as traces.

    Unfinished trials are skipped. Sending a folder again replaces the same
    traces. To send trials as they finish, run Harbor with `--plugin judgment`.
    """
    from judgeval_harbor._import import import_trials
    from judgeval_harbor._trials import run_labels
    from judgeval_harbor._upload import Uploader, UploadError

    labels = run_labels(benchmark, experiment or folder.resolve().name, customer, user)
    try:
        send = None if dry_run else Uploader(project_name).send
    except UploadError as error:
        raise typer.BadParameter(str(error))
    try:
        found, failed = import_trials(folder, labels, send)
    except UploadError as error:
        typer.echo(f"Error: stopped, as nothing can be sent: {error}", err=True)
        raise typer.Exit(1)
    if failed:
        typer.echo(f"Error: {failed} trials or folders were not sent", err=True)
        raise typer.Exit(1)
    if not found:
        typer.echo(f"Error: no Harbor trials in {folder}", err=True)
        raise typer.Exit(1)


@scorer_app.command()
def upload(
    entrypoint_path: str = typer.Argument(
        help="Path to the judge file: a function judge, or a class judge's entrypoint"
    ),
    project_name: str = typer.Option(..., "--project", "-p", help="Project name"),
    categories: list[str] = typer.Option(
        [],
        "--category",
        "-c",
        help="A label a new function judge can return; repeat for each (at least two)",
    ),
    requirements_file_path: str = typer.Option(
        None, "--requirements", "-r", help="Class judges only: requirements.txt"
    ),
    included_files_paths: list[str] = typer.Option(
        [],
        "--included-files",
        "-i",
        help="Class judges only: extra files or directories to bundle.",
    ),
    unique_name: str = typer.Option(
        None,
        "--name",
        "-n",
        help="Judge name (defaults to the file name for a function judge, the class name for a class judge)",
    ),
    bump_major: bool = typer.Option(
        False, "--bump-major", "-m", help="Bump major version"
    ),
    conversation: bool = typer.Option(
        False,
        "--conversation",
        help="A new function judge grades whole conversations instead of one "
        "trace. Needs conversations enabled for the organization; fixed once created.",
    ),
    api_key: str = typer.Option(None, envvar="JUDGMENT_API_KEY"),
    organization_id: str = typer.Option(None, envvar="JUDGMENT_ORG_ID"),
    yes: bool = typer.Option(False, "--yes", "-y", help="Skip confirmation"),
):
    """Upload a Code judge to Judgment."""
    from judgeval.judges.function_judge import is_function_judge, upload_function_judge
    from judgeval.cli.upload_judge import upload_judge

    scorer_path = Path(entrypoint_path)
    if not scorer_path.exists():
        raise typer.BadParameter(f"Code judge file not found: {entrypoint_path}")

    if not api_key or not organization_id:
        raise typer.BadParameter("JUDGMENT_API_KEY and JUDGMENT_ORG_ID required")

    source = scorer_path.read_text()
    try:
        function_judge = is_function_judge(source)
    except SyntaxError as e:
        raise typer.BadParameter(f"{entrypoint_path}:{e.lineno}: {e.msg}")
    if function_judge and (requirements_file_path or included_files_paths):
        raise typer.BadParameter(
            "A function judge is one file; --requirements and --included-files are for class judges"
        )
    if conversation and not function_judge:
        raise typer.BadParameter("--conversation is for function judges")

    client = JudgmentApiClient(JUDGMENT_API_URL, api_key, organization_id)
    project_id = resolve_project_id(client, project_name)
    if not project_id:
        raise typer.BadParameter(f"Project '{project_name}' not found")

    try:
        if function_judge:
            name = unique_name or scorer_path.stem
            if not yes:
                typer.confirm(
                    f"Upload function judge '{name}' to project '{project_name}'? "
                    "If it exists, a new production version is created.",
                    abort=True,
                )
            typer.echo(
                upload_function_judge(
                    client,
                    project_id,
                    name,
                    source,
                    categories,
                    bump_major,
                    conversation,
                )
            )
            return
        judgeval_logger.warning(
            "Class judges are deprecated. Rewrite this one as a function judge, "
            "`def judge(example)` in one file; run `judgeval scorer init` for an example."
        )
        result = upload_judge(
            client=client,
            project_id=project_id,
            entrypoint_path=entrypoint_path,
            included_files_paths=included_files_paths,
            requirements_file_path=requirements_file_path,
            unique_name=unique_name,
            bump_major=bump_major,
            project_name=project_name,
            yes=yes,
        )
        if not result:
            raise typer.Abort()
        typer.echo(f"Code judge uploaded successfully to project '{project_name}'!")
    except JudgmentAPIError as e:
        # The status and the API's message say what went wrong; a traceback
        # adds nothing.
        judgeval_logger.error(str(e))
        raise typer.Exit(1)
    except ValueError as e:
        judgeval_logger.error(str(e))
        raise typer.Exit(1)


_SAMPLE_TRACE = [
    {
        "span_id": "root",
        "parent_span_id": None,
        "span_name": "agent",
        "span_kind": "agent",
        "span_attributes": {},
        "duration": 1200000000,
    },
    {
        "span_id": "search",
        "parent_span_id": "root",
        "span_name": "search_flights",
        "span_kind": "tool",
        "span_attributes": {"judgment.output": "3 flights found"},
        "duration": 300000000,
    },
]


def _function_judge_template(passed: str, failed: str, test_command: str) -> str:
    return f'''def judge(example):
    """Passes when the agent called at least one tool.

    `example` holds the example's fields; a trace's spans are in
    example["trace"]["spans"]. Return a label, or a dict with "value" and
    optional "reason", "citations" and "metrics".

    Runs in Monty: plain Python, no third-party packages, no class
    inheritance, no `del`. Test it in Monty before uploading:
        {test_command}
    """
    tools = [s for s in example["trace"]["spans"] if s["span_kind"] == "tool"]
    if not tools:
        return {{"value": {json.dumps(failed)}, "reason": "The agent called no tools"}}
    return {{
        "value": {json.dumps(passed)},
        "reason": "The agent called " + tools[0]["span_name"],
        "citations": [{{"span_id": tools[0]["span_id"], "span_attribute": "span_name"}}],
        "metrics": {{"tool_calls": len(tools)}},
    }}
'''


@scorer_app.command()
def init(
    name: str = typer.Option(
        ..., "--name", "-n", help="Judge name, used for the file name"
    ),
    categories: list[str] = typer.Option(
        ["Pass", "Fail"],
        "--category",
        "-c",
        help="A label the judge returns; repeat for each. The first is the pass label.",
    ),
    init_path: str = typer.Option(
        ".", "--init-path", "-p", help="Directory to write the judge into"
    ),
    yes: bool = typer.Option(False, "--yes", "-y", help="Skip confirmation"),
):
    """Write a function judge and a sample trace to test it on."""
    if len(categories) < 2:
        raise typer.BadParameter("Give at least two categories")
    stem = re.sub(r"\W+", "_", re.sub(r"(?<!^)(?=[A-Z])", "_", name)).strip("_").lower()
    judge_path = Path(init_path, f"{stem}.py")
    trace_path = Path(init_path, f"{stem}_trace.json")
    for path in (judge_path, trace_path):
        if path.exists():
            raise typer.BadParameter(f"File already exists: {path}")

    category_flags = " ".join(f"-c {shlex.quote(c)}" for c in categories)
    test_command = f"judgeval scorer test {shlex.quote(str(judge_path))} --trace {shlex.quote(str(trace_path))} {category_flags}"
    if not yes:
        typer.confirm(
            f"Write a function judge to {judge_path.resolve()} and a sample trace to {trace_path.resolve()}?",
            abort=True,
        )
    judge_path.parent.mkdir(parents=True, exist_ok=True)
    judge_path.write_text(
        _function_judge_template(categories[0], categories[-1], test_command)
    )
    trace_path.write_text(json.dumps(_SAMPLE_TRACE, indent=2) + "\n")
    typer.echo(
        f"Wrote {judge_path} and {trace_path}. Test it in Monty:\n  {test_command}"
    )


@scorer_app.command()
def test(
    judge_path: Path = typer.Argument(
        exists=True, dir_okay=False, help="Function judge file defining judge(example)"
    ),
    trace_path: Path = typer.Option(
        None,
        "--trace",
        "-t",
        exists=True,
        dir_okay=False,
        help="Saved trace: a JSON list of spans, {'spans': [...]}, or NDJSON",
    ),
    conversation_path: Path = typer.Option(
        None,
        "--conversation",
        exists=True,
        dir_okay=False,
        help=(
            "Saved conversation: a JSON list of its calls and items, "
            "{'conversation': [...]}, or NDJSON"
        ),
    ),
    example_path: Path = typer.Option(
        None,
        "--example",
        "-e",
        exists=True,
        dir_okay=False,
        help="JSON object of example fields",
    ),
    output: Optional[OutputType] = typer.Option(
        None,
        "--output",
        "-o",
        help="Defaults to categorical when --category is given",
    ),
    categories: list[str] = typer.Option(
        [], "--category", "-c", help="A label the judge may return; repeat for each"
    ),
    llm_answers_path: Path = typer.Option(
        None,
        "--llm-answers",
        exists=True,
        dir_okay=False,
        help=(
            "Sample answers for the judge's llm() calls: a JSON list, in the "
            "order the judge makes them. Models run only on Judgment"
        ),
    ),
):
    """Run a function judge in Monty, as Judgment does, and check its result."""
    from judgeval.judges.function_judge import (
        JudgeFailed,
        check_result,
        load_rows,
        run_judge,
        source_problems,
    )

    output = output or ("categorical" if categories else None)
    if output is None:
        raise typer.BadParameter("Give --output, or --category for a categorical judge")
    if output == "categorical" and len(categories) < 2:
        raise typer.BadParameter("A categorical judge needs at least two --category")
    if trace_path and conversation_path:
        raise typer.BadParameter("A judge scores a trace or a conversation, not both")
    if trace_path is None and conversation_path is None and example_path is None:
        raise typer.BadParameter("Give --trace or --conversation, --example, or both")

    source = judge_path.read_text()
    try:
        example = json.loads(example_path.read_text()) if example_path else {}
        # The shapes Judgment passes: example["trace"]["spans"] or
        # example["conversation"].
        if trace_path:
            example["trace"] = {"spans": load_rows(trace_path, "spans")}
        if conversation_path:
            example["conversation"] = load_rows(conversation_path, "conversation")
        problems = source_problems(source)
        if problems:
            typer.echo(
                f"Judgment would reject this judge at upload:\n{problems}", err=True
            )
            raise typer.Exit(1)
        llm_answers = (
            json.loads(llm_answers_path.read_text()) if llm_answers_path else []
        )
        if not isinstance(llm_answers, list):
            raise ValueError(f"{llm_answers_path} must hold a JSON list")
        result = check_result(
            run_judge(source, example, llm_answers), output, categories
        )
    except (JudgeFailed, RuntimeError, ValueError) as e:
        typer.echo(str(e), err=True)
        raise typer.Exit(1)
    typer.echo(json.dumps(result, indent=2))


@app.command()
def version():
    """Show Judgeval CLI version."""
    typer.echo(f"Judgeval CLI v{get_version()}")


if __name__ == "__main__":
    app()
