"""``judgeval test run --harbor``: play each case in its own container, with Harbor.

Harbor (https://harborframework.com) runs a folder of tasks, each in a fresh
container, and scores each with a verifier. Here every test case becomes a
task. The container is the agent's own image, built from the ``Dockerfile`` at
its root. Harbor's ``oracle`` agent runs the task's ``solve.sh``, which plays
the case with ``judgeval test play``; the verifier waits for the case's score
with ``judgeval test result`` and writes it as Harbor's reward.

Harbor and Docker are only needed on the machine that runs this, and the
image only needs judgeval installed. Credentials reach the containers as
environment variables, named in each ``task.toml`` but never written to it.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, List, Optional, Sequence

from dotenv import dotenv_values, load_dotenv

from judgeval.testing._runner import (
    CONFIG_DIR,
    Played,
    RunnerError,
    _emit,
    _link,
    _run_options,
    _wanted_suites,
    hand_over,
    report_suite,
    retry_failed,
    select_suites,
)

if TYPE_CHECKING:
    from judgeval import Judgeval

#: The variables every container needs to reach Judgment. Those in the
#: agent's ``.env`` are passed on too.
JUDGMENT_VARIABLES = ["JUDGMENT_API_KEY", "JUDGMENT_ORG_ID", "JUDGMENT_API_URL"]

#: Seconds the verifier may wait for a score: ``judgeval test result``'s own
#: 900-second wait, plus time to start.
VERIFIER_TIMEOUT_SECONDS = 960

# Run from the image's WORKDIR, the agent's root. A uv or venv install puts
# judgeval in .venv/bin; anything else puts it on the PATH.
_JUDGEVAL = 'PATH="$PWD/.venv/bin:$PATH" judgeval'

SOLVE_SH = f"""#!/bin/bash
{_JUDGEVAL} test play /solution/case.json
"""

# `judgeval test result` exits 0 for a pass and 1 for a fail. On any other
# exit no reward is written, and Harbor reports the trial as an error.
TEST_SH = f"""#!/bin/bash
{_JUDGEVAL} test result /tests/case.json
code=$?
[ $code -le 1 ] && echo $((1 - code)) > /logs/verifier/reward.txt
exit 0
"""


def harbor_command() -> List[str]:
    """How to start Harbor: installed, or else fetched by uv."""
    if shutil.which("harbor"):
        return ["harbor"]
    if shutil.which("uvx"):
        return ["uvx", "--from", "harbor", "harbor"]
    raise RunnerError(
        "--harbor needs Harbor: `uv tool install harbor`, or install uv so it can fetch it."
    )


def task_toml(case_id: str, image: str, variables: List[str]) -> str:
    # ${NAME:-} is read from the environment Harbor runs in.
    passed_on = "\n".join(f'{name} = "${{{name}:-}}"' for name in variables)
    return f"""schema_version = "1.4"

[task]
name = "judgment/{case_id}"

[environment]
docker_image = "{image}"

[environment.env]
{passed_on}

[verifier]
timeout_sec = {VERIFIER_TIMEOUT_SECONDS}
"""


def write_task(tasks: Path, case_file: Path, image: str, variables: List[str]) -> None:
    """One Harbor task for the case in ``case_file``."""
    case = json.loads(case_file.read_text(encoding="utf-8"))["case"]
    task = tasks / case["case_id"]
    for folder, script in (("solution", SOLVE_SH), ("tests", TEST_SH)):
        (task / folder).mkdir(parents=True)
        shutil.copy(case_file, task / folder / "case.json")
        (
            task / folder / ("solve.sh" if folder == "solution" else "test.sh")
        ).write_text(script, encoding="utf-8")
    (task / "instruction.md").write_text(json.dumps(case["input"]), encoding="utf-8")
    (task / "task.toml").write_text(
        task_toml(case["case_id"], image, variables), encoding="utf-8"
    )


def build_image(root: Path, project: str) -> str:
    """Build the agent's image from the ``Dockerfile`` at its root. Returns its name."""
    if not (root / "Dockerfile").is_file():
        raise RunnerError(
            f"--harbor needs a Dockerfile in {root} whose WORKDIR is the agent's root "
            "and that installs judgeval."
        )
    if not shutil.which("docker"):
        raise RunnerError("--harbor needs Docker to build the agent's image.")
    image = "judgment-test-" + re.sub(r"[^a-z0-9]+", "-", project.lower()).strip("-")
    subprocess.run(["docker", "build", "-q", "-t", image, str(root)], check=True)
    return image


def play_run(
    client: Judgeval,
    harbor_run: List[str],
    tasks: Path,
    image: str,
    variables: List[str],
    suite_id: str,
    name: str,
    **run_options: Any,
) -> Optional[Played]:
    """Start a run of one suite and play each case in its own container.

    ``harbor_run`` is the Harbor command that runs the tasks in ``tasks``.
    Returns ``None`` when the run has no cases.
    """
    cases = tasks.parent / "cases"
    for folder in (cases, tasks):
        shutil.rmtree(folder, ignore_errors=True)
    print(hand_over(client, suite_id, name, cases, **run_options), flush=True)
    case_files = sorted(cases.glob("*.json"))
    if not case_files:
        return None
    for case_file in case_files:
        write_task(tasks, case_file, image, variables)
    subprocess.run(harbor_run, check=False)
    run_id = json.loads(case_files[0].read_text(encoding="utf-8"))["run_id"]
    results = client.test_runs.results(run_id)["results"]
    if unscored := sum(result["scored_at"] is None for result in results):
        raise RunnerError(
            f"{name}: {unscored} of {len(results)} cases were not scored. "
            f"Harbor's job log under {CONFIG_DIR}/harbor/jobs says why."
        )
    return run_id, results


def run_suites(
    root: Path,
    suites: List[str],
    candidate: Optional[str],
    retry_failures: bool,
    concurrency: int,
    cases: Sequence[str] = (),
    limit: Optional[int] = None,
    baseline: Optional[str] = None,
    compose: Sequence[Path] = (),
) -> int:
    """Run the named suites, or every suite in ``judgment.json``, one container per case.

    ``cases`` and ``limit`` play only some of each suite's cases, as they do
    without Harbor. Each file in ``compose`` is a Docker Compose overlay for
    every container, whose service is ``main``: for example
    ``network_mode: host``, so the agent reaches services on the host. Compose
    resolves relative paths inside an overlay, such as an ``env_file``,
    against each task's own folder, so give such paths absolutely. Returns
    how many cases failed.
    """
    from judgeval import Judgeval

    project, wanted = _wanted_suites(root, suites)
    harbor = harbor_command()
    client = Judgeval(project_name=project)
    selected = select_suites(client, wanted, cases, limit)
    image = build_image(root, project)
    env_file = root / ".env"
    # Harbor reads each value from this process's environment. Only set values
    # are passed on: an empty JUDGMENT_API_URL would replace the default one.
    load_dotenv(env_file)
    variables = sorted(
        name
        for name in set(JUDGMENT_VARIABLES) | set(dotenv_values(env_file))
        if os.environ.get(name)
    )
    work = root / CONFIG_DIR / "harbor"
    work.mkdir(parents=True, exist_ok=True)
    (work / ".gitignore").write_text("*\n", encoding="utf-8")
    tasks = work / "tasks"
    harbor_run = (
        harbor
        + ["run", "--yes", "--agent", "oracle", "--path", str(tasks)]
        + ["--jobs-dir", str(work / "jobs"), "--n-concurrent", str(concurrency)]
        + [arg for path in compose for arg in ("--extra-docker-compose", str(path))]
    )
    play = partial(play_run, client, harbor_run, tasks, image, variables)
    run_options = _run_options(candidate, baseline)

    failures = 0
    for suite_id, name, case_filter in selected:
        played = play(suite_id, name, **run_options, case_filter=case_filter)
        if played is None:
            continue
        run_id, results = played
        links = [_link(client, suite_id, "run", run_id)]
        if retry_failures:
            results = retry_failed(
                client,
                suite_id,
                results,
                links,
                lambda case_filter: play(
                    suite_id,
                    f"{name}, retry of failed cases",
                    **run_options,
                    case_filter=case_filter,
                ),
            )
        compared = run_id if baseline else None
        markdown, text, failed = report_suite(
            client, suite_id, name, results, links, compared
        )
        _emit(markdown, text)
        failures += failed
    return failures
