"""The ``judgeval test`` commands: run test suites against the agent in this folder.

An agent keeps what Judgment runs in a ``.judgment/`` folder at its root:

    .judgment/
      judgment.json   # {"project": "...", "suites": ["<test suite ID or name>"]}
      run.py          # def run(case, environment): run the agent on one case

``judgeval test run`` plays every suite in ``judgment.json``, or the ones named
with ``--suite``, and fails when a case fails. For anything this does not
cover, call ``client.test_runs.run`` from your own script.
"""

from __future__ import annotations

import json
import os
import re
import runpy
import sys
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple, cast

from judgeval.testing import CaseResult, RunCase

CONFIG_DIR = ".judgment"

RUN_TEMPLATE = '''"""How Judgment's test suites run this agent. `judgeval test run` calls run() once per case."""

# Your agent's entry point, already traced with judgeval.
from my_agent import run_agent


def run(case, environment):
    """Run the agent on one case.

    `case["input"]` is what the case sends the agent. `environment` is the
    definition of the test environment the case names, or None: load its
    `seed` and answer tool calls with judgeval.testing.canned_tool_result.
    """
    run_agent(case["input"])
'''


def init(root: Path, project: str, suites: List[str]) -> List[Path]:
    """Write the ``.judgment/`` folder's two files. Refuses to replace either."""
    folder = root / CONFIG_DIR
    files = {
        folder / "judgment.json": json.dumps(
            {"project": project, "suites": suites}, indent=2
        )
        + "\n",
        folder / "run.py": RUN_TEMPLATE,
    }
    if existing := [str(path) for path in files if path.exists()]:
        raise FileExistsError(f"Already exists: {', '.join(existing)}")
    folder.mkdir(exist_ok=True)
    for path, text in files.items():
        path.write_text(text)
    return list(files)


def load_run(root: Path) -> RunCase:
    """The ``run`` function from ``.judgment/run.py``, imported with ``root`` on the path."""
    # The agent is imported relative to its root, the folder the command runs in.
    sys.path.insert(0, str(root))
    module = runpy.run_path(str(root / CONFIG_DIR / "run.py"))
    if not callable(run_case := module.get("run")):
        raise ValueError(f"{CONFIG_DIR}/run.py must define run(case, environment)")
    return cast(RunCase, run_case)


def ci_metadata() -> Dict[str, Any]:
    """Where a GitHub Actions job came from, under the keys the run page links from."""
    if not (repo := os.getenv("GITHUB_REPOSITORY")):
        return {}
    event_path = os.getenv("GITHUB_EVENT_PATH")
    event = json.loads(Path(event_path).read_text()) if event_path else {}
    pull = event.get("pull_request", {})
    meta = {
        "repo": repo,
        "sha": os.getenv("GITHUB_SHA"),
        "job_url": f"{os.environ['GITHUB_SERVER_URL']}/{repo}/actions/runs/{os.environ['GITHUB_RUN_ID']}",
        "pr": pull.get("number"),
        "pr_url": pull.get("html_url"),
    }
    return {key: value for key, value in meta.items() if value}


def _pages(fetch: Any, key: str, **params: Any) -> Iterator[Dict[str, Any]]:
    offset: Optional[int] = 0
    while offset is not None:
        page = fetch(**params, offset=offset)
        yield from page[key]
        offset = page["next_offset"]


def resolve_suites(client: Any, wanted: List[str]) -> Dict[str, str]:
    """Map each wanted test suite, given by ID or exact name, to ``{ID: name}``."""
    suites = list(_pages(client.test_suites.list, "test_suites"))
    found: Dict[str, str] = {}
    for want in wanted:
        matches = [s for s in suites if want in (s["test_suite_id"], s["name"])]
        if len(matches) != 1:
            raise ValueError(
                f"{len(matches)} test suites match {want!r} in this project; "
                "name one by its ID"
            )
        found[matches[0]["test_suite_id"]] = matches[0]["name"]
    return found


def run_url(client: Any, suite_id: str, run_id: str) -> Optional[str]:
    """The run's page in the Judgment app, or None when the app's address is unknown."""
    api = client._internal_client.base_url
    # ponytail: the app's host is the API's with "api." swapped for "app.";
    # take the address from the server once the start-run response returns it.
    app, swapped = re.subn(r"\bapi\.", "app.", api, count=1)
    if not swapped:
        return None
    return (
        f"{app.rstrip('/')}/org/{client._organization_id}/project/{client._project_id}"
        f"/offline-tests/{suite_id}/runs/{run_id}"
    )


def report(
    name: str, results: List[CaseResult], case_names: Dict[str, str], links: str
) -> str:
    """One suite's result as Markdown: the pass count, then each failed check."""
    failed = [result for result in results if not result["passed"]]
    lines = [f"### {name}: {len(results) - len(failed)}/{len(results)} passed{links}"]
    for result in failed:
        lines.append(f"- **{case_names.get(result['case_id'], result['case_id'])}**")
        for check in result["checks"]:
            if not check["passed"]:
                got = check["error_message"] or check["judge_output"]
                lines.append(f"  - expected `{check['expected']}`, got `{got}`")
    return "\n".join(lines)


def run_suite(
    client: Any,
    suite_id: str,
    name: str,
    run_case: RunCase,
    retry_failures: bool,
    **start: Any,
) -> Tuple[str, int]:
    """Run one suite. Returns its report and how many cases failed."""

    def link(label: str, run_id: str) -> str:
        url = run_url(client, suite_id, run_id)
        return f"[{label}]({url})" if url else f"{label} `{run_id}`"

    finished = client.test_runs.run(suite_id, run_case, **start)
    results, links = finished["results"], [link("run", finished["run_id"])]
    if retry_failures and any(not result["passed"] for result in results):
        # The agent and the judges are both models, so one retry of the failed
        # cases separates a flaky case from a real failure.
        retry = client.test_runs.run(
            suite_id,
            run_case,
            **start,
            case_filter={"kind": "last_failures", "run_id": finished["run_id"]},
        )
        links.append(link("retry of failed cases", retry["run_id"]))
        retried = {result["case_id"]: result for result in retry["results"]}
        results = [retried.get(result["case_id"], result) for result in results]

    failures = sum(not result["passed"] for result in results)
    case_names = (
        {
            case["case_id"]: case["name"]
            for case in _pages(
                client.test_suites.list_cases, "cases", test_suite_id=suite_id
            )
            if case.get("name")
        }
        if failures
        else {}
    )
    return report(name, results, case_names, f" ({', '.join(links)})"), failures


def run_suites(
    root: Path, suites: List[str], candidate: Optional[str], retry_failures: bool
) -> int:
    """Run the named suites, or every suite in ``judgment.json``. Returns how many cases failed."""
    from judgeval import Judgeval, Tracer
    from judgeval.trace.base_tracer import BaseTracer

    config = json.loads((root / CONFIG_DIR / "judgment.json").read_text())
    project = config["project"]
    run_case = load_run(root)
    # An agent that sets up its own tracer on import keeps it. Otherwise test
    # traces go to a development environment, apart from production traffic.
    if BaseTracer._get_proxy_provider().get_active_tracer() is None:
        Tracer.init(project_name=project, environment="development")

    client = Judgeval(project_name=project)
    in_ci = bool(os.getenv("CI"))
    reports, failures = [], 0
    for suite_id, name in resolve_suites(client, suites or config["suites"]).items():
        suite_report, failed = run_suite(
            client,
            suite_id,
            name,
            run_case,
            retry_failures,
            candidate=candidate or os.getenv("GITHUB_SHA"),
            candidate_meta=ci_metadata(),
            trigger="ci" if in_ci else "manual",
        )
        reports.append(suite_report)
        failures += failed

    text = "\n\n".join(reports)
    print(text)
    if summary_path := os.getenv("GITHUB_STEP_SUMMARY"):
        with open(summary_path, "a") as summary:
            summary.write(text + "\n")
    return failures
