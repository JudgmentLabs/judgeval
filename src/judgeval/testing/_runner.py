"""The ``judgeval test`` commands: run test suites against the agent in this folder.

An agent keeps what Judgment runs in a ``.judgment/`` folder at its root:

    .judgment/
      judgment.json   # {"project": "...", "suites": ["<test suite ID or name>"]}
      run.py          # def run(case, environment): run the agent on one case

``judgeval test run`` plays every suite in ``judgment.json``, or the ones named
with ``--suite``, and fails when a case fails. ``--case`` and ``--limit`` play
only some of each suite's cases. For anything this does not cover, call
``client.test_runs.run`` from your own script.

To play each case in a process of its own, such as a container, hand the cases
over as files. ``judgeval test start --out DIR`` starts the runs and writes one
file per case. Where a file is delivered, ``judgeval test play FILE`` runs the
agent on its case and ``judgeval test result FILE`` waits for the score.
"""

from __future__ import annotations

import json
import os
import re
import runpy
import sys
import textwrap
import time
from contextlib import contextmanager
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Dict,
    Iterator,
    List,
    Optional,
    Sequence,
    TextIO,
    Tuple,
    TypedDict,
    cast,
)

from judgeval.testing import (
    _POLL_SECONDS,
    CaseResult,
    EnvironmentDefinition,
    RunCase,
    RunStage,
    StartedCase,
    comparison_report,
    comparison_summary,
    play_case,
)

if TYPE_CHECKING:
    from judgeval import Judgeval

CONFIG_DIR = ".judgment"

RUN_TEMPLATE = '''"""How Judgment's test suites run this agent.

`judgeval test run` calls run() below once per test case, and Judgment grades
the trace each call produces.
"""

# Your agent's entry point, already traced with judgeval. Import it from the
# agent's root folder: files next to this one are not importable.
from my_agent import run_agent


def run(case, environment):
    """Run the agent on one case. May be async.

    `case` is the test case: `case["input"]` is what it sends the agent and
    `case["case_id"]` identifies it.

    `environment` is the definition of the test environment the case names in
    its `metadata.environment`, as `{"seed": ..., "tools": ...}` with either
    key optional, or None when it names none.
    `judgeval.testing.current_environment()` returns this same dict anywhere
    inside this call: that is how tool functions marked
    @judgeval.testing.mockable find their canned results under "tools".

    Cases run several at a time, each in its own thread, so keep per-case
    state out of module globals, or pass --concurrency 1.
    """
    # Put the data this case expects in place before the agent runs, e.g.:
    # if environment and "seed" in environment:
    #     my_database.load(environment["seed"])
    return run_agent(case["input"])
'''


class RunnerError(Exception):
    """Something the person running the command can fix; shown without a traceback."""


def refuse_existing(root: Path) -> None:
    """Raise if ``init`` would replace a file, before anything is asked or created."""
    folder = root / CONFIG_DIR
    paths = [folder / "judgment.json", folder / "run.py"]
    if existing := [str(path) for path in paths if path.exists()]:
        raise FileExistsError(f"Already exists: {', '.join(existing)}")


def init(root: Path, project: str, suites: List[str]) -> List[Path]:
    """Write the ``.judgment/`` folder's two files. Refuses to replace either."""
    refuse_existing(root)
    folder = root / CONFIG_DIR
    files = {
        folder / "judgment.json": json.dumps(
            {"project": project, "suites": suites}, indent=2
        )
        + "\n",
        folder / "run.py": RUN_TEMPLATE,
    }
    folder.mkdir(exist_ok=True)
    for path, text in files.items():
        path.write_text(text, encoding="utf-8")
    return list(files)


def load_config(root: Path) -> Tuple[str, List[str]]:
    """The project name and the default test suites from ``.judgment/judgment.json``."""
    path = root / CONFIG_DIR / "judgment.json"
    if not path.is_file():
        raise RunnerError(
            f"No {CONFIG_DIR}/judgment.json in {root}. Run `judgeval test init` here first."
        )
    try:
        config = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise RunnerError(f"{path} is not valid JSON: {error}") from error
    project = config.get("project") if isinstance(config, dict) else None
    suites = config.get("suites", []) if isinstance(config, dict) else None
    if not isinstance(project, str) or not project:
        raise RunnerError(f'{path} needs "project": your Judgment project\'s name.')
    if not isinstance(suites, list) or not all(isinstance(s, str) for s in suites):
        raise RunnerError(
            f'{path}: "suites" must be a list of test suite IDs or names.'
        )
    return project, suites


def load_run(root: Path) -> RunCase:
    """The ``run`` function from ``.judgment/run.py``, imported with ``root`` on the path."""
    path = root / CONFIG_DIR / "run.py"
    if not path.is_file():
        raise RunnerError(
            f"No {CONFIG_DIR}/run.py in {root}. Run `judgeval test init` here first."
        )
    # The agent is imported relative to its root, the folder the command runs in.
    sys.path.insert(0, str(root))
    module = runpy.run_path(str(path))
    if not callable(run_case := module.get("run")):
        raise RunnerError(f"{path} must define run(case, environment).")
    return cast(RunCase, run_case)


def ci_metadata() -> Dict[str, Any]:
    """Where a GitHub Actions job came from: the keys the run page links from, and the commit."""
    if os.getenv("GITHUB_ACTIONS") != "true":
        return {}
    repo = os.environ["GITHUB_REPOSITORY"]
    event = json.loads(
        Path(os.environ["GITHUB_EVENT_PATH"]).read_text(encoding="utf-8")
    )
    pull = event.get("pull_request") or {}
    meta = {
        "repo": repo,
        # On a pull request GITHUB_SHA is a temporary merge commit, not the branch's head.
        "sha": pull.get("head", {}).get("sha") or os.environ["GITHUB_SHA"],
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


def resolve_suites(client: Judgeval, wanted: List[str]) -> Dict[str, str]:
    """Map each wanted test suite, given by ID or exact name, to ``{ID: name}``."""
    names = {
        suite["test_suite_id"]: suite["name"]
        for suite in _pages(client.test_suites.list, "test_suites")
    }
    ids = {name: suite_id for suite_id, name in names.items()}
    found: Dict[str, str] = {}
    for want in wanted:
        suite_id = want if want in names else ids.get(want)
        if suite_id is None:
            raise RunnerError(
                f"No test suite with the name or ID {want!r} in this project."
            )
        found[suite_id] = names[suite_id]
    return found


def _case_id(cases: List[Dict[str, Any]], want: str, suite_name: str) -> str:
    """The ID of the one case that ``want`` is the ID or exact name of."""
    if any(case["case_id"] == want for case in cases):
        return want
    matches: List[str] = [case["case_id"] for case in cases if case.get("name") == want]
    if not matches:
        raise RunnerError(
            f"No case with the name or ID {want!r} in the test suite {suite_name!r}."
        )
    if len(matches) > 1:
        raise RunnerError(
            f"{len(matches)} cases are named {want!r} in the test suite {suite_name!r}. "
            f"Pass one by its ID: {', '.join(matches)}."
        )
    return matches[0]


def select_cases(
    client: Judgeval,
    suite_id: str,
    suite_name: str,
    wanted_cases: Sequence[str],
    limit: Optional[int],
) -> Optional[Dict[str, Any]]:
    """The ``case_filter`` for the cases ``--case`` and ``--limit`` pick, or None for every case.

    The wanted cases, each given by ID or exact name, in the suite's order;
    then the first ``limit`` of them.
    """
    if not wanted_cases and limit is None:
        return None
    cases = list(_pages(client.test_suites.list_cases, "cases", test_suite_id=suite_id))
    ids = [case["case_id"] for case in cases]
    if wanted_cases:
        chosen = {_case_id(cases, want, suite_name) for want in wanted_cases}
        ids = [case_id for case_id in ids if case_id in chosen]
    # An empty suite has nothing to pick from, and no filter plays nothing too.
    return {"kind": "case_ids", "case_ids": ids[:limit]} if ids else None


def select_suites(
    client: Judgeval,
    wanted_suites: List[str],
    wanted_cases: Sequence[str],
    limit: Optional[int],
) -> List[Tuple[str, str, Optional[Dict[str, Any]]]]:
    """Each wanted suite's ID, name and ``case_filter``.

    Every suite is checked before any is played, so a mistyped case spends nothing.
    """
    return [
        (
            suite_id,
            suite_name,
            select_cases(client, suite_id, suite_name, wanted_cases, limit),
        )
        for suite_id, suite_name in resolve_suites(client, wanted_suites).items()
    ]


def run_url(client: Judgeval, suite_id: str, run_id: str) -> Optional[str]:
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


#: A link's label, and the run's page or, when the app's address is unknown, its ID.
Link = Tuple[str, str]


def _link(client: Judgeval, suite_id: str, label: str, run_id: str) -> Link:
    return label, run_url(client, suite_id, run_id) or run_id


def _failed_checks(
    results: List[CaseResult], case_names: Dict[str, str]
) -> Iterator[Tuple[str, List[Tuple[str, str]]]]:
    """Each failed case's name with, per failed check, what was expected and the judge's reason."""
    for result in results:
        if result["passed"] is not False:
            continue
        checks = []
        for check in result["checks"]:
            if check["passed"] is False:
                judge = check.get("judge_name") or check["judge_id"]
                got = check["error_message"] or check["judge_output"]
                wanted = (
                    f"{check['op']} `{check['expected']}`"
                    if check["op"]
                    else "a result"
                )
                checks.append(
                    (
                        f"{judge}: expected {wanted}, got `{got}`",
                        check.get("reason") or "",
                    )
                )
        yield case_names.get(result["case_id"], result["case_id"]), checks


def report(
    name: str, results: List[CaseResult], case_names: Dict[str, str], links: List[Link]
) -> str:
    """One suite's result as Markdown: the pass count, then each failed check."""
    # A case with no pass condition has passed None: it neither passed nor failed.
    passed = sum(result["passed"] is True for result in results)
    linked = ", ".join(
        f"[{label}]({target})" if "://" in target else f"{label} `{target}`"
        for label, target in links
    )
    lines = [f"### {name}: {passed}/{len(results)} passed ({linked})"]
    for case, checks in _failed_checks(results, case_names):
        lines.append(f"- **{case}**")
        for expected, reason in checks:
            lines.append(f"  - {expected}")
            if reason:
                lines.append(f"    - {reason}")
    return "\n".join(lines)


def summary(
    name: str, results: List[CaseResult], case_names: Dict[str, str], links: List[Link]
) -> str:
    """One suite's result as plain text for a terminal or a CI log."""
    passed = sum(result["passed"] is True for result in results)
    failed = sum(result["passed"] is False for result in results)
    counts = f"{passed} passed, {failed} failed"
    if unchecked := len(results) - passed - failed:
        counts += f", {unchecked} with no pass condition"
    lines = [f"{name}: {counts}, {len(results)} total"]
    for case, checks in _failed_checks(results, case_names):
        lines.append(f"  FAILED {case}")
        for expected, reason in checks:
            lines.append(f"    {expected.replace('`', '')}")
            if reason:
                lines.append(f"      {reason}")
    lines += [f"  {label.capitalize()}: {target}" for label, target in links]
    return "\n".join(lines)


@contextmanager
def progress(
    name: str, stream: Optional[TextIO] = None
) -> Iterator[Callable[[RunStage, int, int], None]]:
    """Show a suite's progress on stderr as its cases are run and scored.

    On a terminal one line is rewritten in place and cleared at the end, where
    the summary takes over. Anywhere else each change is its own plain line.
    """
    stream = stream or sys.stderr
    live = stream.isatty()
    last = ""

    def show(stage: RunStage, done: int, total: int) -> None:
        nonlocal last
        line = f"{name}: {done}/{total} cases {stage}"
        if line == last:
            return
        last = line
        stream.write(f"\r\033[K{line}" if live else f"{line}\n")
        stream.flush()

    try:
        yield show
    finally:
        if live and last:
            stream.write("\r\033[K")
            stream.flush()


#: A played run: its ID and its results.
Played = Tuple[str, List[CaseResult]]


def retry_failed(
    client: Judgeval,
    suite_id: str,
    results: List[CaseResult],
    links: List[Link],
    play_retry: Callable[[Dict[str, Any]], Optional[Played]],
) -> List[CaseResult]:
    """Play the failed cases once more, with ``play_retry(case_filter)``.

    Returns the results with each retried case's result replaced, and adds the
    retry's link to ``links``.
    """
    failed_ids = [r["case_id"] for r in results if r["passed"] is False]
    if not failed_ids:
        return results
    # The agent and the judges are both models, so one retry of the failed
    # cases separates a flaky case from a real failure. Only cases that
    # failed: the server's last_failures also matches cases with no checks.
    retry = play_retry({"kind": "case_ids", "case_ids": failed_ids})
    if retry is None:
        return results
    retry_id, retry_results = retry
    links.append(_link(client, suite_id, "retry of failed cases", retry_id))
    retried = {result["case_id"]: result for result in retry_results}
    return [retried.get(result["case_id"], result) for result in results]


def report_suite(
    client: Judgeval,
    suite_id: str,
    name: str,
    results: List[CaseResult],
    links: List[Link],
    compared_run_id: Optional[str] = None,
) -> Tuple[str, str, int]:
    """Returns a suite's Markdown report, its plain summary and how many cases failed.

    With ``compared_run_id``, the report also compares that run with the
    baseline it started with.
    """
    failures = sum(result["passed"] is False for result in results)
    comparison = None
    if compared_run_id is not None:
        baseline_id = client.test_runs.get(compared_run_id)["baseline_run_id"]
        if baseline_id is not None:
            comparison = client.test_runs.compare(compared_run_id)
    changed = comparison and (
        comparison["newly_failing"] or comparison["newly_passing"]
    )
    case_names = (
        {
            case["case_id"]: case["name"]
            for case in _pages(
                client.test_suites.list_cases, "cases", test_suite_id=suite_id
            )
            if case.get("name")
        }
        if failures or changed
        else {}
    )
    markdown = report(name, results, case_names, links)
    text = summary(name, results, case_names, links)
    if comparison is not None:
        baseline_url = run_url(client, suite_id, comparison["baseline_run_id"])
        markdown += "\n\n" + comparison_report(comparison, baseline_url, case_names)
        compared = comparison_summary(comparison, baseline_url, case_names)
        text += "\n" + textwrap.indent(compared, "  ")
    elif compared_run_id is not None:
        markdown += "\n\nNo baseline run to compare with yet."
        text += "\n  No baseline run to compare with yet."
    return markdown, text, failures


def run_suite(
    client: Judgeval,
    suite_id: str,
    name: str,
    run_case: RunCase,
    retry_failures: bool,
    case_filter: Optional[Dict[str, Any]] = None,
    **run_options: Any,
) -> Tuple[str, str, int]:
    """Run one suite, or the cases ``case_filter`` picks.

    Returns its Markdown report, its plain summary and how many cases failed.
    """

    def play(name: str, case_filter: Optional[Dict[str, Any]]) -> Played:
        with progress(name) as show:
            finished = client.test_runs.run(
                suite_id,
                run_case,
                **run_options,
                case_filter=case_filter,
                on_progress=show,
            )
        return finished["run_id"], finished["results"]

    run_id, results = play(name, case_filter)
    links = [_link(client, suite_id, "run", run_id)]
    if retry_failures:
        results = retry_failed(
            client,
            suite_id,
            results,
            links,
            lambda failed: play(f"{name}, retry of failed cases", failed),
        )
    # The retry runs only the failed cases, so the first run is the one to compare.
    compared = run_id if run_options.get("baseline") else None
    return report_suite(client, suite_id, name, results, links, compared)


def _emit(markdown: str, text: str) -> None:
    """Print a suite's summary and add its report to the GitHub Actions job summary."""
    print(text, end="\n\n", flush=True)
    if summary_path := os.getenv("GITHUB_STEP_SUMMARY"):
        with open(summary_path, "a", encoding="utf-8") as step_summary:
            step_summary.write(markdown + "\n\n")


def _wanted_suites(root: Path, suites: List[str]) -> Tuple[str, List[str]]:
    """The project name, and the suites named or else the ones in ``judgment.json``."""
    project, configured = load_config(root)
    wanted = suites or configured
    if not wanted:
        raise RunnerError(
            f'No test suites to run: list them under "suites" in {CONFIG_DIR}/judgment.json '
            "or pass --suite."
        )
    return project, wanted


def _load_traced_run(root: Path, project: str) -> RunCase:
    """``.judgment/run.py``'s ``run``, with a tracer active for the traces it produces."""
    from judgeval import Tracer
    from judgeval.trace.judgment_tracer_provider import JudgmentTracerProvider

    run_case = load_run(root)
    # An agent that sets up its own tracer on import keeps it. Otherwise test
    # traces go to a development environment, apart from production traffic.
    if JudgmentTracerProvider.get_instance().get_active_tracer() is None:
        Tracer.init(project_name=project, environment="development")
    return run_case


def _run_options(
    candidate: Optional[str], baseline: Optional[str] = None
) -> Dict[str, Any]:
    """What a run records about what is being tested, what started it and what to compare it with."""
    meta = ci_metadata()
    return {
        "candidate": candidate or meta.get("sha"),
        "candidate_meta": meta,
        "trigger": "ci" if os.getenv("CI", "").lower() in ("true", "1") else "manual",
        **({"baseline": {"candidate_prefix": baseline}} if baseline else {}),
    }


def run_suites(
    root: Path,
    suites: List[str],
    candidate: Optional[str],
    retry_failures: bool,
    concurrency: int,
    cases: Sequence[str] = (),
    limit: Optional[int] = None,
    baseline: Optional[str] = None,
) -> int:
    """Run the named suites, or every suite in ``judgment.json``. Returns how many cases failed.

    ``cases`` and ``limit`` play only some of each suite's cases: see ``select_cases``.
    ``baseline`` compares each run with the newest run whose candidate starts with it.
    """
    from judgeval import Judgeval

    project, wanted = _wanted_suites(root, suites)
    run_case = _load_traced_run(root, project)
    client = Judgeval(project_name=project)
    run_options = {**_run_options(candidate, baseline), "max_concurrency": concurrency}
    failures = 0
    for suite_id, name, case_filter in select_suites(client, wanted, cases, limit):
        # Reported as each suite finishes, so a later suite's error loses nothing.
        markdown, text, failed = run_suite(
            client, suite_id, name, run_case, retry_failures, case_filter, **run_options
        )
        _emit(markdown, text)
        failures += failed
    return failures


class HandedOverCase(TypedDict):
    """One case of a started run, as the file another process plays it from."""

    run_id: str
    case: StartedCase
    #: The definition of the test environment the case names, or ``None``.
    environment: Optional[EnvironmentDefinition]


def hand_over(
    client: Judgeval, suite_id: str, name: str, out: Path, **run_options: Any
) -> str:
    """Start a run of one suite and write ``<case ID>.json`` per case into ``out``.

    Returns a line saying how many cases were written and where the run is.
    """
    run = client.test_runs.start(suite_id, **run_options)
    environments = run.get("environments", {})
    out.mkdir(parents=True, exist_ok=True)
    for case in run["cases"]:
        name_and_version = case.get("environment")
        handed_over: HandedOverCase = {
            "run_id": run["run_id"],
            "case": case,
            "environment": environments[name_and_version]["definition"]
            if name_and_version
            else None,
        }
        # "x": never replace a case file that another run wrote.
        with open(out / f"{case['case_id']}.json", "x", encoding="utf-8") as file:
            file.write(json.dumps(handed_over))
    _, where = _link(client, suite_id, "run", run["run_id"])
    return f"{name}: {len(run['cases'])} cases in {out}, run {where}"


def start_suites(
    root: Path, suites: List[str], candidate: Optional[str], out: Path
) -> Iterator[str]:
    """Hand over the named suites, or every suite in ``judgment.json``. Yields a line per suite."""
    from judgeval import Judgeval

    if out.exists() and any(out.iterdir()):
        raise RunnerError(
            f"{out} is not empty. Give `--out` a new or empty folder, so no case "
            "file from another run is played."
        )
    project, wanted = _wanted_suites(root, suites)
    client = Judgeval(project_name=project)
    run_options = _run_options(candidate)
    for suite_id, name in resolve_suites(client, wanted).items():
        yield hand_over(client, suite_id, name, out, **run_options)


def read_case(path: Path) -> HandedOverCase:
    """The case in a file that ``hand_over`` wrote."""
    if not path.is_file():
        raise RunnerError(
            f"No test case file at {path}. `judgeval test start --out` writes them."
        )
    try:
        return cast(HandedOverCase, json.loads(path.read_text(encoding="utf-8")))
    except json.JSONDecodeError as error:
        raise RunnerError(f"{path} is not valid JSON: {error}") from error


def play(root: Path, path: Path) -> None:
    """Run the agent on the case in a handed-over file, through ``.judgment/run.py``."""
    from judgeval import Tracer

    project, _ = load_config(root)
    handed_over = read_case(path)
    run_case = _load_traced_run(root, project)
    play_case(
        handed_over["run_id"], handed_over["case"], handed_over["environment"], run_case
    )
    if not Tracer.force_flush():
        raise RunnerError(
            "Not every span was sent to Judgment; the case may never be scored."
        )


def wait_for_result(
    client: Judgeval, handed_over: HandedOverCase, timeout_seconds: float
) -> CaseResult:
    """The handed-over case's result, once Judgment has scored its trace."""
    run_id, case_id = handed_over["run_id"], handed_over["case"]["case_id"]
    deadline = time.monotonic() + timeout_seconds
    while True:
        # ponytail: fetches every case's result to read one, so N waiting
        # processes make N requests of N rows per poll. Filter by case on the
        # results route once suites are large enough for that to matter.
        result: CaseResult = next(
            r
            for r in client.test_runs.results(run_id)["results"]
            if r["case_id"] == case_id
        )
        if result["scored_at"]:
            return result
        if time.monotonic() > deadline:
            raise TimeoutError(
                f"Case {case_id} of run {run_id} is unscored after {timeout_seconds:.0f}s, "
                "which usually means it was not played or produced no trace."
            )
        time.sleep(_POLL_SECONDS)


def failed_check_lines(result: CaseResult) -> List[str]:
    """One failed case as plain text: per failed check, what was expected, then the judge's reason."""
    lines = []
    for _, checks in _failed_checks([result], {}):
        for expected, reason in checks:
            lines.append(expected.replace("`", ""))
            if reason:
                lines.append(f"  {reason}")
    return lines
