"""Test suites: versioned test cases scored by judges against your agent's traces.

A test suite holds cases. Each case has an ``input`` for your agent and an
``expected`` mapping that names the judges to run on the case's trace and
what each judge's output must compare to. Edit cases in the suite's draft,
publish a version, then start runs against it.
"""

from __future__ import annotations

import asyncio
import copy
import functools
import inspect
import math
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from contextvars import ContextVar, copy_context
from typing import (
    Any,
    Callable,
    Dict,
    Iterator,
    List,
    Literal,
    Mapping,
    Optional,
    Tuple,
    TypedDict,
    TypeVar,
    Union,
    cast,
    overload,
)

from typing_extensions import NotRequired

from judgeval.exceptions import (
    JudgmentAPIError,
    JudgmentProjectNotFoundError,
    map_judgment_api_error,
)
from judgeval.internal.api import JudgmentSyncClient
from judgeval.internal.api.models import (
    StartTestRunRequestBaseline,
    StartTestRunRequestBaseline1,
    TestResultsResponseMetrics,
    TestRunComparison,
)
from judgeval.utils.url import url_for

Method = Literal["GET", "POST", "PUT", "PATCH", "DELETE"]


class EnvironmentDefinition(TypedDict, total=False):
    """What a test environment holds: data only, never code."""

    #: Canned results by tool name: a list of ``{"match": {...}, "return": ...}``
    #: rules, where the first rule that matches a call answers it.
    tools: Dict[str, List[Dict[str, Any]]]
    #: Starting data, in whatever shape your test runner applies before a case.
    seed: Dict[str, Any]
    #: The version it was built on, as ``name@version``, when its file extends
    #: another. Its ``tools`` and ``seed`` already include the base's.
    extends: str


class StartedEnvironment(TypedDict):
    description: Optional[str]
    definition: EnvironmentDefinition


class StartedCase(TypedDict):
    case_id: str
    input: Any
    #: Headers that tag a deployed agent's trace with this run and case.
    headers: Dict[str, str]
    #: The test environment the case names in ``metadata.environment``, as
    #: ``name@version`` and a key of the run's ``environments``; ``None`` when
    #: it names none. Present only when test environments are enabled.
    environment: NotRequired[Optional[str]]


class StartedRun(TypedDict):
    run_id: str
    test_suite_version: int
    cases: List[StartedCase]
    #: The test environments the run's cases name, by ``name@version``.
    #: Present only when test environments are enabled.
    environments: NotRequired[Dict[str, StartedEnvironment]]


class RunSummary(TypedDict):
    run_id: str
    test_suite_id: str
    test_suite_version: int
    scored_from_run_id: Optional[str]
    #: The run this run is compared against by default; set with ``baseline``
    #: when the run starts.
    baseline_run_id: Optional[str]
    candidate: Optional[str]
    candidate_meta: Dict[str, Any]
    trigger: str
    case_filter: Dict[str, Any]
    cases_total: int
    cases_with_output: int
    cases_scored: int
    cases_passed: int
    created_at: str


class CheckResult(TypedDict):
    judge_id: str
    judge_major_version: int
    judge_minor_version: int
    #: ``None`` when the check has no pass condition, so its judge only scores.
    op: Optional[str]
    expected: Any
    rationale: Optional[str]
    judge_output: Any
    #: ``None`` when the check has no pass condition.
    passed: Optional[bool]
    reason: Optional[str]
    error_message: Optional[str]
    #: The judge's name, or ``None`` if the judge was deleted.
    judge_name: NotRequired[Optional[str]]
    #: Numbers a Code judge recorded with ``Judge.metric()``, by metric name.
    metrics: Dict[str, float]
    #: How long the judge ran on the case, in milliseconds; ``None`` for
    #: judges that do not report it.
    duration_ms: Optional[float]


class CaseResult(TypedDict):
    case_id: str
    trace_id: Optional[str]
    scored_at: Optional[str]
    passed: Optional[bool]
    checks: List[CheckResult]
    #: Numbers measured for the case, by name: ``judgment.duration_ms``,
    #: ``judgment.cost_usd``, ``judgment.total_tokens``, ``judgment.llm_calls``
    #: and ``judgment.tool_calls`` where the platform could measure them, and
    #: what its Code judges recorded.
    metrics: Dict[str, float]


#: A metric across a run's cases: count, mean, sum, min, p50, p95 and max.
MetricSummary = TestResultsResponseMetrics
#: ``{"run_id": ...}`` or ``{"candidate_prefix": ...}``.
Baseline = Union[StartTestRunRequestBaseline, StartTestRunRequestBaseline1]


class RunResults(TypedDict):
    results: List[CaseResult]
    #: Each metric across every case of the run that has it, by name.
    metrics: Dict[str, MetricSummary]
    #: Milliseconds from the first check being queued to the last check
    #: finishing; ``None`` until a check finishes.
    run_duration_ms: Optional[float]


class FinishedRun(TypedDict):
    """A run whose cases have all been played and scored."""

    run_id: str
    summary: RunSummary
    results: List[CaseResult]


#: Runs your agent on one case. Receives the case and the definition of
#: the test environment it names, or ``None`` when it names none. May be async.
RunCase = Callable[[StartedCase, Optional[EnvironmentDefinition]], Any]

#: What ``TestRunsFactory.run`` reports progress on: cases played, then cases scored.
RunStage = Literal["ran", "scored"]

#: Seconds between checks on whether a run's cases are scored.
_POLL_SECONDS = 5


def _segment(value: str) -> str:
    # Ids land in the URL path, so "..", "?" or "#" could reach another route.
    if not re.fullmatch(r"[\w-]+", value):
        raise ValueError(f"Invalid id in API path: {value!r}")
    return value


#: What ``canned_tool_result`` returns when no rule answers the call.
NO_MATCH: Any = object()


def canned_tool_result(
    definition: Mapping[str, Any], tool_name: str, arguments: Mapping[str, Any]
) -> Any:
    """Return what a test environment says a tool call returns, or ``NO_MATCH``.

    The first rule for ``tool_name`` whose ``match`` is a subset of
    ``arguments`` answers the call with its ``return``; a rule with no
    ``match`` answers every call. Compare the result to ``NO_MATCH`` with
    ``is``, since a rule may return ``None``. Each call returns a fresh copy,
    so callers may mutate it.

    ```python
    result = canned_tool_result(definition, name, arguments)
    if result is NO_MATCH:
        result = real_tools[name](**arguments)
    ```
    """
    for rule in definition.get("tools", {}).get(tool_name, []):
        if rule.get("match", {}).items() <= arguments.items():
            return copy.deepcopy(rule["return"])
    return NO_MATCH


_ENVIRONMENT: ContextVar[Optional[EnvironmentDefinition]] = ContextVar(
    "judgment_test_environment", default=None
)

_Tool = TypeVar("_Tool", bound=Callable[..., Any])


def current_environment() -> Optional[EnvironmentDefinition]:
    """The test environment of the case being run, or ``None``.

    ``None`` outside a test run, and for a case that names no environment.
    Read its ``seed`` to set up the data the case starts from.
    """
    return _ENVIRONMENT.get()


@contextmanager
def use_environment(definition: Optional[EnvironmentDefinition]) -> Iterator[None]:
    """Run the block in a test environment.

    ``client.test_runs.run`` does this around each case. To play a case
    yourself, call ``play_case``, which also tags the trace with the case.
    """
    token = _ENVIRONMENT.set(definition)
    try:
        yield
    finally:
        _ENVIRONMENT.reset(token)


def play_case(
    run_id: str,
    case: StartedCase,
    definition: Optional[EnvironmentDefinition],
    run_case: RunCase,
) -> None:
    """Run your agent on one case of a started run, in this thread.

    Tags the trace with the run and the case, and runs ``run_case`` in the
    case's test environment. ``client.test_runs.run`` does this for each
    case; call it yourself to play a case somewhere that method cannot reach,
    such as a container that was handed one case.
    """
    from judgeval.trace import Tracer

    with Tracer.test_case(run_id, case["case_id"]), use_environment(definition):
        result = run_case(case, definition)
        if inspect.iscoroutine(result):
            asyncio.run(result)


@overload
def mockable(func: _Tool) -> _Tool: ...


@overload
def mockable(
    *,
    name: Optional[str] = None,
    raises: Optional[Callable[[str], BaseException]] = None,
) -> Callable[[_Tool], _Tool]: ...


def mockable(
    func: Optional[_Tool] = None,
    *,
    name: Optional[str] = None,
    raises: Optional[Callable[[str], BaseException]] = None,
) -> Any:
    """Let a test environment answer this tool instead of running it.

    While a test case runs in an environment that has a matching rule for the
    tool, a call returns the rule's canned result and the function does not
    run. Every other call runs the function: in production, in a case with no
    environment, and when no rule matches the arguments. Rules are matched as
    in ``canned_tool_result``, against the call's arguments by parameter name,
    defaults included; ``**kwargs`` counts as one parameter. The tool's name
    is the function's name unless ``name`` is given. Works on sync and async
    functions, not on generators.

    A tool that fails by raising takes ``raises``: a canned
    ``{"error": message}`` then raises ``raises(message)`` instead of being
    returned, so the call fails the way the real tool does.

    ```python
    @mockable(raises=ToolError)
    def get_menu(restaurant: str) -> dict:
        return menu_api.get(restaurant)  # raises ToolError when the API is down
    ```

    ```python
    @Tracer.observe(span_type="tool")
    @mockable
    def create_ticket(summary: str, priority: str = "normal") -> dict:
        return ticket_service.create(summary, priority)
    ```

    Put it under ``Tracer.observe`` so a canned result is traced like a real
    one. It reaches tool functions called in the agent's own process, not
    tools served by another process. A call made on a thread you start sees
    the environment only if the thread runs in a copy of the context
    (``asyncio.to_thread`` or ``copy_context().run``); on any other thread the
    real tool runs.
    """

    def decorate(tool: _Tool) -> _Tool:
        if inspect.isgeneratorfunction(tool) or inspect.isasyncgenfunction(tool):
            raise TypeError(f"@mockable does not take a generator: {tool.__name__}")
        tool_name = name or tool.__name__
        signature = inspect.signature(tool)

        def canned(args: Any, kwargs: Any) -> Any:
            definition = _ENVIRONMENT.get()
            if not definition:
                return NO_MATCH
            try:
                bound = signature.bind(*args, **kwargs)
            except TypeError:
                # Not a call the tool accepts: let the tool raise its own error.
                return NO_MATCH
            bound.apply_defaults()
            result = canned_tool_result(definition, tool_name, bound.arguments)
            if raises and isinstance(result, dict) and result.keys() == {"error"}:
                raise raises(str(result["error"]))
            return result

        if inspect.iscoroutinefunction(tool):

            @functools.wraps(tool)
            async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
                result = canned(args, kwargs)
                return await tool(*args, **kwargs) if result is NO_MATCH else result

            return cast(_Tool, async_wrapper)

        @functools.wraps(tool)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            result = canned(args, kwargs)
            return tool(*args, **kwargs) if result is NO_MATCH else result

        return cast(_Tool, wrapper)

    return decorate(func) if func is not None else decorate


class TestSuitesClient:
    """HTTP calls for the test suite routes, named as the generated client names them.

    TODO: delete once ``JudgmentSyncClient`` is generated from the committed /v1
    spec (judgeval#805); the factories then call its methods directly.
    The test environment methods stay until their routes are in that spec.
    """

    __slots__ = ("_client",)
    __test__ = False  # not a pytest test class

    def __init__(self, client: JudgmentSyncClient):
        self._client = client

    def _call(
        self,
        method: Method,
        path: str,
        payload: Any = None,
        params: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        url = url_for(f"/v1/projects/{path}", self._client.base_url)
        try:
            response = self._client._request(
                method,  # type: ignore[arg-type]
                url,
                {} if payload is None else payload,
                params,
            )
        except JudgmentAPIError as e:
            raise map_judgment_api_error(e) from e
        return cast(Dict[str, Any], response)

    def post_projects_test_suites(
        self, project_id: str, payload: Dict[str, Any]
    ) -> Dict[str, Any]:
        return self._call("POST", f"{_segment(project_id)}/test-suites", payload)

    def get_projects_test_suites(
        self, project_id: str, params: Dict[str, Any]
    ) -> Dict[str, Any]:
        return self._call("GET", f"{_segment(project_id)}/test-suites", params=params)

    def delete_projects_test_suites_by_test_suite_id(
        self, project_id: str, test_suite_id: str
    ) -> Dict[str, Any]:
        return self._call(
            "DELETE", f"{_segment(project_id)}/test-suites/{_segment(test_suite_id)}"
        )

    def get_projects_test_suites_by_test_suite_id_cases(
        self, project_id: str, test_suite_id: str, params: Dict[str, Any]
    ) -> Dict[str, Any]:
        return self._call(
            "GET",
            f"{_segment(project_id)}/test-suites/{_segment(test_suite_id)}/cases",
            params=params,
        )

    def post_projects_test_suites_by_test_suite_id_cases(
        self, project_id: str, test_suite_id: str, payload: Dict[str, Any]
    ) -> Dict[str, Any]:
        return self._call(
            "POST",
            f"{_segment(project_id)}/test-suites/{_segment(test_suite_id)}/cases",
            payload,
        )

    def put_projects_test_suites_by_test_suite_id_cases_by_case_id(
        self,
        project_id: str,
        test_suite_id: str,
        case_id: str,
        payload: Dict[str, Any],
    ) -> Dict[str, Any]:
        return self._call(
            "PUT",
            f"{_segment(project_id)}/test-suites/{_segment(test_suite_id)}"
            f"/cases/{_segment(case_id)}",
            payload,
        )

    def delete_projects_test_suites_by_test_suite_id_cases_by_case_id(
        self, project_id: str, test_suite_id: str, case_id: str
    ) -> Dict[str, Any]:
        return self._call(
            "DELETE",
            f"{_segment(project_id)}/test-suites/{_segment(test_suite_id)}"
            f"/cases/{_segment(case_id)}",
        )

    def post_projects_test_suites_by_test_suite_id_draft(
        self, project_id: str, test_suite_id: str
    ) -> Dict[str, Any]:
        return self._call(
            "POST",
            f"{_segment(project_id)}/test-suites/{_segment(test_suite_id)}/draft",
        )

    def post_projects_test_suites_by_test_suite_id_publish(
        self, project_id: str, test_suite_id: str
    ) -> Dict[str, Any]:
        return self._call(
            "POST",
            f"{_segment(project_id)}/test-suites/{_segment(test_suite_id)}/publish",
        )

    def post_projects_test_suites_by_test_suite_id_discard(
        self, project_id: str, test_suite_id: str
    ) -> Dict[str, Any]:
        return self._call(
            "POST",
            f"{_segment(project_id)}/test-suites/{_segment(test_suite_id)}/discard",
        )

    def post_projects_test_suites_by_test_suite_id_runs(
        self, project_id: str, test_suite_id: str, payload: Dict[str, Any]
    ) -> Dict[str, Any]:
        return self._call(
            "POST",
            f"{_segment(project_id)}/test-suites/{_segment(test_suite_id)}/runs",
            payload,
        )

    def get_projects_test_suites_by_test_suite_id_runs(
        self, project_id: str, test_suite_id: str, params: Dict[str, Any]
    ) -> Dict[str, Any]:
        return self._call(
            "GET",
            f"{_segment(project_id)}/test-suites/{_segment(test_suite_id)}/runs",
            params=params,
        )

    def get_projects_test_suites_runs_by_run_id(
        self, project_id: str, run_id: str
    ) -> Dict[str, Any]:
        return self._call(
            "GET", f"{_segment(project_id)}/test-suites/runs/{_segment(run_id)}"
        )

    def get_projects_test_suites_runs_by_run_id_results(
        self, project_id: str, run_id: str
    ) -> Dict[str, Any]:
        return self._call(
            "GET",
            f"{_segment(project_id)}/test-suites/runs/{_segment(run_id)}/results",
        )

    def get_projects_test_suites_runs_by_run_id_compare(
        self, project_id: str, run_id: str, params: Dict[str, Any]
    ) -> Dict[str, Any]:
        return self._call(
            "GET",
            f"{_segment(project_id)}/test-suites/runs/{_segment(run_id)}/compare",
            params=params,
        )

    def post_projects_test_suites_runs_by_run_id_score(
        self, project_id: str, run_id: str
    ) -> Dict[str, Any]:
        return self._call(
            "POST",
            f"{_segment(project_id)}/test-suites/runs/{_segment(run_id)}/score",
        )

    def post_projects_test_environments(
        self, project_id: str, payload: Dict[str, Any]
    ) -> Dict[str, Any]:
        return self._call("POST", f"{_segment(project_id)}/test-environments", payload)

    def get_projects_test_environments(self, project_id: str) -> Dict[str, Any]:
        return self._call("GET", f"{_segment(project_id)}/test-environments")

    def post_projects_test_environments_by_name_versions(
        self, project_id: str, name: str, payload: Dict[str, Any]
    ) -> Dict[str, Any]:
        return self._call(
            "POST",
            f"{_segment(project_id)}/test-environments/{_segment(name)}/versions",
            payload,
        )

    def get_projects_test_environments_by_name_versions_by_version(
        self, project_id: str, name: str, version: int
    ) -> Dict[str, Any]:
        return self._call(
            "GET",
            f"{_segment(project_id)}/test-environments/{_segment(name)}"
            f"/versions/{_segment(str(version))}",
        )


class ProjectScopedFactory:
    """Base for the test suite factories: the project they act on and its client."""

    __slots__ = ("_api", "_project_id", "_project_name")

    def __init__(
        self,
        client: JudgmentSyncClient,
        project_id: Optional[str],
        project_name: str,
    ):
        self._api = TestSuitesClient(client)
        self._project_id = project_id
        self._project_name = project_name

    @property
    def _project(self) -> str:
        if not self._project_id:
            raise JudgmentProjectNotFoundError(
                f"Project '{self._project_name}' not found"
            )
        return self._project_id


def _without_none(values: Dict[str, Any]) -> Dict[str, Any]:
    return {key: value for key, value in values.items() if value is not None}


class TestSuitesFactory(ProjectScopedFactory):
    """Create test suites and edit their cases. Access via ``client.test_suites``.

    Cases change only in a suite's draft (version + 1). New cases go straight
    into the draft; to edit or remove published cases, call ``create_draft``
    first.
    ``publish`` freezes the draft as the next version.

    Examples:
        ```python
        suite = client.test_suites.create(name="support-agent-regressions")
        client.test_suites.add_cases(
            suite["test_suite_id"],
            [
                {
                    "input": {"prompt": "I want a refund"},
                    "expected": {
                        "<judge-id>": {
                            "judge_major_version": 1,
                            "judge_minor_version": 0,
                            "op": "eq",
                            "expected": "refund",
                            "rationale": "Refund requests go to billing.",
                        }
                    },
                    "tags": ["billing"],
                }
            ],
        )
        client.test_suites.publish(suite["test_suite_id"])
        ```
    """

    __slots__ = ()
    __test__ = False  # not a pytest test class

    def create(
        self,
        name: str,
        description: Optional[str] = None,
        labels: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """Create an empty test suite."""
        return self._api.post_projects_test_suites(
            self._project,
            _without_none({"name": name, "description": description, "labels": labels}),
        )

    def list(self, offset: int = 0, limit: int = 50) -> Dict[str, Any]:
        """List the project's test suites, newest first (``test_suites`` and ``next_offset``)."""
        return self._api.get_projects_test_suites(
            self._project, {"offset": offset, "limit": limit}
        )

    def delete(self, test_suite_id: str) -> Dict[str, Any]:
        """Delete a test suite with all its versions, runs and results."""
        return self._api.delete_projects_test_suites_by_test_suite_id(
            self._project, test_suite_id
        )

    def list_cases(
        self,
        test_suite_id: str,
        version: Optional[int | Literal["draft"]] = None,
        offset: int = 0,
        limit: int = 100,
    ) -> Dict[str, Any]:
        """List the cases in a published version (default: latest) or the draft."""
        params: Dict[str, Any] = {"offset": offset, "limit": limit}
        if version is not None:
            params["version"] = str(version)
        return self._api.get_projects_test_suites_by_test_suite_id_cases(
            self._project, test_suite_id, params
        )

    def add_cases(
        self, test_suite_id: str, cases: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Add cases to the draft. Returns their ``case_ids`` in order.

        Each case is ``{"input": ..., "expected": {judge_id: check}, "tags": [...],
        "name": ..., "metadata": {...}}``; only ``input`` is required. A check is
        ``{"judge_major_version", "judge_minor_version", "op", "expected"}``,
        where ``op`` is one of eq, ne, lt, lte, gt, gte, in, not_in, plus an
        optional ``rationale``: why the check expects this value, shown next to
        its verdict. Judges never read it.
        """
        return self._api.post_projects_test_suites_by_test_suite_id_cases(
            self._project, test_suite_id, {"cases": cases}
        )

    def update_case(
        self, test_suite_id: str, case_id: str, case: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Replace a case in the draft. Call ``create_draft`` first for published cases."""
        return self._api.put_projects_test_suites_by_test_suite_id_cases_by_case_id(
            self._project, test_suite_id, case_id, case
        )

    def remove_case(self, test_suite_id: str, case_id: str) -> Dict[str, Any]:
        """Remove a case from the draft. Call ``create_draft`` first for published cases."""
        return self._api.delete_projects_test_suites_by_test_suite_id_cases_by_case_id(
            self._project, test_suite_id, case_id
        )

    def create_draft(self, test_suite_id: str) -> Dict[str, Any]:
        """Copy the published cases into the draft so they can be edited."""
        return self._api.post_projects_test_suites_by_test_suite_id_draft(
            self._project, test_suite_id
        )

    def publish(self, test_suite_id: str) -> Dict[str, Any]:
        """Freeze the draft as the next version. Returns the new ``version``."""
        return self._api.post_projects_test_suites_by_test_suite_id_publish(
            self._project, test_suite_id
        )

    def discard(self, test_suite_id: str) -> Dict[str, Any]:
        """Throw away the draft's changes."""
        return self._api.post_projects_test_suites_by_test_suite_id_discard(
            self._project, test_suite_id
        )


class TestEnvironmentsFactory(ProjectScopedFactory):
    """Create and read test environments. Access via ``client.test_environments``.

    A test environment is the world a test case runs in: canned tool results
    and starting data, stored as an immutable ``name@version``. A case names
    one in its ``metadata.environment``; ``client.test_runs.start`` then
    returns the definition for your test runner to apply.

    Test environments must be enabled for your organization.

    Examples:
        ```python
        client.test_environments.create(
            name="ticket-service-down",
            definition={
                "tools": {
                    "create_ticket": [{"return": {"error": "service unavailable"}}],
                    "lookup_order": [
                        {"match": {"order_id": "A1"}, "return": {"status": "shipped"}}
                    ],
                },
                "seed": {"orders": [{"order_id": "A1"}]},
            },
        )
        client.test_suites.add_cases(
            test_suite_id,
            [
                {
                    "input": {"prompt": "Where is order A1?"},
                    "metadata": {"environment": "ticket-service-down@1"},
                }
            ],
        )
        ```
    """

    __slots__ = ()
    __test__ = False  # not a pytest test class

    def create(
        self,
        name: str,
        definition: EnvironmentDefinition,
        description: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Create a test environment as its version 1.

        ``name`` takes lowercase letters, digits, ``-`` and ``_``. Do not
        store credentials in ``definition``.
        """
        return self._api.post_projects_test_environments(
            self._project,
            _without_none(
                {"name": name, "description": description, "definition": definition}
            ),
        )

    def add_version(
        self,
        name: str,
        definition: EnvironmentDefinition,
        description: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Add the next version. Earlier versions never change."""
        return self._api.post_projects_test_environments_by_name_versions(
            self._project,
            name,
            _without_none({"description": description, "definition": definition}),
        )

    def list(self) -> Dict[str, Any]:
        """List the latest version of each environment, without definitions."""
        return self._api.get_projects_test_environments(self._project)

    def get(self, name: str, version: int) -> Dict[str, Any]:
        """Get one version of an environment with its ``definition``."""
        return self._api.get_projects_test_environments_by_name_versions_by_version(
            self._project, name, version
        )


class TestRunsFactory(ProjectScopedFactory):
    """Run test suites and read results. Access via ``client.test_runs``.

    A run returns the cases to execute. Run your agent once per case on your
    normal tracer with the run and case ids on the trace's root span, using
    ``Tracer.test_case`` or by sending ``case["headers"]`` to a deployed agent.
    Each case is scored as soon as its trace arrives.

    ``run`` does all of this for you: it starts a run, plays every case
    through a function you give it, and waits for the scores.

    Examples:
        ```python
        run = client.test_runs.start(
            test_suite_id,
            case_filter={"kind": "tags", "tags": ["billing"]},
            candidate=os.environ["GIT_SHA"],
        )
        for case in run["cases"]:
            with Tracer.test_case(run["run_id"], case["case_id"]):
                support_agent(case["input"])

        results = client.test_runs.results(run["run_id"])
        ```

    A case that names a test environment carries it as ``case["environment"]``,
    a key of ``run["environments"]``. ``run`` plays each case in its
    environment, so tools marked ``@mockable`` answer from it. If you play the
    cases yourself, play each one with ``play_case``.
    """

    __slots__ = ()
    __test__ = False  # not a pytest test class

    def start(
        self,
        test_suite_id: str,
        case_filter: Optional[Dict[str, Any]] = None,
        candidate: Optional[str] = None,
        candidate_meta: Optional[Dict[str, Any]] = None,
        trigger: Optional[Literal["manual", "ci", "schedule", "api"]] = None,
        stored_traces: Optional[bool] = None,
        baseline: Optional[Baseline] = None,
    ) -> StartedRun:
        """Start a run of the test suite's latest published version.

        Returns ``run_id``, ``test_suite_version`` and ``cases`` (each with
        ``case_id``, ``input`` and tagging ``headers``). When test environments
        are enabled, each case also has its ``environment`` and the run has
        the ``environments`` its cases name.

        With ``stored_traces=True`` each case's stored trace, named by its
        ``metadata.trace_id``, is scored instead of running the agent, so
        there is nothing to run for the returned cases. Every published case
        needs a trace in this project.

        ``baseline`` sets the run that :meth:`compare` compares this one
        against: ``{"run_id": ...}`` names a run of the suite, and
        ``{"candidate_prefix": "main-"}`` picks the newest fully scored run of
        every case whose candidate starts with the prefix. A prefix no run
        matches leaves the run without a baseline.
        """
        response = self._api.post_projects_test_suites_by_test_suite_id_runs(
            self._project,
            test_suite_id,
            _without_none(
                {
                    "case_filter": case_filter,
                    "candidate": candidate,
                    "candidate_meta": candidate_meta,
                    "trigger": trigger,
                    "stored_traces": stored_traces,
                    "baseline": baseline,
                }
            ),
        )
        return cast(StartedRun, response)

    def run(
        self,
        test_suite_id: str,
        run_case: RunCase,
        *,
        case_filter: Optional[Dict[str, Any]] = None,
        candidate: Optional[str] = None,
        candidate_meta: Optional[Dict[str, Any]] = None,
        trigger: Optional[Literal["manual", "ci", "schedule", "api"]] = None,
        baseline: Optional[Baseline] = None,
        max_concurrency: int = 4,
        timeout_seconds: float = 900,
        on_progress: Optional[Callable[[RunStage, int, int], None]] = None,
    ) -> FinishedRun:
        """Start a run, play every case through your agent, and wait for the scores.

        ``run_case(case, environment)`` runs your agent on one case; it may be
        ``async``. It is called inside ``Tracer.test_case``, so the trace it
        produces is attached to the case. ``environment`` is the case's own
        copy of the test environment definition it names, or ``None``. Tools
        marked ``@mockable`` answer from it without any code in ``run_case``;
        load its ``seed`` yourself.

        Cases run ``max_concurrency`` at a time, each in its own thread, so
        keep per-case state out of module globals or pass ``1``. Call this
        outside any active span: each case must be its own trace.

        Every case is played even if ``run_case`` raises on one; a
        ``RuntimeError`` naming the first such case is raised afterwards.
        Raises ``TimeoutError`` when cases are still unscored
        ``timeout_seconds`` after the last one was played, which usually means
        a case produced no trace.

        A case with no pass condition has ``passed`` ``None``: it neither passed nor
        failed.

        ``on_progress(stage, done, total)`` is called as the run moves along:
        with ``"ran"`` when the run starts and after each case is played, and
        with ``"scored"`` each time the scores are checked.

        ```python
        def run_case(case, environment):
            support_agent(case["input"])

        finished = client.test_runs.run(test_suite_id, run_case, candidate="sonnet")
        failed = [r for r in finished["results"] if r["passed"] is False]
        ```
        """
        from judgeval.logger import judgeval_logger
        from judgeval.trace import Tracer

        if max_concurrency < 1:
            raise ValueError("max_concurrency must be at least 1")
        run = self.start(
            test_suite_id,
            case_filter=case_filter,
            candidate=candidate,
            candidate_meta=candidate_meta,
            trigger=trigger,
            baseline=baseline,
        )
        run_id = run["run_id"]
        environments = run.get("environments", {})
        total = len(run["cases"])
        progress = on_progress or (lambda stage, done, total: None)
        progress("ran", 0, total)

        def run_one(case: StartedCase) -> None:
            name = case.get("environment")
            # A copy, so a case that changes its environment cannot reach another.
            definition = (
                copy.deepcopy(environments[name]["definition"]) if name else None
            )
            play_case(run_id, case, definition, run_case)

        with ThreadPoolExecutor(max_concurrency) as pool:
            # A worker thread starts with an empty context, where no tracer is
            # active, so each case runs in a copy of this thread's context.
            futures = {
                case["case_id"]: pool.submit(copy_context().run, run_one, case)
                for case in run["cases"]
            }
            for done, _ in enumerate(as_completed(futures.values()), 1):
                progress("ran", done, total)
        if not Tracer.force_flush():
            judgeval_logger.warning(
                "Not every span was sent to Judgment; some cases may never be scored."
            )
        errors = {
            case_id: error
            for case_id, future in futures.items()
            if (error := future.exception())
        }
        if errors:
            case_id, error = next(iter(errors.items()))
            raise RuntimeError(
                f"run_case raised on {len(errors)} of {len(futures)} cases in run "
                f"{run_id}, first on case {case_id}"
            ) from error

        deadline = time.monotonic() + timeout_seconds
        while (summary := self.get(run_id))["cases_scored"] < summary["cases_total"]:
            progress("scored", summary["cases_scored"], summary["cases_total"])
            if time.monotonic() > deadline:
                total = summary["cases_total"]
                raise TimeoutError(
                    f"Run {run_id} is unfinished after {timeout_seconds:.0f}s: "
                    f"{summary['cases_with_output']}/{total} traces arrived and "
                    f"{summary['cases_scored']}/{total} cases are scored"
                )
            time.sleep(_POLL_SECONDS)
        progress("scored", summary["cases_scored"], summary["cases_total"])
        return {
            "run_id": run_id,
            "summary": summary,
            "results": self.results(run_id)["results"],
        }

    def list(
        self, test_suite_id: str, offset: int = 0, limit: int = 50
    ) -> Dict[str, Any]:
        """List a test suite's runs, newest first (``runs`` and ``next_offset``)."""
        return self._api.get_projects_test_suites_by_test_suite_id_runs(
            self._project, test_suite_id, {"offset": offset, "limit": limit}
        )

    def get(self, run_id: str) -> RunSummary:
        """Get a run and how many of its cases have a trace, are scored and passed."""
        return cast(
            RunSummary,
            self._api.get_projects_test_suites_runs_by_run_id(self._project, run_id),
        )

    def results(self, run_id: str) -> RunResults:
        """Get each case's trace, outcome and per-judge check results."""
        return cast(
            RunResults,
            self._api.get_projects_test_suites_runs_by_run_id_results(
                self._project, run_id
            ),
        )

    def compare(
        self, run_id: str, baseline_run_id: Optional[str] = None
    ) -> TestRunComparison:
        """Compare a run with its baseline, over the cases scored in both.

        Returns the pass rate in each run, each metric's value in each run
        with its ``delta`` and ``delta_pct``, and the ``newly_failing`` and
        ``newly_passing`` cases. The baseline is the one the run started with
        unless ``baseline_run_id`` names another run of the suite.

        ```python
        finished = client.test_runs.run(
            test_suite_id, run_case, candidate=sha,
            baseline={"candidate_prefix": "main-"},
        )
        comparison = client.test_runs.compare(finished["run_id"])
        ```
        """
        return cast(
            TestRunComparison,
            self._api.get_projects_test_suites_runs_by_run_id_compare(
                self._project,
                run_id,
                _without_none({"baseline_run_id": baseline_run_id}),
            ),
        )

    def score(self, run_id: str) -> Dict[str, Any]:
        """Trigger scoring of an existing run's traces with the latest published version.

        Returns the new run's ``run_id`` right away; its cases are scored in the
        background, so poll ``get`` for progress. The agent doesn't run again.
        """
        return self._api.post_projects_test_suites_runs_by_run_id_score(
            self._project, run_id
        )


def _round_half_up(value: float) -> int:
    """Rounds as JavaScript's ``Math.round`` does, so both SDKs print the same report."""
    return math.floor(value + 0.5)


def _metric_value(value: float) -> str:
    """A metric value rounded to 4 decimals, without trailing zeros."""
    return f"{_round_half_up(value * 1e4) / 1e4:f}".rstrip("0").rstrip(".")


#: One row of a comparison: what is compared, its value, the baseline's, and the change.
ComparisonRow = Tuple[str, str, str, str]


def _comparison_parts(
    comparison: TestRunComparison, case_names: Optional[Mapping[str, str]]
) -> Tuple[List[ComparisonRow], List[Tuple[str, str]]]:
    """The rows of a comparison, and each outcome change with the cases' names."""
    names = case_names or {}
    rate = comparison["pass_rate"]
    rows: List[ComparisonRow] = []
    if rate["value"] is not None and rate["baseline_value"] is not None:
        points = _round_half_up((rate["value"] - rate["baseline_value"]) * 100)
        rows.append(
            (
                "Pass rate",
                f"{_round_half_up(rate['value'] * 100)}%",
                f"{_round_half_up(rate['baseline_value'] * 100)}%",
                f"{points:+d} pts",
            )
        )
    by_name = {metric["name"]: metric for metric in comparison["metrics"]}
    for metric in comparison["metrics"]:
        # The API also lists built-in metrics under their earlier, unprefixed
        # names. A judge's own metric of that name has other values, so it stays.
        prefixed = by_name.get(f"judgment.{metric['name']}")
        if prefixed is not None and {**metric, "name": prefixed["name"]} == prefixed:
            continue
        pct = metric["delta_pct"]
        delta = _metric_value(metric["delta"])
        change = (
            f"{_round_half_up(pct * 100):+d}%"
            if pct is not None
            else delta
            if delta.startswith("-")
            else f"+{delta}"
        )
        rows.append(
            (
                f"{metric['name']} ({metric['rollup']})",
                _metric_value(metric["value"]),
                _metric_value(metric["baseline_value"]),
                change,
            )
        )
    changed = [
        (heading, ", ".join(names.get(case_id, case_id) for case_id in case_ids))
        for heading, case_ids in (
            ("Newly failing", comparison["newly_failing"]),
            ("Newly passing", comparison["newly_passing"]),
        )
        if case_ids
    ]
    return rows, changed


def _cell(text: str) -> str:
    """Keeps text inside one Markdown table cell."""
    return re.sub(r"\s*\n\s*", " ", text).replace("|", "\\|")


def comparison_report(
    comparison: TestRunComparison,
    baseline_url: Optional[str] = None,
    case_names: Optional[Mapping[str, str]] = None,
) -> str:
    """A run against its baseline, from :meth:`TestRunsFactory.compare`, as Markdown.

    A table of the pass rate and each metric in both runs with the change,
    then the cases whose outcome changed, by name where ``case_names`` has it.

    ```python
    comparison = client.test_runs.compare(run_id)
    print(comparison_report(comparison))
    ```
    """
    linked = (
        f"[baseline run]({baseline_url})"
        if baseline_url
        else f"baseline run `{comparison['baseline_run_id']}`"
    )
    rows, changed = _comparison_parts(comparison, case_names)
    lines = [
        f"Compared with the {linked} over {comparison['cases_compared']} cases:",
        "",
        "| Metric | This run | Baseline | Change |",
        "|---|---|---|---|",
        *(f"| {' | '.join(_cell(cell) for cell in row)} |" for row in rows),
    ]
    for heading, listed in changed:
        lines += ["", f"{heading}: {listed}"]
    return "\n".join(lines)


def comparison_summary(
    comparison: TestRunComparison,
    baseline_url: Optional[str] = None,
    case_names: Optional[Mapping[str, str]] = None,
) -> str:
    """The same comparison as :func:`comparison_report`, as plain text for a terminal or a CI log."""
    where = baseline_url or comparison["baseline_run_id"]
    rows, changed = _comparison_parts(comparison, case_names)
    return "\n".join(
        [
            f"Compared with the baseline run over {comparison['cases_compared']} cases: {where}",
            *(
                f"  {label}: {value} (baseline {baseline}, {change})"
                for label, value, baseline, change in rows
            ),
            *(f"  {heading}: {listed}" for heading, listed in changed),
        ]
    )


__all__ = (
    "NO_MATCH",
    "Baseline",
    "MetricSummary",
    "TestRunComparison",
    "CaseResult",
    "CheckResult",
    "EnvironmentDefinition",
    "FinishedRun",
    "RunCase",
    "RunResults",
    "RunSummary",
    "StartedCase",
    "StartedEnvironment",
    "StartedRun",
    "ProjectScopedFactory",
    "TestEnvironmentsFactory",
    "TestRunsFactory",
    "TestSuitesClient",
    "TestSuitesFactory",
    "canned_tool_result",
    "comparison_report",
    "comparison_summary",
    "current_environment",
    "mockable",
    "play_case",
    "use_environment",
)
