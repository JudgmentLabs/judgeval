from __future__ import annotations

import warnings
from unittest.mock import MagicMock

import pytest

from judgeval import testing
from judgeval.exceptions import JudgmentProjectNotFoundError
from judgeval.offline_tests import OFFLINE_TESTS_DEPRECATION


def _client(response=None):
    client = MagicMock()
    client.base_url = "https://api.example.com"
    client._request.return_value = response or {}
    return client


def test_start_posts_to_the_test_and_drops_unset_fields():
    client = _client({"run_id": "r1", "test_suite_version": 2, "cases": []})
    runs = testing.TestRunsFactory(client, "p1", "proj")

    run = runs.start("t1", candidate="abc123", stored_traces=True)

    assert run["run_id"] == "r1"
    client._request.assert_called_once_with(
        "POST",
        "https://api.example.com/v1/projects/p1/test-suites/t1/runs",
        {"candidate": "abc123", "stored_traces": True},
        None,
    )


def test_start_sends_the_baseline_the_run_is_compared_against():
    client = _client({"run_id": "r1", "test_suite_version": 2, "cases": []})
    runs = testing.TestRunsFactory(client, "p1", "proj")

    runs.start("t1", candidate="abc123", baseline={"candidate_prefix": "main-"})

    client._request.assert_called_once_with(
        "POST",
        "https://api.example.com/v1/projects/p1/test-suites/t1/runs",
        {"candidate": "abc123", "baseline": {"candidate_prefix": "main-"}},
        None,
    )


def test_compare_reads_the_runs_comparison_against_its_baseline():
    client = _client({"run_id": "r2", "baseline_run_id": "r1"})
    runs = testing.TestRunsFactory(client, "p1", "proj")

    assert runs.compare("r2") == {"run_id": "r2", "baseline_run_id": "r1"}
    runs.compare("r2", baseline_run_id="r0")

    assert client._request.call_args_list[0].args == (
        "GET",
        "https://api.example.com/v1/projects/p1/test-suites/runs/r2/compare",
        {},
        {},
    )
    assert client._request.call_args_list[1].args == (
        "GET",
        "https://api.example.com/v1/projects/p1/test-suites/runs/r2/compare",
        {},
        {"baseline_run_id": "r0"},
    )


def test_an_id_that_leaves_the_test_suites_route_is_rejected():
    client = _client()
    suites = testing.TestSuitesFactory(client, "p1", "proj")

    with pytest.raises(ValueError):
        suites.delete("../../projects/p2")
    client._request.assert_not_called()


def test_a_missing_project_raises_before_calling_the_api():
    client = _client()
    tests = testing.TestSuitesFactory(client, None, "proj")

    with pytest.raises(JudgmentProjectNotFoundError):
        tests.list()
    client._request.assert_not_called()


def test_offline_tests_warn_that_they_are_deprecated(monkeypatch):
    from judgeval.judgeval import Judgeval

    judgeval = Judgeval.__new__(Judgeval)
    monkeypatch.setattr(judgeval, "_internal_client", _client(), raising=False)
    monkeypatch.setattr(judgeval, "_project_id", "p1", raising=False)
    monkeypatch.setattr(judgeval, "_project_name", "proj", raising=False)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        judgeval.offline_tests

    assert [str(w.message) for w in caught] == [OFFLINE_TESTS_DEPRECATION]


def test_canned_tool_result_returns_the_first_matching_rule():
    definition = {
        "tools": {
            "lookup_order": [
                {"match": {"order_id": "A1", "fields": ["status"]}, "return": None},
                {"match": {"order_id": "A1"}, "return": {"status": "shipped"}},
                {"return": {"error": "not found"}},
            ]
        }
    }

    def result(tool_name, arguments):
        return testing.canned_tool_result(definition, tool_name, arguments)

    assert [
        result("lookup_order", {"order_id": "A1", "fields": ["status"]}),
        result("lookup_order", {"order_id": "A1", "fields": []}),
        result("lookup_order", {"order_id": "B2"}),
        result("create_ticket", {"order_id": "A1"}),
    ] == [None, {"status": "shipped"}, {"error": "not found"}, testing.NO_MATCH]


def test_canned_tool_result_returns_a_copy_that_does_not_share_the_rules_objects():
    canned = {"orders": [{"id": "A1"}]}
    definition = {"tools": {"list_orders": [{"return": canned}]}}
    result = testing.canned_tool_result(definition, "list_orders", {})
    canned["orders"][0]["id"] = "changed"
    assert result == {"orders": [{"id": "A1"}]}
