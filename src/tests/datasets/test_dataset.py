from __future__ import annotations

import json
import os
import tempfile
from unittest.mock import MagicMock

import httpx
import pytest

from judgeval.data.example import Example
from judgeval.datasets.dataset import (
    Dataset,
    DatasetVersion,
    _batch_examples,
    example_from_dataset_entry,
    example_to_dataset_entry,
)


def _make_dataset(examples=None):
    return Dataset(
        name="test-ds",
        project_id="proj-1",
        project_name="my-project",
        examples=examples or [],
        client=None,
    )


class TestDatasetBasics:
    def test_len_empty(self):
        assert len(_make_dataset()) == 0

    def test_len_with_examples(self):
        examples = [Example.create(i=i) for i in range(5)]
        assert len(_make_dataset(examples)) == 5

    def test_iter(self):
        examples = [Example.create(i=i) for i in range(3)]
        ds = _make_dataset(examples)
        assert list(ds) == examples

    def test_str(self):
        ds = _make_dataset([Example()])
        assert "test-ds" in str(ds)
        assert "1" in str(ds)

    def test_iter_empty(self):
        ds = _make_dataset()
        assert list(ds) == []


class TestDatasetSave:
    def test_save_as_json(self):
        examples = [Example.create(input="q", output="a", example_id=42)]
        ds = _make_dataset(examples)
        with tempfile.TemporaryDirectory() as d:
            ds.save_as("json", d, save_name="out")
            path = os.path.join(d, "out.json")
            assert os.path.exists(path)
            with open(path) as f:
                data = json.load(f)
            assert data["examples"] == [
                {
                    "input": "q",
                    "output": "a",
                    "example_id": 42,
                    "created_at": examples[0].created_at,
                    "name": None,
                }
            ]

    def test_save_as_yaml(self):
        import yaml

        examples = [Example.create(label="test")]
        ds = _make_dataset(examples)
        with tempfile.TemporaryDirectory() as d:
            ds.save_as("yaml", d, save_name="out")
            path = os.path.join(d, "out.yaml")
            assert os.path.exists(path)
            with open(path) as f:
                data = yaml.safe_load(f)
            assert "examples" in data

    def test_save_creates_dir(self):
        ds = _make_dataset()
        with tempfile.TemporaryDirectory() as base:
            subdir = os.path.join(base, "subdir")
            ds.save_as("json", subdir, save_name="file")
            assert os.path.exists(os.path.join(subdir, "file.json"))

    def test_save_no_examples_writes_empty(self):
        ds = _make_dataset()
        with tempfile.TemporaryDirectory() as d:
            ds.save_as("json", d, save_name="empty")
            with open(os.path.join(d, "empty.json")) as f:
                data = json.load(f)
            assert data["examples"] == []


class TestAddExamples:
    def test_add_examples_no_client_noop(self):
        ds = _make_dataset()
        ds.add_examples([Example.create(x=1)])

    def test_add_examples_single_raises_type_error(self):
        client = MagicMock()
        ds = _make_dataset()
        ds.client = client
        with pytest.raises(TypeError):
            ds.add_examples(Example.create(x=1))

    def test_add_examples_in_one_batch_inserts_directly(self):
        client = MagicMock()
        client.post_projects_datasets_by_dataset_identifier_examples.return_value = {
            "example_ids": [],
            "version_added": 2,
        }
        ds = _make_dataset()
        ds.client = client
        ds.add_examples([Example.create(x=i) for i in range(2)], batch_size=2)
        assert (
            client.post_projects_datasets_by_dataset_identifier_examples.call_count,
            client.post_projects_datasets_by_dataset_identifier_draft_examples.call_count,
            ds.current_version,
        ) == (1, 0, 2)

    def test_add_examples_in_several_batches_publishes_one_version(self):
        client = MagicMock()
        client.post_projects_datasets_by_dataset_identifier_draft_publish.return_value = {
            "version": 3
        }
        ds = _make_dataset()
        ds.client = client
        ds.add_examples((Example.create(x=i) for i in range(5)), batch_size=2)
        client.post_projects_datasets_by_dataset_identifier_draft.assert_called_once()
        draft_parts = [
            [e["data"]["x"] for e in call.kwargs["payload"]["examples"]]
            for call in client.post_projects_datasets_by_dataset_identifier_draft_examples.call_args_list
        ]
        assert (
            draft_parts,
            client.post_projects_datasets_by_dataset_identifier_examples.call_count,
            client.post_projects_datasets_by_dataset_identifier_draft_publish.call_count,
            ds.current_version,
        ) == ([[0, 1], [2, 3], [4]], 0, 1, 3)

    def test_failed_batch_discards_the_draft_and_publishes_nothing(self):
        from judgeval.exceptions import JudgmentAPIError, JudgmentValidationError

        client = MagicMock()
        client.post_projects_datasets_by_dataset_identifier_draft_examples.side_effect = [
            {},
            JudgmentAPIError(422, "examples failed schema validation", None),
        ]
        # A cleanup that cannot reach the server must not hide the real error.
        client.delete_projects_datasets_by_dataset_identifier_draft_by_draft_id.side_effect = httpx.ConnectError(
            "connection refused"
        )
        ds = _make_dataset()
        ds.client = client
        with pytest.raises(JudgmentValidationError):
            ds.add_examples([Example.create(x=i) for i in range(4)], batch_size=2)
        assert (
            client.post_projects_datasets_by_dataset_identifier_draft_publish.call_count,
            client.delete_projects_datasets_by_dataset_identifier_draft_by_draft_id.call_count,
        ) == (0, 1)

    def test_an_existing_draft_stops_the_upload_which_discards_only_its_own(self):
        from judgeval.exceptions import JudgmentAPIError

        client = MagicMock()
        client.post_projects_datasets_by_dataset_identifier_draft.side_effect = (
            JudgmentAPIError(409, "Dataset already has an unpublished draft", None)
        )
        ds = _make_dataset()
        ds.client = client
        with pytest.raises(Exception, match="unpublished draft"):
            ds.add_examples([Example.create(x=i) for i in range(4)], batch_size=2)
        created = client.post_projects_datasets_by_dataset_identifier_draft
        discarded = (
            client.delete_projects_datasets_by_dataset_identifier_draft_by_draft_id
        )
        assert (
            client.post_projects_datasets_by_dataset_identifier_draft_examples.call_count,
            [call.kwargs["draft_id"] for call in discarded.call_args_list],
        ) == (0, [created.call_args.kwargs["payload"]["draft_id"]])

    def test_each_batch_keeps_the_values_it_had_when_generated(self):
        client = MagicMock()
        client.post_projects_datasets_by_dataset_identifier_draft_publish.return_value = {}

        def reusing_one_list():
            messages: list = []
            for word in ["hello", "goodbye"]:
                messages[:] = [word]
                yield Example.create(messages=messages)

        ds = _make_dataset()
        ds.client = client
        ds.add_examples(reusing_one_list(), batch_size=1)
        assert [
            call.kwargs["payload"]["examples"][0]["data"]["messages"]
            for call in client.post_projects_datasets_by_dataset_identifier_draft_examples.call_args_list
        ] == [["hello"], ["goodbye"]]

    def test_add_examples_prefers_dataset_id_identifier(self):
        client = MagicMock()
        client.post_projects_datasets_by_dataset_identifier_examples.return_value = {}
        ds = Dataset(
            name="test-ds",
            project_id="proj-1",
            project_name="proj",
            dataset_id="ds-uuid",
            examples=[],
            client=client,
        )
        ds.add_examples([Example.create(x=1)])
        call = client.post_projects_datasets_by_dataset_identifier_examples.call_args
        assert call.kwargs["dataset_identifier"] == "ds-uuid"

    def test_add_examples_maps_validation_error(self):
        from judgeval.exceptions import JudgmentAPIError, JudgmentValidationError

        client = MagicMock()
        client.post_projects_datasets_by_dataset_identifier_examples.side_effect = (
            JudgmentAPIError(422, "examples failed schema validation", None)
        )
        ds = Dataset(
            name="test-ds",
            project_id="proj-1",
            project_name="proj",
            examples=[],
            client=client,
        )
        with pytest.raises(JudgmentValidationError):
            ds.add_examples([Example.create(x=1)])


class TestVersionsAndDelete:
    def test_versions_returns_dataset_versions(self):
        client = MagicMock()
        client.get_projects_datasets_by_dataset_identifier_versions.return_value = {
            "versions": [
                {
                    "version_id": "v2",
                    "dataset_id": "d1",
                    "version_number": 2,
                    "item_count": 5,
                },
                {
                    "version_id": "v1",
                    "dataset_id": "d1",
                    "version_number": 1,
                    "item_count": 3,
                },
            ]
        }
        ds = Dataset(
            name="test-ds",
            project_id="proj-1",
            project_name="proj",
            client=client,
        )
        versions = ds.versions()
        assert len(versions) == 2
        assert isinstance(versions[0], DatasetVersion)
        assert versions[0].version_number == 2
        assert versions[1].item_count == 3

    def test_delete_calls_client(self):
        client = MagicMock()
        ds = Dataset(
            name="test-ds",
            project_id="proj-1",
            project_name="proj",
            dataset_id="ds-uuid",
            client=client,
        )
        ds.delete()
        call = client.delete_projects_datasets_by_dataset_identifier.call_args
        assert call.kwargs["dataset_identifier"] == "ds-uuid"


class TestDatasetEntrySerialization:
    def test_example_to_dataset_entry_nests_columns_under_data(self):
        example = Example.create(
            question="q", transcript="trace-1", name="n", metadata={"k": 1}
        )
        assert example_to_dataset_entry(example) == {
            "example_id": example.example_id,
            "created_at": example.created_at,
            "data": {
                "question": "q",
                "transcript": "trace-1",
                "name": "n",
                "metadata": {"k": 1},
            },
        }

    def test_example_from_dataset_entry_nested_data(self):
        entry = {
            "example_id": "e1",
            "created_at": "2026-01-01",
            "data": {"input": "q", "expected_output": "a"},
            "offline_trace_id": "trace-1",
        }
        example = example_from_dataset_entry(entry)
        assert example.example_id == "e1"
        assert example["input"] == "q"
        assert example["expected_output"] == "a"
        assert example["offline_trace_id"] == "trace-1"

    def test_example_from_dataset_entry_flat_fallback(self):
        entry = {"example_id": "e1", "created_at": "2026-01-01", "input": "q"}
        example = example_from_dataset_entry(entry)
        assert example["input"] == "q"


class TestBatchExamples:
    def test_exact_batches(self):
        examples = [Example() for _ in range(6)]
        batches = list(_batch_examples(examples, batch_size=2))
        assert len(batches) == 3
        assert all(len(b) == 2 for b in batches)

    def test_partial_last_batch(self):
        examples = [Example() for _ in range(5)]
        batches = list(_batch_examples(examples, batch_size=2))
        assert len(batches) == 3
        assert len(batches[-1]) == 1

    def test_empty(self):
        assert list(_batch_examples([], batch_size=10)) == []


class TestDatasetJsonImportExport:
    def test_save_as_json_encodes_date_uuid_and_nonfinite(self, tmp_path):
        import datetime
        from uuid import UUID

        from judgeval.utils.serialize import load_json_strict

        uid = UUID("12345678-1234-5678-1234-567812345678")
        ds = Dataset(
            name="export-ds",
            project_id="proj-1",
            project_name="proj",
            examples=[
                Example.create(
                    observed_on=datetime.date(2026, 12, 10),
                    request_id=uid,
                    score=float("nan"),
                )
            ],
        )
        ds.save_as("json", str(tmp_path), save_name="out")
        parsed = load_json_strict((tmp_path / "out.json").read_text(encoding="utf-8"))
        assert len(parsed["examples"]) == 1
        exported = parsed["examples"][0]
        assert exported["observed_on"] == "2026-12-10"
        assert exported["request_id"] == str(uid)
        assert exported["score"] is None

    def test_save_as_json_preserves_existing_file_on_serialization_error(
        self, tmp_path
    ):
        target = tmp_path / "out.json"
        original = '{"examples": [{"ok": true}]}'
        target.write_text(original, encoding="utf-8")

        ds = Dataset(
            name="export-ds",
            project_id="proj-1",
            project_name="proj",
            examples=[Example.create(bad=object())],
        )
        with pytest.raises(TypeError):
            ds.save_as("json", str(tmp_path), save_name="out")

        assert target.read_text(encoding="utf-8") == original

    @pytest.mark.parametrize("bad_token", ["NaN", "Infinity", "1e309"])
    def test_add_from_json_rejects_nonfinite_before_uploading(
        self, tmp_path, bad_token
    ):
        client = MagicMock()
        ds = Dataset(
            name="import-ds",
            project_id="proj-1",
            project_name="proj",
            client=client,
        )
        rows = [f'{{"idx": {i}}}' for i in range(100)]
        rows.append(f'{{"idx": 100, "score": {bad_token}}}')
        json_file = tmp_path / "bad.json"
        json_file.write_text("[" + ",".join(rows) + "]", encoding="utf-8")

        with pytest.raises(ValueError):
            ds.add_from_json(str(json_file))

        client.post_projects_datasets_by_dataset_identifier_examples.assert_not_called()
