from __future__ import annotations

import io
import json
import uuid
from typing import Any, Dict, List, Tuple

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from judgeval.datasets import table_upload
from judgeval.datasets.dataset_factory import (
    DatasetFactory,
    DatasetUploadsUnavailableError,
)
from judgeval.exceptions import JudgmentAPIError


class FakeJudgment:
    """The dataset and dataset object routes, kept in memory."""

    def __init__(self, existing: tuple[str, ...] = (), uploads_enabled=True):
        self.uploads_enabled = uploads_enabled
        self.pending: Dict[str, Dict[str, Any]] = {}
        self.objects: Dict[str, Dict[str, Any]] = {}
        self.snapshots: Dict[str, Dict[str, Any]] = {}
        self.drafts: Dict[str, Tuple[str, List[Dict[str, Any]]]] = {}
        self.datasets: Dict[str, Dict[str, Any]] = {
            name: {"schema": {}, "examples": []} for name in existing
        }

    def post_projects_dataset_objects_uploads(self, project_id, payload):
        if not self.uploads_enabled:
            raise JudgmentAPIError(404, "Not found", None)
        upload_id = str(uuid.uuid4())
        self.pending[upload_id] = dict(payload)
        return {
            "upload_id": upload_id,
            "upload_url": f"https://storage.test/{upload_id}",
            "expires_in_seconds": 900,
        }

    def put_upload_url(self, upload_url, content, content_type):
        upload = self.pending[upload_url.rsplit("/", 1)[1]]
        assert len(content) == upload["size_bytes"]
        assert content_type == upload["content_type"]
        upload["content"] = content

    def post_projects_dataset_objects_uploads_complete(
        self, project_id, upload_id, payload
    ):
        upload = self.pending.pop(upload_id)
        object_id = str(uuid.uuid4())
        self.objects[object_id] = {
            "filename": payload["filename"],
            "content_type": upload["content_type"],
            "content": upload["content"],
        }
        return {"object": {"id": object_id, "kind": "file"}}

    def get_projects_datasets(self, project_id):
        return [
            {"name": name, "dataset_id": f"id-{name}", "entries": 0}
            for name in self.datasets
        ]

    def post_projects_datasets(self, project_id, payload):
        self.datasets[payload["name"]] = {
            "schema": payload["schema"],
            "examples": [],
        }
        return {"dataset_id": payload["name"]}

    def get_projects_datasets_by_dataset_identifier_page(
        self,
        project_id,
        dataset_identifier,
        limit=None,
        cursor_created_at=None,
        cursor_example_id=None,
    ):
        if dataset_identifier not in self.datasets:
            raise JudgmentAPIError(404, "Dataset not found", None)
        examples = self.datasets[dataset_identifier]["examples"]
        start = int(cursor_example_id or 0)
        end = start + int(limit)
        return {
            "dataset": {"dataset_id": f"id-{dataset_identifier}"},
            "entries": [{"example": example} for example in examples[start:end]],
            "metadata": {
                "hasMore": end < len(examples),
                "nextCursor": {"created_at": "", "example_id": str(end)},
            },
        }

    def post_projects_datasets_by_dataset_identifier_examples(
        self, project_id, dataset_identifier, payload
    ):
        self.datasets[dataset_identifier]["examples"].extend(payload["examples"])
        return {"version_added": 1}

    def post_projects_datasets_by_dataset_identifier_draft(
        self, project_id, dataset_identifier, payload
    ):
        if (
            self.drafts.get(dataset_identifier, (payload["draft_id"],))[0]
            != (payload["draft_id"])
        ):
            raise JudgmentAPIError(409, "Dataset already has a draft", None)
        self.drafts.setdefault(dataset_identifier, (payload["draft_id"], []))
        return payload

    def post_projects_datasets_by_dataset_identifier_draft_examples(
        self, project_id, dataset_identifier, draft_id, payload
    ):
        assert self.drafts[dataset_identifier][0] == draft_id
        self.drafts[dataset_identifier][1].extend(payload["examples"])
        return {"example_ids": []}

    def post_projects_datasets_by_dataset_identifier_draft_publish(
        self, project_id, dataset_identifier, draft_id
    ):
        assert self.drafts[dataset_identifier][0] == draft_id
        _, examples = self.drafts.pop(dataset_identifier)
        self.datasets[dataset_identifier]["examples"].extend(examples)
        return {"version": 1}

    def post_projects_conversation_snapshots(self, project_id, payload):
        self.snapshots[payload["conversation_id"]] = payload
        return {"object": {"id": str(uuid.uuid4()), "kind": "conversation_snapshot"}}

    def stored(self, object_id: str) -> tuple[str, str, bytes]:
        stored = self.objects[object_id]
        return stored["filename"], stored["content_type"], stored["content"]


def _rows(api: FakeJudgment, name: str) -> List[Dict[str, Any]]:
    return [example["data"] for example in api.datasets[name]["examples"]]


def test_csv_file_links_are_copied_once_and_failures_leave_empty_cells(tmp_path):
    (tmp_path / "images").mkdir()
    (tmp_path / "images" / "a.png").write_bytes(b"png-a")
    (tmp_path / "images" / "copy.png").write_bytes(b"png-a")
    (tmp_path / "cases.csv").write_text(
        "name,score,image\n"
        "first,1,images/a.png\n"
        "second,2.5,images/a.png\n"
        "third,,images/copy.png\n"
        "fourth,4,images/missing.png\n"
        "fifth,5,\n"
    )
    api = FakeJudgment()

    result = DatasetFactory(api, "p1", "proj").upload_table(
        str(tmp_path / "cases.csv"), "cases", file_columns=["image"]
    )

    assert result is not None
    assert (result.rows, result.files) == (5, 1)
    assert [(f.row, f.column, f.source) for f in result.failures] == [
        (4, "image", "images/missing.png")
    ]
    assert api.datasets["cases"]["schema"] == {
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "score": {"type": "number", "nullable": True},
            "image": {"type": "file", "nullable": True},
            "image_source": {"type": "string", "nullable": True},
        },
    }
    rows = _rows(api, "cases")
    [object_id] = api.objects
    # Both links hold the same bytes, stored once under whichever name was
    # read first.
    filename, content_type, content = api.stored(object_id)
    assert filename in ("a.png", "copy.png")
    assert (content_type, content) == ("image/png", b"png-a")
    assert [(r["score"], r["image"], r["image_source"]) for r in rows] == [
        (1, object_id, "images/a.png"),
        (2.5, object_id, "images/a.png"),
        (None, object_id, "images/copy.png"),
        (4, None, "images/missing.png"),
        (5, None, None),
    ]


def test_parquet_in_s3_stores_inline_column_and_s3_links(monkeypatch):
    table = pa.table(
        {
            "sample_id": ["t1", "t2"],
            "steps": [3, 7],
            "trajectory": [
                json.dumps({"steps": [{"role": "user", "content": "hi"}]}),
                json.dumps({"steps": []}),
            ],
            # Relative to the table's own S3 folder; a remote table can
            # never name a file on this machine.
            "screenshot": ["shots/t1#v2.png", "/etc/passwd"],
        }
    )
    buffer = io.BytesIO()
    pq.write_table(table, buffer)
    objects = {
        ("bench", "corpus.parquet"): buffer.getvalue(),
        ("bench", "shots/t1#v2.png"): b"shot-1",
        ("bench", "shots/t1"): b"wrong object",
    }

    class FakeS3:
        def get_object(self, Bucket, Key):
            if (Bucket, Key) not in objects:
                raise RuntimeError("AccessDenied")
            body = objects[(Bucket, Key)]
            return {
                "ContentLength": len(body),
                "ContentType": "binary/octet-stream",
                "Body": io.BytesIO(body),
            }

    monkeypatch.setattr(table_upload, "_s3_client", FakeS3())
    api = FakeJudgment()

    result = DatasetFactory(api, "p1", "proj").upload_table(
        "s3://bench/corpus.parquet",
        "corpus",
        file_columns=["screenshot"],
        inline_file_columns=["trajectory"],
        name_column="sample_id",
        source_columns=False,
    )

    assert result is not None
    assert [(f.row, f.source, f.error) for f in result.failures] == [
        (2, "/etc/passwd", "A path in an S3 table must stay inside its bucket")
    ]
    assert api.datasets["corpus"]["schema"]["properties"] == {
        "sample_id": {"type": "string"},
        "steps": {"type": "number"},
        "trajectory": {"type": "file"},
        "screenshot": {"type": "file", "nullable": True},
    }
    first, second = _rows(api, "corpus")
    assert api.stored(first["trajectory"]) == (
        "t1.json",
        "application/json",
        table["trajectory"][0].as_py().encode(),
    )
    assert api.stored(first["screenshot"]) == ("t1#v2.png", "image/png", b"shot-1")
    assert second["screenshot"] is None


def test_existing_dataset_is_refused_before_any_file_is_stored(tmp_path):
    (tmp_path / "a.txt").write_text("a")
    (tmp_path / "cases.jsonl").write_text('{"doc": "a.txt"}\n')
    api = FakeJudgment(existing=("cases",))

    with pytest.raises(ValueError, match="already exists"):
        DatasetFactory(api, "p1", "proj").upload_table(
            str(tmp_path / "cases.jsonl"), "cases", file_columns=["doc"]
        )
    assert api.objects == {}


def test_csv_inline_cell_larger_than_the_csv_module_default_is_stored(tmp_path):
    trajectory = json.dumps({"steps": ["x" * 200_000]})
    (tmp_path / "corpus.csv").write_text(
        "sample_id,trajectory\n" + 't1,"' + trajectory.replace('"', '""') + '"\n'
    )
    api = FakeJudgment()

    DatasetFactory(api, "p1", "proj").upload_table(
        str(tmp_path / "corpus.csv"),
        "corpus",
        inline_file_columns=["trajectory"],
        name_column="sample_id",
    )

    [row] = _rows(api, "corpus")
    assert api.stored(row["trajectory"]) == (
        "t1.json",
        "application/json",
        trajectory.encode(),
    )


def test_refused_uploads_stop_before_the_dataset_is_created(tmp_path):
    (tmp_path / "a.txt").write_text("a")
    (tmp_path / "cases.jsonl").write_text('{"doc": "a.txt"}\n')
    api = FakeJudgment(uploads_enabled=False)

    with pytest.raises(DatasetUploadsUnavailableError):
        DatasetFactory(api, "p1", "proj").upload_table(
            str(tmp_path / "cases.jsonl"), "cases", file_columns=["doc"]
        )
    assert api.datasets == {}


def test_row_column_keys_become_ids_of_the_rows_they_name(tmp_path):
    api = FakeJudgment(existing=("corpus",))
    # More rows than one page holds, so the keys span pages.
    api.datasets["corpus"]["examples"] = [
        {"example_id": f"row-t{n}", "data": {"sample_id": f"t{n}"}}
        for n in range(1, 151)
    ] + [{"example_id": "row-literal", "data": {"sample_id": '["t3"]'}}]
    (tmp_path / "questions.jsonl").write_text(
        '{"question": "q1", "gold": ["t1", "t150"]}\n'
        '{"question": "q2", "gold": "[\\"t2\\"]"}\n'
        '{"question": "q3", "gold": null}\n'
        '{"question": "q4", "gold": "[\\"t3\\"]"}\n'
        '{"question": "q5", "gold": ["t3"]}\n'
    )
    factory = DatasetFactory(api, "p1", "proj")

    factory.upload_table(
        str(tmp_path / "questions.jsonl"),
        "questions",
        row_columns={"gold": ("corpus", "sample_id")},
    )
    (tmp_path / "unknown.jsonl").write_text('{"question": "q4", "gold": ["t999"]}\n')
    with pytest.raises(ValueError) as unknown:
        factory.upload_table(
            str(tmp_path / "unknown.jsonl"),
            "unknown",
            row_columns={"gold": ("corpus", "sample_id")},
        )

    assert api.datasets["questions"]["schema"]["properties"]["gold"] == {
        "type": "dataset_rows",
        "dataset_id": "id-corpus",
        "nullable": True,
    }
    assert [row["gold"] for row in _rows(api, "questions")] == [
        ["row-t1", "row-t150"],
        ["row-t2"],
        None,
        ["row-literal"],
        ["row-t3"],
    ]
    assert str(unknown.value) == (
        "'t999' in column 'gold' names no row of dataset 'corpus' by sample_id."
    )
    assert "unknown" not in api.datasets
    with pytest.raises(ValueError, match="Dataset 'missing' was not found."):
        factory.upload_table(
            str(tmp_path / "unknown.jsonl"),
            "unknown",
            row_columns={"gold": ("missing", "sample_id")},
        )
    with pytest.raises(ValueError, match="the dataset this upload replaces"):
        factory.upload_table(
            str(tmp_path / "questions.jsonl"),
            "corpus",
            row_columns={"gold": ("corpus", "sample_id")},
            overwrite=True,
        )


def test_atif_trajectories_become_conversation_snapshots(tmp_path):
    trajectory = {
        "schema_version": "ATIF-v1.2",
        "agent": {
            "name": "claw",
            "model_name": "m1",
            "tool_definitions": [
                {"name": "exec", "description": None, "parameters": {"type": "object"}}
            ],
        },
        "steps": [
            {
                # No timestamp before the first one: placed just before it.
                "step_id": 1,
                "source": "user",
                "message": "Find the file",
            },
            {
                "step_id": 2,
                "timestamp": "2026-05-25T11:50:20.000Z",
                "source": "agent",
                "message": "",
                "reasoning_content": "List it first",
                "tool_calls": [
                    {
                        "tool_call_id": "c1",
                        "function_name": "exec",
                        "arguments": {"command": "ls"},
                    }
                ],
                "observation": {
                    "results": [{"source_call_id": "c1", "content": "a.md"}]
                },
                "metrics": {"prompt_tokens": 10, "cached_tokens": 4},
            },
            {
                # No timestamp: placed just after the step before.
                "step_id": 3,
                "source": "agent",
                "model_name": "m2",
                "message": "It is a.md",
            },
        ],
    }
    lines = [
        {"sample_id": "t1", "trajectory": json.dumps(trajectory)},
        {"sample_id": "t2", "trajectory": {"schema_version": "ATIF-v1.2", "steps": []}},
        {"sample_id": "t3", "trajectory": {"steps": []}},
        {"sample_id": "t4", "trajectory": None},
    ]
    (tmp_path / "corpus.jsonl").write_text(
        "\n".join(json.dumps(line) for line in lines)
    )
    api = FakeJudgment()

    result = DatasetFactory(api, "p1", "proj").upload_table(
        str(tmp_path / "corpus.jsonl"),
        "corpus",
        conversation_columns=["trajectory"],
    )

    assert result is not None
    assert (result.conversations, result.files) == (1, 0)
    assert [(f.row, f.source, f.error) for f in result.failures] == [
        (3, "trajectory", "Not an ATIF trajectory (no ATIF schema_version)")
    ]
    assert api.datasets["corpus"]["schema"]["properties"]["trajectory"] == {
        "type": "conversation",
        "nullable": True,
    }
    [conversation_id] = api.snapshots
    assert [row["trajectory"] for row in _rows(api, "corpus")] == [
        conversation_id,
        None,
        None,
        None,
    ]
    user = {
        "type": "message",
        "role": "user",
        "content": [{"type": "text", "text": "Find the file"}],
    }
    assert api.snapshots[conversation_id] == {
        "conversation_id": conversation_id,
        "items": [
            user,
            {"type": "reasoning", "text": "List it first"},
            {
                "type": "message",
                "role": "assistant",
                "content": [{"type": "text", "text": ""}],
            },
            {
                "type": "tool_call",
                "name": "exec",
                "arguments": {"command": "ls"},
                "call_id": "c1",
            },
            {
                "type": "tool_result",
                "output": [{"type": "text", "text": "a.md"}],
                "call_id": "c1",
            },
            {
                "type": "message",
                "role": "assistant",
                "content": [{"type": "text", "text": "It is a.md"}],
            },
        ],
        "calls": [
            {
                "call": {
                    "metadata": {"atif_step_id": 2},
                    "model": "m1",
                    "tools": [{"name": "exec", "parameters": {"type": "object"}}],
                    "usage": {
                        "cache_read_input_tokens": 4,
                        "non_cached_input_tokens": 6,
                    },
                },
                "input": [0],
                "output": [1, 2, 3],
                "started_at": "2026-05-25T11:50:19.999Z",
                "observed_at": "2026-05-25T11:50:20.000Z",
            },
            {
                "call": {
                    "metadata": {"atif_step_id": 3},
                    "model": "m2",
                    "tools": [{"name": "exec", "parameters": {"type": "object"}}],
                },
                "input": [0, 1, 2, 3, 4],
                "output": [5],
                "started_at": "2026-05-25T11:50:20.000Z",
                "observed_at": "2026-05-25T11:50:20.001Z",
            },
        ],
    }


def test_atif_subagent_references_fail_only_the_affected_cells(tmp_path):
    ref = [{"trajectory_path": "worker.json"}]

    def row(result):
        return {
            "trajectory": {
                "schema_version": "ATIF-v1.7",
                "agent": {"name": "parent", "version": "1"},
                "steps": [
                    {
                        "step_id": 1,
                        "source": "agent",
                        "message": "",
                        "tool_calls": [
                            {
                                "tool_call_id": "c1",
                                "function_name": "delegate",
                                "arguments": {},
                            }
                        ],
                        "observation": {
                            "results": [{"source_call_id": "c1", **result}]
                        },
                    },
                    {"step_id": 2, "source": "agent", "message": "Done"},
                ],
            }
        }

    rows = [
        row({"subagent_trajectory_ref": ref}),
        row({"subagent_trajectory_ref": ref, "content": "Summary"}),
        row({"subagent_trajectory_ref": [], "content": "Result"}),
    ]
    path = tmp_path / "traces.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in rows))
    api = FakeJudgment()
    result = DatasetFactory(api, "p1", "proj").upload_table(
        str(path), "traces", conversation_columns=["trajectory"]
    )

    assert result is not None
    assert [(f.row, f.error) for f in result.failures] == [
        (1, "Subagent trajectories are not supported yet"),
        (2, "Subagent trajectories are not supported yet"),
    ]
    [conversation_id] = api.snapshots
    assert [r["trajectory"] for r in _rows(api, "traces")] == [
        None,
        None,
        conversation_id,
    ]
