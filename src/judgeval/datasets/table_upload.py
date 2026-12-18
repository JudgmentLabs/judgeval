"""Upload a CSV, TSV, JSON, JSONL or Parquet table as a dataset.

Columns named as file columns hold links (`s3://`, `https://` or a local
path); each linked file is read here, with the caller's own credentials, and
copied into Judgment's storage, and its cell becomes the stored object's id.
Columns named as inline file columns hold the content itself, such as a JSON
trajectory, which is stored as one file per cell so rows stay small. Judgment
never reads the caller's buckets, and the dataset keeps no link to them.
Columns named as row columns hold keys of rows in another dataset of the
project, such as gold sample IDs, and become references to those rows.
Columns named as conversation columns hold agent trajectories (ATIF), each
frozen as a conversation snapshot that opens in the conversation view.
"""

from __future__ import annotations

import csv
import datetime
import decimal
import hashlib
import io
import json
import math
import mimetypes
import os
import posixpath
import threading
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from functools import partial
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple
from urllib.parse import urljoin, urlparse

from judgeval.data.example import Example
from judgeval.datasets.atif import atif_snapshot, is_atif
from judgeval.datasets.dataset import Dataset
from judgeval.datasets.dataset_factory import (
    DATASET_OBJECT_MAX_BYTES,
    DatasetUploadsUnavailableError,
    upload_dataset_object,
)
from judgeval.exceptions import JudgmentAPIError
from judgeval.internal.api import JudgmentSyncClient
from judgeval.internal.api.models import OfflineDatasetPageResponseMetadataNextCursor

TABLE_EXTENSIONS = (".csv", ".tsv", ".json", ".jsonl", ".parquet")


@dataclass
class UploadFailure:
    """A cell whose file could not be stored; the cell is left empty."""

    row: int
    """1-based row number in the source table."""
    column: str
    source: str
    """The link, or a description of the inline value."""
    error: str


@dataclass
class UploadResult:
    """What `DatasetFactory.upload_table` did."""

    dataset: Dataset
    rows: int
    files: int
    """Distinct files stored; identical bytes are stored once."""
    failures: List[UploadFailure] = field(default_factory=list)
    conversations: int = 0
    """Trajectories stored as conversation snapshots."""


class _Content:
    """Bytes to store, with the name and type they are stored under."""

    __slots__ = ("data", "filename", "content_type")

    def __init__(self, data: bytes, filename: str, content_type: str):
        self.data = data
        self.filename = filename
        self.content_type = content_type


# Reading the source table -------------------------------------------------


def _source_bytes(source: str) -> bytes:
    if source.startswith("s3://"):
        return _read_s3(source).data
    if source.startswith(("https://", "http://")):
        return _read_http(source, cap=None).data
    with open(source, "rb") as handle:
        return handle.read()


def read_table(source: str) -> List[Dict[str, Any]]:
    """Read a table into rows, as the web upload does.

    `source` is a local path, an `s3://` URL (read with the caller's AWS
    credentials) or an `https://` URL; its extension says its format. CSV
    and TSV cells are text, so each column is typed as a whole: numbers or
    booleans when every filled cell reads as one, JSON when every filled
    cell is a JSON object or array, otherwise strings. A row missing a
    column gets null there.

    Raises:
        ValueError: If the format is unknown or the table has no rows.
    """
    if source.startswith("s3://"):
        path = _s3_location(source)[1]
    elif "://" in source:
        path = urlparse(source).path
    else:
        path = source
    extension = os.path.splitext(path.lower())[1]
    if extension not in TABLE_EXTENSIONS:
        raise ValueError(
            f"Cannot read {source}: give a {', '.join(TABLE_EXTENSIONS)} file."
        )
    # Whatever stops the table from being read (a network or S3 error, a
    # malformed CSV) is reported as the table being unreadable.
    try:
        data = _source_bytes(source)
        if extension == ".parquet":
            rows = _parse_parquet(data)
        elif extension in (".csv", ".tsv"):
            rows = _parse_delimited(
                data.decode("utf-8-sig"), "\t" if extension == ".tsv" else ","
            )
        elif extension == ".jsonl":
            rows = [
                json.loads(line) for line in data.decode().splitlines() if line.strip()
            ]
        else:
            rows = json.loads(data)
            if not isinstance(rows, list):
                raise ValueError("A JSON file must hold an array of objects.")
    except (ValueError, ImportError):
        raise
    except Exception as error:
        raise ValueError(f"Cannot read {source}: {error}") from error
    if not rows:
        raise ValueError(f"{source} has no rows.")
    for number, row in enumerate(rows, 1):
        if not isinstance(row, dict):
            raise ValueError(f"Row {number} is not an object.")
    columns = list(dict.fromkeys(name for row in rows for name in row))
    return [{name: row.get(name) for name in columns} for row in rows]


def _parse_delimited(text: str, delimiter: str) -> List[Dict[str, Any]]:
    # The csv module's default field limit (128 KiB) is below what an inline
    # file column may hold. The limit is process-wide, so only ever raise it.
    csv.field_size_limit(max(csv.field_size_limit(), 2 * DATASET_OBJECT_MAX_BYTES))
    reader = csv.DictReader(io.StringIO(text), delimiter=delimiter)
    # A column with no name, such as the index pandas writes, is dropped.
    columns = [name for name in reader.fieldnames or [] if name]
    repeated = next((name for name in columns if columns.count(name) > 1), None)
    if repeated is not None:
        raise ValueError(f"The header names column '{repeated}' more than once.")
    cells = [row for row in reader if any(row.values())]
    converters = {
        name: _cell_converter([row.get(name) or "" for row in cells])
        for name in columns
    }
    return [
        {name: converters[name](row.get(name) or "") for name in columns}
        for row in cells
    ]


def _cell_converter(cells: Sequence[str]) -> Callable[[str], Any]:
    filled = [cell for cell in cells if cell != ""]
    if not filled:
        return lambda cell: cell

    def typed(convert: Callable[[str], Any]) -> Callable[[str], Any]:
        return lambda cell: None if cell == "" else convert(cell)

    if all(_number(cell) is not None for cell in filled):
        return typed(_number)
    if all(cell in ("true", "false") for cell in filled):
        return typed(lambda cell: cell == "true")
    if all(_json_container(cell) is not None for cell in filled):
        return typed(json.loads)
    return lambda cell: cell


def _number(cell: str) -> Optional[float]:
    """The number a cell spells exactly, such as 3 or 2.5, else None."""
    try:
        value = int(cell)
        return value if str(value) == cell else None
    except ValueError:
        pass
    try:
        number = float(cell)
    except ValueError:
        return None
    return number if math.isfinite(number) and repr(number) == cell else None


def _json_container(cell: str) -> Optional[Any]:
    if not cell.lstrip().startswith(("{", "[")):
        return None
    try:
        return json.loads(cell)
    except ValueError:
        return None


def _parse_parquet(data: bytes) -> List[Dict[str, Any]]:
    try:
        import pyarrow.parquet as pq  # type: ignore[import-untyped]
    except ImportError as error:
        raise ImportError(
            "Reading Parquet needs pyarrow: pip install 'judgeval[parquet]'"
        ) from error
    rows = pq.read_table(io.BytesIO(data)).to_pylist()
    return [_json_value(row) for row in rows]


def _json_value(value: Any) -> Any:
    """A Parquet value as JSON keeps it: timestamps as ISO strings, bytes as
    text when they are UTF-8, and NaN or Infinity as strings."""
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, decimal.Decimal):
        return str(value)
    if isinstance(value, (datetime.datetime, datetime.date, datetime.time)):
        return value.isoformat()
    if isinstance(value, datetime.timedelta):
        return value.total_seconds()
    if isinstance(value, (bytes, bytearray)):
        try:
            return bytes(value).decode("utf-8")
        except UnicodeDecodeError:
            return list(value)
    if isinstance(value, dict):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    return value


# Reading linked files ---------------------------------------------------


_s3_client: Any = None
_s3_lock = threading.Lock()


def _s3() -> Any:
    global _s3_client
    with _s3_lock:
        if _s3_client is None:
            try:
                import boto3
            except ImportError as error:
                raise ImportError(
                    "Reading s3:// links needs boto3: pip install 'judgeval[s3]'"
                ) from error
            _s3_client = boto3.client("s3")
        return _s3_client


def _content_type(filename: str, reported: Optional[str]) -> str:
    if reported and reported.split(";")[0] not in (
        "binary/octet-stream",
        "application/octet-stream",
    ):
        return reported
    return mimetypes.guess_type(filename)[0] or "application/octet-stream"


def _too_large(size: int) -> ValueError:
    return ValueError(f"{size} bytes is larger than the 25 MiB a file may hold")


def _s3_location(link: str) -> Tuple[str, str]:
    """The bucket and key of an s3:// link. S3 keys are not URL-encoded, so
    `#`, `?` and `%` are part of the key, not URL syntax."""
    bucket, _, key = link[len("s3://") :].partition("/")
    return bucket, key


def _read_s3(link: str, cap: Optional[int] = None) -> _Content:
    bucket, key = _s3_location(link)
    response = _s3().get_object(Bucket=bucket, Key=key)
    if cap is not None and response["ContentLength"] > cap:
        response["Body"].close()
        raise _too_large(response["ContentLength"])
    filename = os.path.basename(key) or bucket
    return _Content(
        response["Body"].read(),
        filename,
        _content_type(filename, response.get("ContentType")),
    )


def _read_http(link: str, cap: Optional[int]) -> _Content:
    import httpx

    with httpx.stream("GET", link, follow_redirects=True, timeout=60) as response:
        response.raise_for_status()
        chunks: List[bytes] = []
        size = 0
        for chunk in response.iter_bytes():
            size += len(chunk)
            if cap is not None and size > cap:
                raise _too_large(size)
            chunks.append(chunk)
        filename = os.path.basename(urlparse(link).path) or "file"
        return _Content(
            b"".join(chunks),
            filename,
            _content_type(filename, response.headers.get("content-type")),
        )


def _without_query(link: str) -> str:
    """A web link without its query and fragment, so a presigned URL's
    signature is not kept in the dataset."""
    if link.startswith(("https://", "http://")):
        return link.split("#", 1)[0].split("?", 1)[0]
    return link


def _resolve_link(link: str, source: str) -> str:
    """Where a link in the table at `source` points.

    A relative link is resolved against the table's own location, so a
    remote table never reads files on this machine.
    """
    if link.startswith(("s3://", "https://", "http://")):
        return link
    if "://" in link:
        raise ValueError("Links must be s3://, https:// or a path")
    if source.startswith(("https://", "http://")):
        resolved = urljoin(source, link)
        if not resolved.startswith(("https://", "http://")):
            raise ValueError("A link in a web table must be a web address")
        return resolved
    if source.startswith("s3://"):
        bucket, table_key = _s3_location(source)
        key = posixpath.normpath(posixpath.join(posixpath.dirname(table_key), link))
        if key.startswith("..") or link.startswith("/"):
            raise ValueError("A path in an S3 table must stay inside its bucket")
        return f"s3://{bucket}/{key}"
    return os.path.join(
        os.path.dirname(os.path.abspath(source)), os.path.expanduser(link)
    )


def _read_link(link: str, source: str) -> _Content:
    resolved = _resolve_link(link, source)
    if resolved.startswith("s3://"):
        return _read_s3(resolved, DATASET_OBJECT_MAX_BYTES)
    if resolved.startswith(("https://", "http://")):
        return _read_http(resolved, DATASET_OBJECT_MAX_BYTES)
    size = os.path.getsize(resolved)
    if size > DATASET_OBJECT_MAX_BYTES:
        raise _too_large(size)
    with open(resolved, "rb") as handle:
        filename = os.path.basename(resolved)
        return _Content(handle.read(), filename, _content_type(filename, None))


def _inline_content(value: Any, filename: str) -> _Content:
    if isinstance(value, str):
        if _json_container(value) is not None:
            return _Content(value.encode(), f"{filename}.json", "application/json")
        return _Content(value.encode(), f"{filename}.txt", "text/plain")
    data = json.dumps(value, ensure_ascii=False).encode()
    return _Content(data, f"{filename}.json", "application/json")


# Storing files and conversations ----------------------------------------


def _snapshot_conversation(
    client: JudgmentSyncClient, project_id: str, value: Any
) -> Optional[str]:
    """Store a trajectory cell as a conversation snapshot and return its
    conversation ID, or None for a trajectory with no steps."""
    trajectory = json.loads(value) if isinstance(value, str) else value
    if not is_atif(trajectory):
        raise ValueError("Not an ATIF trajectory (no ATIF schema_version)")
    snapshot = atif_snapshot(trajectory)
    if snapshot is None:
        return None
    try:
        client.post_projects_conversation_snapshots(project_id, snapshot)
    except JudgmentAPIError as error:
        # Like starting a file upload, these refusals apply to every cell.
        if error.status_code in (401, 403, 404):
            raise DatasetUploadsUnavailableError(
                f"Judgment refused conversation snapshots (HTTP "
                f"{error.status_code}): check the API key, and that dataset "
                "files are enabled for this organization."
            ) from error
        raise
    conversation_id: str = snapshot["conversation_id"]
    return conversation_id


class _Store:
    """Stores contents as dataset objects, once per distinct bytes."""

    def __init__(self, client: JudgmentSyncClient, project_id: str):
        self._client = client
        self._project_id = project_id
        self._lock = threading.Lock()
        self._by_sha256: Dict[str, Future[str]] = {}

    @property
    def stored(self) -> int:
        return sum(
            1
            for future in self._by_sha256.values()
            if future.done() and future.exception() is None
        )

    def put_from(self, read: Callable[[], _Content]) -> str:
        return self.put(read())

    def put(self, content: _Content) -> str:
        digest = hashlib.sha256(content.data).hexdigest()
        with self._lock:
            future = self._by_sha256.get(digest)
            owner = future is None
            if future is None:
                future = Future()
                self._by_sha256[digest] = future
        if owner:
            try:
                stored = upload_dataset_object(
                    self._client,
                    self._project_id,
                    content.data,
                    content.filename,
                    content.content_type,
                )
                future.set_result(stored["id"])
            except BaseException as error:
                future.set_exception(error)
        return future.result()


# The upload -------------------------------------------------------------


def _column_schema(values: Sequence[Any]) -> Dict[str, Any]:
    """A column's schema from its values: one scalar type, nullable when a
    value is null, or any JSON value when the types are mixed or nested."""
    types = set()
    for value in values:
        if value is None:
            continue
        if isinstance(value, bool):
            types.add("boolean")
        elif isinstance(value, (int, float)):
            types.add("number")
        elif isinstance(value, str):
            types.add("string")
        else:
            types.add("json")
    if len(types) != 1 or "json" in types:
        return {}
    schema: Dict[str, Any] = {"type": types.pop()}
    if any(value is None for value in values):
        schema["nullable"] = True
    return schema


def _row_references(
    client: JudgmentSyncClient,
    project_id: str,
    rows: List[Dict[str, Any]],
    column: str,
    dataset: str,
    key_column: str,
) -> Dict[str, Any]:
    """Replace a column's keys with the IDs of the rows of `dataset` whose
    `key_column` holds them, and return the column's schema.

    A cell may hold one key or a list of keys; an empty cell stays null.

    Raises:
        ValueError: If the dataset is missing, a key names no row, or names
            several.
    """
    row_ids: Dict[str, List[str]] = {}
    dataset_id = ""
    cursor: Optional[OfflineDatasetPageResponseMetadataNextCursor] = None
    while True:
        try:
            page = client.get_projects_datasets_by_dataset_identifier_page(
                project_id,
                dataset,
                limit="100",
                cursor_created_at=cursor["created_at"] if cursor else None,
                cursor_example_id=cursor["example_id"] if cursor else None,
            )
        except JudgmentAPIError as error:
            if error.status_code == 404:
                raise ValueError(f"Dataset '{dataset}' was not found.") from error
            raise
        dataset_id = page["dataset"]["dataset_id"]
        for entry in page["entries"]:
            key = entry["example"]["data"].get(key_column)
            if key not in (None, ""):
                row_ids.setdefault(str(key), []).append(entry["example"]["example_id"])
        cursor = page["metadata"]["nextCursor"]
        if not page["metadata"]["hasMore"] or cursor is None:
            break

    nullable = False
    for row in rows:
        cell = row[column]
        if cell in ("", None):
            row[column] = None
            nullable = True
            continue
        # A CSV column that mixes single keys and JSON lists stays text, so a
        # list is read from each cell on its own, unless the text is itself a key.
        if isinstance(cell, str) and cell not in row_ids:
            parsed = _json_container(cell)
            if isinstance(parsed, list):
                cell = parsed
        keys = cell if isinstance(cell, list) else [cell]
        ids = []
        for key in keys:
            matches = row_ids.get(str(key), [])
            if len(matches) != 1:
                problem = "no row" if not matches else f"{len(matches)} rows"
                raise ValueError(
                    f"'{key}' in column '{column}' names {problem} of "
                    f"dataset '{dataset}' by {key_column}."
                )
            ids.append(matches[0])
        row[column] = ids
    schema: Dict[str, Any] = {"type": "dataset_rows", "dataset_id": dataset_id}
    if nullable:
        schema["nullable"] = True
    return schema


def upload_table(
    client: JudgmentSyncClient,
    project_id: str,
    project_name: str,
    source: str,
    name: str,
    *,
    file_columns: Sequence[str] = (),
    inline_file_columns: Sequence[str] = (),
    row_columns: Optional[Mapping[str, Tuple[str, str]]] = None,
    conversation_columns: Sequence[str] = (),
    name_column: Optional[str] = None,
    source_columns: bool = True,
    overwrite: bool = False,
    concurrency: int = 8,
    batch_size: int = 100,
) -> UploadResult:
    """Create a dataset from a table, storing the files its columns name.

    See `DatasetFactory.upload_table`.
    """
    from judgeval.datasets.dataset_factory import DatasetFactory

    rows = read_table(source)
    columns = list(rows[0])
    row_columns = dict(row_columns or {})
    for column in [
        *file_columns,
        *inline_file_columns,
        *row_columns,
        *conversation_columns,
        *([name_column] if name_column else []),
    ]:
        if column not in columns:
            raise ValueError(f"{source} has no column '{column}'.")
    overlap = set(file_columns) & set(inline_file_columns)
    if overlap:
        raise ValueError(
            f"'{sorted(overlap)[0]}' cannot be both a file and an inline file column."
        )
    file_overlap = (set(file_columns) | set(inline_file_columns)) & set(row_columns)
    if file_overlap:
        raise ValueError(
            f"'{sorted(file_overlap)[0]}' cannot be both a file and a row column."
        )
    if len(set(conversation_columns)) > 1:
        raise ValueError("A dataset may have only one conversation column.")
    conversation_overlap = set(conversation_columns) & (
        set(file_columns) | set(inline_file_columns) | set(row_columns)
    )
    if conversation_overlap:
        raise ValueError(
            f"'{sorted(conversation_overlap)[0]}' cannot be both a conversation "
            "column and a file or row column."
        )
    source_names = {
        column: f"{column}_source" for column in file_columns if source_columns
    }
    taken = [n for n in source_names.values() if n in columns]
    if taken:
        raise ValueError(
            f"{source} already has a column '{taken[0]}'; pass "
            "--no-source-columns or rename it."
        )

    factory = DatasetFactory(client, project_id, project_name)
    existing = next((info for info in factory.list() or [] if info.name == name), None)
    if existing is not None and not overwrite:
        raise ValueError(
            f"Dataset '{name}' already exists. Pass overwrite=True to replace it."
        )
    if existing is not None and existing.test_config_count:
        raise ValueError(
            f"Dataset '{name}' is used by {int(existing.test_config_count)} test "
            "config(s), so it cannot be replaced. Upload under another name."
        )

    # Resolve row references before storing any file, so a bad key fails fast.
    row_schemas = {
        column: _row_references(client, project_id, rows, column, dataset, key_column)
        for column, (dataset, key_column) in row_columns.items()
    }
    replaced = [
        column
        for column, schema in row_schemas.items()
        if existing is not None and schema["dataset_id"] == existing.dataset_id
    ]
    if replaced:
        raise ValueError(
            f"Column '{replaced[0]}' links to rows of '{name}', the dataset this "
            "upload replaces."
        )

    labels = [
        str(row[name_column])
        if name_column and row[name_column] not in (None, "")
        else f"row-{number}"
        for number, row in enumerate(rows, 1)
    ]

    # One job per distinct link, one per inline cell and one per trajectory.
    # Each job returns the stored object's or conversation's id; identical
    # bytes share one stored object.
    store = _Store(client, project_id)
    jobs: Dict[Tuple[str, str], Callable[[], Optional[str]]] = {}
    cells: List[Tuple[int, str, Tuple[str, str]]] = []
    for index, row in enumerate(rows):
        for column in file_columns:
            link = row[column]
            if source_columns:
                row[source_names[column]] = (
                    _without_query(str(link)) if link not in ("", None) else None
                )
            if link in ("", None):
                row[column] = None
                continue
            key = ("link", str(link))
            jobs.setdefault(
                key, partial(store.put_from, partial(_read_link, str(link), source))
            )
            cells.append((index, column, key))
        for column in inline_file_columns:
            value = row[column]
            if value in ("", None):
                row[column] = None
                continue
            key = ("inline", f"{index}:{column}")
            filename = (
                labels[index]
                if len(inline_file_columns) == 1
                else f"{labels[index]}-{column}"
            )
            jobs[key] = partial(
                store.put_from, partial(_inline_content, value, filename)
            )
            cells.append((index, column, key))
        for column in conversation_columns:
            value = row[column]
            if value in ("", None):
                row[column] = None
                continue
            key = ("conversation", f"{index}:{column}")
            jobs[key] = partial(_snapshot_conversation, client, project_id, value)
            cells.append((index, column, key))

    results: Dict[Tuple[str, str], Any] = {}
    if jobs:
        from rich.progress import BarColumn, Progress, TaskProgressColumn, TextColumn

        with (
            Progress(
                TextColumn("[bold blue]{task.description}"),
                BarColumn(),
                TaskProgressColumn(),
            ) as progress,
            ThreadPoolExecutor(max_workers=concurrency) as pool,
        ):
            task = progress.add_task("Storing", total=len(jobs))
            futures = {pool.submit(job): key for key, job in jobs.items()}
            for future in as_completed(futures):
                error = future.exception()
                if isinstance(error, (ImportError, DatasetUploadsUnavailableError)):
                    # Every file would fail the same way: stop before any
                    # dataset is created.
                    pool.shutdown(wait=False, cancel_futures=True)
                    raise error
                results[futures[future]] = error if error else future.result()
                progress.advance(task)

    failures: List[UploadFailure] = []
    for index, column, key in cells:
        result = results[key]
        if isinstance(result, BaseException):
            failures.append(
                UploadFailure(
                    row=index + 1,
                    column=column,
                    source={"link": key[1], "inline": "inline value"}.get(
                        key[0], "trajectory"
                    ),
                    error=str(result) or type(result).__name__,
                )
            )
            rows[index][column] = None
        else:
            rows[index][column] = result

    ordered: List[str] = []
    for column in columns:
        ordered.append(column)
        if column in source_names:
            ordered.append(source_names[column])
    file_set = {*file_columns, *inline_file_columns}
    properties: Dict[str, Any] = {}
    for column in ordered:
        values = [row[column] for row in rows]
        if column in file_set:
            properties[column] = {"type": "file"}
            if any(value is None for value in values):
                properties[column]["nullable"] = True
        elif column in row_schemas:
            properties[column] = row_schemas[column]
        elif column in conversation_columns:
            properties[column] = {"type": "conversation"}
            if any(value is None for value in values):
                properties[column]["nullable"] = True
        else:
            properties[column] = _column_schema(values)

    examples = []
    for index, row in enumerate(rows):
        example = Example()
        for column in ordered:
            example._properties[column] = row[column]
        examples.append(example)

    dataset = factory.create(
        name,
        schema={"type": "object", "properties": properties},  # type: ignore[typeddict-item]
        overwrite=overwrite,
    )
    if dataset is None:
        raise ValueError(f"Project '{project_name}' was not found.")
    dataset.add_examples(examples, batch_size=batch_size)
    dataset.examples = examples
    conversations = sum(
        1
        for _, _, key in cells
        if key[0] == "conversation" and isinstance(results[key], str)
    )
    return UploadResult(
        dataset=dataset,
        rows=len(rows),
        files=store.stored,
        failures=failures,
        conversations=conversations,
    )
