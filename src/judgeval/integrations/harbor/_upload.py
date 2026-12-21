"""Send spans to Judgment over OTLP."""

from __future__ import annotations

import gzip
import json
import time
from typing import Any, Callable, Optional, TypeVar

import httpx

from judgeval.env import JUDGMENT_API_KEY, JUDGMENT_API_URL, JUDGMENT_ORG_ID
from judgeval.exceptions import JudgmentAPIError
from judgeval.internal.api import JudgmentSyncClient
from judgeval.utils.url import url_for

BATCH_BYTES = 8_000_000
ATTEMPTS = 5
MAX_WAIT_SECONDS = 10
TIMEOUT_SECONDS = 60

RESOURCE = {
    "attributes": [
        {"key": "service.name", "value": {"stringValue": "harbor-import"}},
        {"key": "deployment.environment.name", "value": {"stringValue": "harbor"}},
    ]
}

T = TypeVar("T")


class UploadError(Exception):
    """``outage`` means Judgment could not be reached or is overloaded, so other
    uploads would fail too."""

    def __init__(self, message: str, outage: bool):
        super().__init__(message)
        self.outage = outage


def otlp(span: dict[str, Any]) -> dict[str, Any]:
    def value(v: Any) -> dict[str, Any]:
        if isinstance(v, bool):
            return {"boolValue": v}
        if isinstance(v, int):
            return {"intValue": str(v)}
        return {"doubleValue": v} if isinstance(v, float) else {"stringValue": v}

    out = {
        "traceId": span["traceId"],
        "spanId": span["spanId"],
        "name": span["name"],
        "kind": 1,
        "startTimeUnixNano": str(span["begin"]),
        "endTimeUnixNano": str(span["finish"]),
        "attributes": [
            {"key": k, "value": value(v)}
            for k, v in span["attributes"].items()
            if v is not None
        ],
    }
    if span["parentSpanId"]:
        out["parentSpanId"] = span["parentSpanId"]
    if span.get("error"):
        out["status"] = {"code": 2, "message": span["error"]}
    return out


def _batches(spans: list[dict[str, Any]]) -> list[list[str]]:
    # Judges run when a root arrives, so the root goes last.
    batches: list[list[str]] = [[]]
    size = 0
    for span in spans[1:] + spans[:1]:
        encoded = json.dumps(otlp(span))
        if batches[-1] and size + len(encoded) > BATCH_BYTES:
            batches.append([])
            size = 0
        batches[-1].append(encoded)
        size += len(encoded)
    return batches


def _with_retries(call: Callable[[], T]) -> T:
    """Waits and tries again while Judgment is limiting the rate."""
    for attempt in range(1, ATTEMPTS + 1):
        try:
            return call()
        except JudgmentAPIError as error:
            limited = error.status_code == 429
            if limited and attempt < ATTEMPTS:
                time.sleep(min(error.retry_after_seconds or 1, MAX_WAIT_SECONDS))
                continue
            raise UploadError(
                str(error), outage=limited or error.status_code >= 500
            ) from error
        except httpx.TransportError as error:
            raise UploadError(repr(error), outage=True) from error
    raise AssertionError("unreachable")


class Uploader:
    """Sends spans to one project, with the credentials judgeval always uses."""

    def __init__(self, project_name: str):
        if not JUDGMENT_API_KEY or not JUDGMENT_ORG_ID or not JUDGMENT_API_URL:
            raise UploadError(
                "JUDGMENT_API_KEY and JUDGMENT_ORG_ID must be set", outage=False
            )
        self._client = JudgmentSyncClient(
            JUDGMENT_API_URL, JUDGMENT_API_KEY, JUDGMENT_ORG_ID
        )
        self._project_name = project_name
        self._project_id: Optional[str] = None

    def send(self, spans: list[dict[str, Any]]) -> None:
        """Sends one trace, whose root is first. Raises ``UploadError``."""
        # Not `resolve_project_id`, which hides why a lookup failed.
        project_id = self._project_id = (
            self._project_id
            or _with_retries(
                lambda: self._client.post_projects_resolve(
                    {"project_name": self._project_name}
                )
            )["project_id"]
        )
        for batch in _batches(spans):
            body = (
                f'{{"resourceSpans":[{{"resource":{json.dumps(RESOURCE)},'
                f'"scopeSpans":[{{"spans":[{",".join(batch)}]}}]}}]}}'
            )
            compressed = gzip.compress(body.encode())
            _with_retries(lambda: self._post(compressed, project_id))

    def _post(self, compressed: bytes, project_id: str) -> None:
        response = self._client.client.post(
            url_for("/otel/v1/traces", self._client.base_url),
            content=compressed,
            headers={
                "Content-Type": "application/json",
                "Content-Encoding": "gzip",
                "Authorization": f"Bearer {self._client.api_key}",
                "X-Organization-Id": self._client.organization_id,
                "X-Project-Id": project_id,
            },
            timeout=TIMEOUT_SECONDS,
        )
        if not response.is_success:
            retry_after = response.headers.get("Retry-After", "")
            raise JudgmentAPIError(
                response.status_code,
                response.text[:500],
                response,
                retry_after_seconds=int(retry_after)
                if retry_after.isdecimal()
                else None,
            )
