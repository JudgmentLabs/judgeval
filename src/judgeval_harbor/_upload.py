"""Send spans to Judgment over OTLP."""

from __future__ import annotations

import gzip
import json
import os
import time
from typing import Any, Optional

import httpx

DEFAULT_API_URL = "https://api.judgmentlabs.ai"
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

# Other request errors, such as a malformed URL, are mistakes in the settings.
OUTAGES = (httpx.NetworkError, httpx.TimeoutException, httpx.RemoteProtocolError)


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


class Uploader:
    """Sends spans to one project, with the credentials in the environment."""

    def __init__(self, project_name: str):
        api_key = os.environ.get("JUDGMENT_API_KEY")
        organization_id = os.environ.get("JUDGMENT_ORG_ID")
        if not api_key or not organization_id:
            raise UploadError(
                "JUDGMENT_API_KEY and JUDGMENT_ORG_ID must be set", outage=False
            )
        self._client = httpx.Client(
            base_url=os.environ.get("JUDGMENT_API_URL") or DEFAULT_API_URL,
            headers={
                "Authorization": f"Bearer {api_key}",
                "X-Organization-Id": organization_id,
                "Content-Type": "application/json",
            },
            timeout=TIMEOUT_SECONDS,
        )
        self._project_name = project_name
        self._project_id: Optional[str] = None

    def send(self, spans: list[dict[str, Any]]) -> None:
        """Sends one trace, whose root is first. Raises ``UploadError``."""
        if self._project_id is None:
            self._project_id = self._resolve_project()
        headers = {"Content-Encoding": "gzip", "X-Project-Id": self._project_id}
        for batch in _batches(spans):
            body = (
                f'{{"resourceSpans":[{{"resource":{json.dumps(RESOURCE)},'
                f'"scopeSpans":[{{"spans":[{",".join(batch)}]}}]}}]}}'
            )
            self._post("/otel/v1/traces", gzip.compress(body.encode()), headers)

    def _resolve_project(self) -> str:
        """The project's id. Judgment creates the project if it is new."""
        body = json.dumps({"project_name": self._project_name}).encode()
        response = self._post("/v1/projects/resolve/", body)
        try:
            return str(response.json()["project_id"])
        except (ValueError, KeyError, TypeError) as error:
            raise UploadError(
                f"unexpected reply: {response.text[:500]}", outage=False
            ) from error

    def _post(
        self, path: str, body: bytes, headers: Optional[dict[str, str]] = None
    ) -> httpx.Response:
        """Waits and tries again while Judgment is limiting the rate."""
        # From the root of the host, as in judgeval, even if the base has a path.
        url = self._client.base_url.join(path)
        for attempt in range(1, ATTEMPTS + 1):
            try:
                response = self._client.post(url, content=body, headers=headers)
            except Exception as error:
                raise UploadError(repr(error), isinstance(error, OUTAGES)) from error
            # A redirect is not followed, so it did not store anything either.
            if response.is_success:
                return response
            limited = response.status_code == 429
            if not limited or attempt == ATTEMPTS:
                break
            wait = response.headers.get("Retry-After", "")
            time.sleep(min(int(wait) if wait.isdecimal() else 1, MAX_WAIT_SECONDS))
        raise UploadError(
            f"{response.status_code} {response.text[:500]}",
            outage=limited or response.status_code >= 500,
        )
