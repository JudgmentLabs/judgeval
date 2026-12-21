"""Send trials that already finished: ``judgeval harbor import``."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Optional

from judgeval.integrations.harbor._trials import trial_traces
from judgeval.integrations.harbor._upload import UploadError

Send = Callable[[list[dict[str, Any]]], None]


def import_trials(
    folder: Path, labels: dict[str, Any], send: Optional[Send]
) -> tuple[int, int]:
    """Send every finished trial under ``folder``, or only list them when
    ``send`` is None. Returns how many were found, and how many of those failed.

    Raises ``UploadError`` when nothing can be sent, such as with a wrong key.
    """
    found = failed = 0
    for path in sorted(folder.rglob("result.json")):
        # An agent can save a result.json of its own among its artifacts.
        if path.is_symlink() or not path.with_name("config.json").is_file():
            continue
        try:
            result = json.loads(path.read_text())
            if not isinstance(result, dict) or "trial_name" not in result:
                continue  # The job's own result, not a trial's.
            found += 1
            if result.get("finished_at"):
                _import_trial(path.parent, labels, send)
            else:
                print(f"running, skipped: {path.parent}")
        except Exception as error:
            failed += 1
            print(f"failed: {path.parent}: {error}")
            if send and isinstance(error, UploadError):
                send(
                    []
                )  # Fails too, and ends the import, unless only this trial is refused.
    return found, failed


def _import_trial(folder: Path, labels: dict[str, Any], send: Optional[Send]) -> None:
    for spans in trial_traces(folder, labels):
        if send:
            send(spans)
        root = spans[0]["attributes"]
        print(
            f"{'sent' if send else 'would send'} {len(spans)} spans, "
            f"trace {spans[0]['traceId']}: {root['harbor.agent']} on "
            f"{root['harbor.task']}, reward {root.get('harbor.reward.reward')}"
            + (f", {root['harbor.exception']}" if root["harbor.exception"] else "")
        )
