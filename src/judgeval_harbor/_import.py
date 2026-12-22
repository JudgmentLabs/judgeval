"""Send trials that already finished: ``judgeval harbor import``."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Iterator, Optional

from judgeval_harbor._trials import trial_traces
from judgeval_harbor._upload import UploadError

Send = Callable[[list[dict[str, Any]]], None]


def import_trials(
    folder: Path, labels: dict[str, Any], send: Optional[Send]
) -> tuple[int, int]:
    """Send every finished trial under ``folder``, or only list them when
    ``send`` is None. Returns how many were found, and how many
    trials failed or folders could not be read.

    Raises ``UploadError`` when nothing can be sent, such as with a wrong key.
    """
    found = failed = 0
    unreadable: list[Path] = []
    for trial in _trial_folders(folder, unreadable):
        found += 1
        try:
            result_path = trial / "result.json"
            if (
                result_path.is_file()
                and json.loads(result_path.read_text())["finished_at"]
            ):
                _import_trial(trial, labels, send)
            else:
                print(f"running, skipped: {trial}")
        except Exception as error:
            failed += 1
            print(f"failed: {trial}: {error}")
            if send and isinstance(error, UploadError):
                # Fails too, and ends the import, unless only this trial is refused.
                send([])
    return found, failed + len(unreadable)


def _trial_folders(folder: Path, unreadable: list[Path]) -> Iterator[Path]:
    """The trials in ``folder``. Never looks inside one, where the agent could
    have saved files that pass for another trial."""
    if _is_trial(folder):
        yield folder
        return
    try:
        children = sorted(folder.iterdir())
    except OSError as error:
        print(f"cannot be read, skipped: {folder}: {error.strerror}")
        unreadable.append(folder)
        return
    for child in children:
        if child.is_dir() and not child.is_symlink():
            yield from _trial_folders(child, unreadable)


def _is_trial(folder: Path) -> bool:
    """Harbor names the trial in the config it writes there. A job's has no such name."""
    try:
        config = json.loads((folder / "config.json").read_text())
    except (OSError, ValueError):
        return False
    return isinstance(config, dict) and "trial_name" in config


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
