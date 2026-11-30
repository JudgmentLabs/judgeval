"""Test environments kept as files: ``.judgment/environments/<name>.json``.

The file name is the environment's name. The file holds the definition's
``tools`` and ``seed``, and may hold a ``description``:

    {
      "description": "Ticket filing is down.",
      "tools": {"create_ticket": [{"return": {"error": "service unavailable"}}]},
      "seed": {"orders": []}
    }

``judgeval test env push`` publishes the files and ``judgeval test env pull``
writes one for each environment the project has. A published version never
changes: pushing a definition that differs from the latest version adds the
next version, and cases keep the version they name until you change them.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

from judgeval.testing._runner import CONFIG_DIR, RunnerError

if TYPE_CHECKING:
    from judgeval import Judgeval

ENVIRONMENTS_DIR = f"{CONFIG_DIR}/environments"
DEFINITION_KEYS = ("tools", "seed")


def _read(path: Path) -> Tuple[Optional[str], Dict[str, Any]]:
    """An environment file's description and definition."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise RunnerError(f"{path} is not valid JSON: {error}") from error
    if not isinstance(data, dict):
        raise RunnerError(f"{path} must hold a JSON object.")
    if unknown := sorted(set(data) - {"description", *DEFINITION_KEYS}):
        raise RunnerError(
            f"{path} has keys a test environment does not take: {', '.join(unknown)}. "
            'It takes "tools", "seed" and "description".'
        )
    description = data.get("description")
    if description is not None and not isinstance(description, str):
        raise RunnerError(f'{path}: "description" must be text.')
    return description, {key: data[key] for key in DEFINITION_KEYS if key in data}


def _latest_versions(client: Judgeval) -> Dict[str, int]:
    listing = client.test_environments.list()["test_environments"]
    return {environment["name"]: environment["version"] for environment in listing}


def push(client: Judgeval, root: Path, names: List[str]) -> List[str]:
    """Publish the environment files, or only those named. Returns a line for each."""
    folder = root / ENVIRONMENTS_DIR
    files = {path.stem: path for path in sorted(folder.glob("*.json"))}
    if missing := [name for name in names if name not in files]:
        raise RunnerError(f"No file in {ENVIRONMENTS_DIR}/ for: {', '.join(missing)}.")
    if not files:
        raise RunnerError(
            f"No environment files in {ENVIRONMENTS_DIR}/. "
            "Add <name>.json there, or run `judgeval test env pull`."
        )
    latest = _latest_versions(client)
    lines = []
    for name in names or files:
        description, definition = _read(files[name])
        version = latest.get(name)
        if version is None:
            created = client.test_environments.create(name, definition, description)
            lines.append(f"{name}@{created['version']} created")
        elif client.test_environments.get(name, version)["definition"] == definition:
            lines.append(f"{name}@{version} unchanged")
        else:
            added = client.test_environments.add_version(name, definition, description)
            lines.append(
                f"{name}@{added['version']} added; cases that name "
                f"{name}@{version} stay on it until you change them"
            )
    return lines


def pull(client: Judgeval, root: Path) -> List[str]:
    """Write a file for the latest version of each environment. Never replaces a file."""
    folder = root / ENVIRONMENTS_DIR
    folder.mkdir(parents=True, exist_ok=True)
    lines = []
    for name, version in _latest_versions(client).items():
        path = folder / f"{name}.json"
        if path.exists():
            lines.append(
                f"{name}@{version} skipped: {ENVIRONMENTS_DIR}/{path.name} exists"
            )
            continue
        environment = client.test_environments.get(name, version)
        description = environment.get("description")
        data = {
            **({"description": description} if description else {}),
            **environment["definition"],
        }
        path.write_text(
            json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        lines.append(f"{name}@{version} written to {ENVIRONMENTS_DIR}/{path.name}")
    return lines
