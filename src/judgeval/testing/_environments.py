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
``judgeval test env status`` compares the files with what is published,
without changing either.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, Iterable, Iterator, List, Optional, Tuple

from judgeval.testing._runner import CONFIG_DIR, RunnerError

if TYPE_CHECKING:
    from judgeval import Judgeval

ENVIRONMENTS_DIR = f"{CONFIG_DIR}/environments"
DEFINITION_KEYS = ("tools", "seed")
# The names Judgment accepts for a test environment.
NAME = re.compile(r"[a-z0-9][a-z0-9_-]{0,99}")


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


def _canonical(definition: Dict[str, Any]) -> str:
    """The definition as JSON text, so that ``true`` and ``1`` differ, as they do to Judgment."""
    return json.dumps(definition, sort_keys=True)


def _latest_versions(client: Judgeval) -> Dict[str, int]:
    listing = client.test_environments.list()["test_environments"]
    return {environment["name"]: environment["version"] for environment in listing}


def _published_as(
    client: Judgeval, name: str, version: int, definition: Dict[str, Any]
) -> Optional[Dict[str, Any]]:
    """The published version, if its definition is `definition`."""
    published: Dict[str, Any] = client.test_environments.get(name, version)
    if _canonical(published["definition"]) == _canonical(definition):
        return published
    return None


def _refuse_invalid_names(names: Iterable[str]) -> None:
    if invalid := [name for name in names if not NAME.fullmatch(name)]:
        raise RunnerError(
            f"Not names a test environment can have: {', '.join(invalid)}. A name "
            "starts with a lowercase letter or a digit, then lowercase letters, "
            "digits, '-' and '_', 100 characters at most. Rename the files."
        )


def push(client: Judgeval, root: Path, names: List[str]) -> Iterator[str]:
    """Publish the environment files, or only those named.

    Yields a line for each as it is published. Every file is read first, so a
    file that cannot be published stops the push before anything is sent.
    """
    folder = root / ENVIRONMENTS_DIR
    files = {path.stem: path for path in sorted(folder.glob("*.json"))}
    if missing := [name for name in names if name not in files]:
        raise RunnerError(f"No file in {ENVIRONMENTS_DIR}/ for: {', '.join(missing)}.")
    if not files:
        raise RunnerError(
            f"No environment files in {ENVIRONMENTS_DIR}/. "
            "Add <name>.json there, or run `judgeval test env pull`."
        )
    chosen = list(dict.fromkeys(names or files))
    _refuse_invalid_names(chosen)
    entries = {name: _read(files[name]) for name in chosen}
    latest = _latest_versions(client)
    for name, (description, definition) in entries.items():
        version = latest.get(name)
        if version is None:
            created = client.test_environments.create(name, definition, description)
            yield f"{name}@{created['version']} created"
            continue
        published = _published_as(client, name, version, definition)
        if published is None:
            added = client.test_environments.add_version(name, definition, description)
            yield (
                f"{name}@{added['version']} added; cases that name "
                f"{name}@{version} stay on it until you change them"
            )
        elif description is not None and description != published.get("description"):
            yield (
                f"{name}@{version} unchanged; its description differs and is "
                "published with the next change to the definition"
            )
        else:
            yield f"{name}@{version} unchanged"


def status(client: Judgeval, root: Path) -> Iterator[str]:
    """Compare each environment file with what is published, yielding a line for each.

    Reads only: nothing is published and no file is written. A file that
    differs from the latest version is compared with the earlier ones, so a
    file that is behind reads differently from one with changes to push.
    """
    files = {
        path.stem: path for path in sorted((root / ENVIRONMENTS_DIR).glob("*.json"))
    }
    _refuse_invalid_names(files)
    entries = {name: _read(path) for name, path in files.items()}
    latest = _latest_versions(client)
    if not entries and not latest:
        yield (
            f"No environment files in {ENVIRONMENTS_DIR}/, and this project has "
            "no test environments."
        )
    for name in sorted({*entries, *latest}):
        version = latest.get(name)
        if version is None:
            yield f"{name}: only local; push creates @1"
        elif name not in entries:
            yield f"{name}: only in Judgment (@{version}); pull writes it"
        else:
            yield f"{name}: {_compared(client, name, version, entries[name][1])}"


def _compared(
    client: Judgeval, name: str, latest: int, definition: Dict[str, Any]
) -> str:
    """How a file's definition stands against the published versions, newest first."""
    same = next(
        (
            version
            for version in range(latest, 0, -1)
            if _published_as(client, name, version, definition)
        ),
        None,
    )
    if same is None:
        return f"differs from every version; push adds @{latest + 1}"
    if same == latest:
        return f"same as @{latest} (latest)"
    return f"same as @{same}; Judgment has @{latest}"


def pull(
    client: Judgeval, root: Path, names: List[str], force: bool = False
) -> Iterator[str]:
    """Write a file for the latest version of each environment, or only those named.

    Yields a line for each. Replaces a file only with `force`.
    """
    latest = _latest_versions(client)
    if missing := [name for name in names if name not in latest]:
        raise RunnerError(
            f"This project has no test environment named: {', '.join(missing)}."
        )
    if not latest:
        yield "This project has no test environments."
        return
    folder = root / ENVIRONMENTS_DIR
    folder.mkdir(parents=True, exist_ok=True)
    for name in dict.fromkeys(names or latest):
        version = latest[name]
        path = folder / f"{name}.json"
        skipped = (
            f"{name}@{version} skipped: {ENVIRONMENTS_DIR}/{path.name} exists "
            "(run `judgeval test env status` to compare)"
        )
        if path.exists() and not force:
            yield skipped
            continue
        environment = client.test_environments.get(name, version)
        description = environment.get("description")
        data = {
            **({"description": description} if description else {}),
            **environment["definition"],
        }
        try:
            # "x" refuses a file created while the version was being fetched.
            with path.open("w" if force else "x", encoding="utf-8") as file:
                file.write(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
        except FileExistsError:
            yield skipped
            continue
        yield f"{name}@{version} written to {ENVIRONMENTS_DIR}/{path.name}"
