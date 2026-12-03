"""Test environments kept as files: ``.judgment/environments/<name>.json``.

The file name is the environment's name. The file holds the definition's
``tools`` and ``seed``, and may hold a ``description``, the ``version`` it was
pulled or last published as, and the name of a file it ``extends``:

    {
      "version": 2,
      "description": "Ticket filing is down.",
      "extends": "baseline",
      "tools": {"create_ticket": [{"return": {"error": "service unavailable"}}]},
      "seed": {"orders": null}
    }

A file that extends another holds only what it changes: each top-level
``seed`` key and each tool it names replaces the base's, and ``null`` removes
one. The description is not inherited, and a base cannot extend another file.
The published definition records the base version as ``"extends":
"baseline@3"``; ``version`` is never published.

``judgeval test env push`` publishes the next version of each changed file and
writes that number into the file. It refuses a file whose version is behind
Judgment's latest and has changes, so a stale copy never replaces a newer
version. ``judgeval test env pull`` writes a file for an environment's latest
version, or ``name@version``. A published version never changes, and cases
keep the version they name until you change them. ``judgeval test env status``
compares the files with what is published, without changing either.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Any,
    Dict,
    Iterable,
    Iterator,
    List,
    NamedTuple,
    Optional,
    Tuple,
)

from judgeval.testing._runner import CONFIG_DIR, RunnerError

if TYPE_CHECKING:
    from judgeval import Judgeval

ENVIRONMENTS_DIR = f"{CONFIG_DIR}/environments"
DEFINITION_KEYS = ("tools", "seed")
FILE_KEYS = ("version", "description", "extends", *DEFINITION_KEYS)
# The names Judgment accepts for a test environment.
NAME = re.compile(r"[a-z0-9][a-z0-9_-]{0,99}")
# What `pull` takes: a name, or name@version.
REFERENCE = re.compile(rf"({NAME.pattern})(?:@([1-9][0-9]{{0,8}}))?")


class _File(NamedTuple):
    version: Optional[int]
    description: Optional[str]
    extends: Optional[str]
    #: ``tools`` and ``seed`` as written: the changes to the base when it extends one.
    body: Dict[str, Any]


class _Decision(NamedTuple):
    #: "create", "add", "same" (matches a published version) or "refuse".
    action: str
    #: The version the file says after the push.
    version: int = 0
    #: For "same": that version as published.
    published: Optional[Dict[str, Any]] = None
    #: For "refuse": why, as push says it and as status says it.
    refusal: str = ""
    standing: str = ""
    #: Judgment's latest version, when it has the name.
    latest: Optional[int] = None


class _Step(NamedTuple):
    name: str
    file: _File
    definition: Dict[str, Any]
    decision: _Decision


def _read(path: Path) -> _File:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise RunnerError(f"{path} is not valid JSON: {error}") from error
    if not isinstance(data, dict):
        raise RunnerError(f"{path} must hold a JSON object.")
    if unknown := sorted(set(data) - set(FILE_KEYS)):
        raise RunnerError(
            f"{path} has keys a test environment does not take: {', '.join(unknown)}. "
            'It takes "tools", "seed", "description", "extends" and "version".'
        )
    version, description, extends = (
        data.get(key) for key in ("version", "description", "extends")
    )
    if version is not None and (type(version) is not int or version < 1):
        raise RunnerError(f'{path}: "version" must be a whole number, 1 or more.')
    if description is not None and not isinstance(description, str):
        raise RunnerError(f'{path}: "description" must be text.')
    if extends is not None and not isinstance(extends, str):
        raise RunnerError(f'{path}: "extends" must name another environment file.')
    body = {key: data[key] for key in DEFINITION_KEYS if key in data}
    return _File(version, description, extends, body)


def _read_folder(root: Path) -> Dict[str, _File]:
    folder = root / ENVIRONMENTS_DIR
    return {path.stem: _read(path) for path in sorted(folder.glob("*.json"))}


def _check_extends(name: str, files: Dict[str, _File]) -> None:
    """Refuse a file whose ``extends`` cannot be resolved: one level, to a file that exists."""
    base = files[name].extends
    if base is None:
        return
    if base == name:
        raise RunnerError(f"{name}.json extends itself.")
    if base not in files:
        raise RunnerError(
            f'{name}.json extends "{base}", but there is no {ENVIRONMENTS_DIR}/{base}.json.'
        )
    if files[base].extends:
        raise RunnerError(
            f"{name}.json extends {base}, which extends {files[base].extends}; "
            "an environment can only extend one that extends nothing."
        )
    for file in (name, base):
        for key, value in files[file].body.items():
            if not isinstance(value, dict):
                raise RunnerError(f'{file}.json: "{key}" must be an object.')


def _resolve(changes: Dict[str, Any], base: Dict[str, Any]) -> Dict[str, Any]:
    """The base's tools and seed with each key in `changes` replaced, or removed where it is ``null``."""
    resolved = {}
    for key in DEFINITION_KEYS:
        if key in base or key in changes:
            merged = {**base.get(key, {}), **changes.get(key, {})}
            for k, v in changes.get(key, {}).items():
                if v is None:
                    merged.pop(k)
            resolved[key] = merged
    return resolved


def _changes(definition: Dict[str, Any], base: Dict[str, Any]) -> Dict[str, Any]:
    """What `definition` replaces in `base`, as a file that extends it holds it."""
    changes = {}
    for key in DEFINITION_KEYS:
        mine, theirs = definition.get(key, {}), base.get(key, {})
        changed = {
            k: v
            for k, v in mine.items()
            if k not in theirs or _canonical(theirs[k]) != _canonical(v)
        }
        changed.update({k: None for k in theirs if k not in mine})
        if changed:
            changes[key] = changed
    return changes


def _canonical(value: Any) -> str:
    """The value as JSON text, so that ``true`` and ``1`` differ, as they do to Judgment."""
    return json.dumps(value, sort_keys=True)


def _write_json(path: Path, data: Dict[str, Any], mode: str = "w") -> None:
    with path.open(mode, encoding="utf-8") as file:
        file.write(json.dumps(data, indent=2, ensure_ascii=False) + "\n")


def _write_version(path: Path, version: int) -> None:
    """Set the file's ``version``, keeping its other keys in their order."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if "version" not in data:
        data = {"version": version, **data}
    data["version"] = version
    _write_json(path, data)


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


def _decide(
    client: Judgeval,
    name: str,
    mine: Optional[int],
    definition: Dict[str, Any],
    latest: Optional[int],
) -> _Decision:
    """What pushing a file does, from its ``version`` (`mine`) and Judgment's latest."""
    file = f"{name}.json"
    if latest is None:
        if mine is None:
            return _Decision("create", 1)
        return _Decision(
            "refuse",
            refusal=f"{file} says @{mine}, but this project has no {name}. "
            'Remove "version" to create it here.',
            standing=f"@{mine}, but this project has no {name}; push will refuse "
            '(remove "version" to create it here)',
        )
    if mine is None:
        # A file from before files had a version: adopt the newest it matches.
        for version in range(latest, 0, -1):
            if published := _published_as(client, name, version, definition):
                return _Decision("same", version, published, latest=latest)
        return _Decision(
            "refuse",
            refusal=f'{file} has no "version" and matches no published version; '
            f'pull it with --force, or add "version": N for the version you edited.',
            standing='no "version"; matches no published version; push will refuse',
        )
    if mine > latest:
        return _Decision(
            "refuse",
            refusal=f"{file} says @{mine}; Judgment's latest is @{latest}.",
            standing=f"@{mine}, but Judgment's latest is @{latest}; push will refuse",
        )
    if published := _published_as(client, name, mine, definition):
        return _Decision("same", mine, published, latest=latest)
    if mine < latest:
        return _Decision(
            "refuse",
            refusal=f"{file} was pulled as @{mine} and has changes, but Judgment has "
            f"@{latest}. Save your changes, run judgeval test env pull {name} "
            "--force, and make them again.",
            standing=f"@{mine} with changes; Judgment has @{latest}; push will "
            f"refuse (pull {name} --force and redo)",
        )
    return _Decision("add", latest + 1, latest=latest)


def _plan(
    client: Judgeval, names: List[str], files: Dict[str, _File], latest: Dict[str, int]
) -> List[_Step]:
    """Decide each file's push, bases first, resolving each child on its base's next version.

    A child is resolved on the version its base will have after the push.
    Someone publishing the base meanwhile is caught by the race line on push.
    """
    names = sorted(names, key=lambda name: files[name].extends is not None)
    base_versions: Dict[str, int] = {}
    steps = []
    for name in names:
        file = files[name]
        definition = file.body
        if file.extends is not None:
            if file.extends not in base_versions:
                decision = _Decision(
                    "refuse",
                    refusal=f"{name}.json extends {file.extends}, which push refuses.",
                    standing=f"push will refuse, as it refuses {file.extends}",
                )
                steps.append(_Step(name, file, definition, decision))
                continue
            definition = {
                **_resolve(file.body, files[file.extends].body),
                "extends": f"{file.extends}@{base_versions[file.extends]}",
            }
        decision = _decide(client, name, file.version, definition, latest.get(name))
        if decision.action != "refuse":
            base_versions[name] = decision.version
        steps.append(_Step(name, file, definition, decision))
    return steps


def push(client: Judgeval, root: Path, names: List[str]) -> Iterator[str]:
    """Publish the environment files, or only those named, and write each one's new version.

    A named file brings the file it extends and the files that extend it.
    Yields a line for each as it is published. Every file is checked first,
    so a file that cannot be published stops the push before anything is sent.
    """
    folder = root / ENVIRONMENTS_DIR
    files = _read_folder(root)
    if missing := [name for name in names if name not in files]:
        raise RunnerError(f"No file in {ENVIRONMENTS_DIR}/ for: {', '.join(missing)}.")
    if not files:
        raise RunnerError(
            f"No environment files in {ENVIRONMENTS_DIR}/. "
            "Add <name>.json there, or run `judgeval test env pull`."
        )
    chosen = dict.fromkeys(names or files)
    children = [name for name, file in files.items() if file.extends in chosen]
    for name in [*chosen, *children]:
        _check_extends(name, files)
    bases = [base for name in chosen if (base := files[name].extends)]
    selected = list(dict.fromkeys([*chosen, *bases, *children]))
    _refuse_invalid_names(selected)
    steps = _plan(client, selected, files, _latest_versions(client))
    if refusals := [step.decision.refusal for step in steps if step.decision.refusal]:
        raise RunnerError("\n".join(refusals))
    published: Dict[str, int] = {}
    for step in steps:
        if base := step.file.extends:
            # The version the base got, should someone have published it since the plan.
            extends = f"{base}@{published[base]}"
            step = step._replace(definition={**step.definition, "extends": extends})
        published[step.name], line = _publish(client, step, folder)
        yield line


def _publish(client: Judgeval, step: _Step, folder: Path) -> Tuple[int, str]:
    """Carry out one file's push decision and rewrite its version.

    Returns the version the file now says, and a line saying what happened.
    """
    name, file, definition, decision = step
    environments = client.test_environments
    version = decision.version
    if decision.action == "create":
        version = environments.create(name, definition, file.description)["version"]
        line = f"{name}@{version} created"
    elif decision.action == "add":
        version = environments.add_version(name, definition, file.description)[
            "version"
        ]
        line = (
            f"{name}@{version} added; cases that name {name}@{decision.latest} "
            "stay on it until you change them"
            if version == decision.version
            else f"{name}@{version} added, but someone published @{decision.version} "
            "since you checked; check with judgeval test env status"
        )
    else:
        published = decision.published or {}
        line = f"{name}@{version} unchanged"
        if file.description is not None and file.description != published.get(
            "description"
        ):
            line += (
                "; its description differs and is published with the next change "
                "to the definition"
            )
        if decision.latest and version < decision.latest:
            line += (
                f"; Judgment has @{decision.latest} "
                f"(judgeval test env pull {name} to update)"
            )
    if version != file.version:
        _write_version(folder / f"{name}.json", version)
        if decision.action == "same":
            line += f'; "version": {version} written to {name}.json'
    return version, line


def status(client: Judgeval, root: Path) -> Iterator[str]:
    """Compare each environment file with what is published, yielding a line for each.

    Reads only: nothing is published and no file is written. Each line says
    what a push would do with the file.
    """
    files = _read_folder(root)
    _refuse_invalid_names(files)
    for name in files:
        _check_extends(name, files)
    latest = _latest_versions(client)
    if not files and not latest:
        yield (
            f"No environment files in {ENVIRONMENTS_DIR}/, and this project has "
            "no test environments."
        )
    steps = {step.name: step for step in _plan(client, list(files), files, latest)}
    for name in sorted({*files, *latest}):
        if name not in files:
            yield f"{name}: only in Judgment (@{latest[name]}); pull writes it"
        else:
            yield f"{name}: {_standing(client, steps[name], steps)}"


def _standing(client: Judgeval, step: _Step, steps: Dict[str, _Step]) -> str:
    """What a push would do with one file, as status says it."""
    name, file, definition, decision = step
    mine, version = file.version, decision.version
    if decision.action == "refuse":
        return decision.standing
    if decision.action == "create":
        return "only local; push creates @1"
    if decision.action == "same":
        if mine is None:
            return f'no "version"; same as @{version}, push writes "version": {version}'
        if version == decision.latest:
            return f"@{version}, unchanged (latest)"
        return (
            f"@{version}, unchanged; Judgment has @{decision.latest} "
            f"(pull {name} to update)"
        )
    if file.extends and (built_on := _built_on_older_base(client, step)):
        base, base_version = definition["extends"].split("@")
        base_now = (
            f"{base}.json is @{base_version}"
            if steps[base].decision.action == "same"
            else f"{base} moves to @{base_version}"
        )
        return (
            f"@{mine}, unchanged; built on {built_on}, {base_now}, push adds @{version}"
        )
    return f"@{mine} with changes; push adds @{version}"


def _built_on_older_base(client: Judgeval, step: _Step) -> Optional[str]:
    """The base version a child's published version was built on, when only the base moved."""
    name, file, definition, _ = step
    published = client.test_environments.get(name, file.version)["definition"]
    built_on = published.get("extends")
    if not built_on or built_on == definition["extends"]:
        return None
    base_name, base_version = built_on.split("@")
    base = client.test_environments.get(base_name, int(base_version))["definition"]
    resolved = {**_resolve(file.body, base), "extends": built_on}
    return built_on if _canonical(resolved) == _canonical(published) else None


def pull(
    client: Judgeval, root: Path, names: List[str], force: bool = False
) -> Iterator[str]:
    """Write a file for each environment, or only those named, as ``name`` or ``name@version``.

    Writes the latest version unless one is named. Yields a line for each.
    Replaces a file only with `force`. A file for an environment built on
    another holds only its changes to that base version, and the base is
    written at that version too when the folder has no file for it.
    """
    latest = _latest_versions(client)
    wanted = dict(_parse_reference(reference) for reference in names)
    if missing := [name for name in wanted if name not in latest]:
        raise RunnerError(
            f"This project has no test environment named: {', '.join(missing)}."
        )
    if unknown := [
        f"{name}@{version}"
        for name, version in wanted.items()
        if version and version > latest[name]
    ]:
        raise RunnerError(f"No such version: {', '.join(unknown)}.")
    if not latest:
        yield "This project has no test environments."
        return
    folder = root / ENVIRONMENTS_DIR
    folder.mkdir(parents=True, exist_ok=True)
    todo = [(name, version, "") for name, version in (wanted or latest).items()]
    for name, version, why in todo:
        version = version or latest[name]
        path = folder / f"{name}.json"
        if path.exists() and not force:
            yield _skipped(name, version, path)
            continue
        environment = client.test_environments.get(name, version)
        data, note = _file_data(client, environment)
        try:
            # "x" refuses a file created while the version was being fetched.
            _write_json(path, data, "w" if force else "x")
        except FileExistsError:
            yield _skipped(name, version, path)
            continue
        yield f"{name}@{version} written to {ENVIRONMENTS_DIR}/{path.name}{note}{why}"
        base = data.get("extends")
        if (
            base
            and not (folder / f"{base}.json").exists()
            and base not in {queued for queued, _, _ in todo}
        ):
            # Without its base, the file stops status and push for the whole folder.
            base_version = int(environment["definition"]["extends"].split("@")[1])
            todo.append((base, base_version, f"; {name}@{version} is built on it"))


def _parse_reference(reference: str) -> Tuple[str, Optional[int]]:
    match = REFERENCE.fullmatch(reference)
    if match is None:
        raise RunnerError(
            f"Not an environment name or name@version: {reference}. "
            "A version is a whole number, 1 or more."
        )
    name, version = match.groups()
    return name, int(version) if version else None


def _skipped(name: str, version: int, path: Path) -> str:
    try:
        mine = _read(path).version
    except RunnerError:
        mine = None
    held = f"it is @{mine}" if mine else 'it has no "version"'
    return (
        f"{name}@{version} skipped: {ENVIRONMENTS_DIR}/{path.name} exists "
        f"({held}; add --force to replace it)"
    )


def _file_data(
    client: Judgeval, environment: Dict[str, Any]
) -> Tuple[Dict[str, Any], str]:
    """A published version as a file, and a note when it is not written as its changes to a base."""
    definition = dict(environment["definition"])
    built_on = definition.pop("extends", None)
    description = environment.get("description")
    head = {
        "version": environment["version"],
        **({"description": description} if description else {}),
    }
    if built_on is None:
        return {**head, **definition}, ""
    base_name, base_version = built_on.split("@")
    base = client.test_environments.get(base_name, int(base_version))["definition"]
    changes = _changes(definition, base)
    if _canonical(_resolve(changes, base)) == _canonical(definition):
        return {**head, "extends": base_name, **changes}, ""
    return {**head, **definition}, (
        f' in full, without "extends": its changes to {built_on} do not give it back'
    )
