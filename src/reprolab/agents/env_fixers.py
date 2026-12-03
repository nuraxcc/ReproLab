"""Rule-based fixers for failed environment builds and failed import checks.

A fixer is a function `FixContext -> Fix | None`: it reads the error and the current
configuration and proposes a new one (or `None` if the rule does not apply).
The Env Builder tries fixers in order; an LLM-based fixer can be appended with the same signature.
Fixers only change the generated requirements / base image, never the author's files (ADR-0002).

Build fixers (`DEFAULT_FIXERS`) read the `docker build` log; import fixers (`IMPORT_FIXERS`)
read the output of the import check (`module: ExcType: message` per line). Both kinds of text
come from untrusted code, so anything copied from them into requirements is validated.
"""

import json
import re
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from reprolab.agents.py_imports import REMOVED_STDLIB, is_stdlib, package_for_module
from reprolab.agents.python_versions import (
    OLD_PYTHONS,
    PYTHON_LADDER,
    parse_python_specifier,
    previous_python,
    satisfies_all,
    version_tuple,
)

__all__ = [
    "DEFAULT_FIXERS",
    "IMPORT_FIXERS",
    "PYTHON_LADDER",
    "Fix",
    "FixContext",
    "Fixer",
    "add_missing_modules",
    "canonical_name",
    "downgrade_python_for_abi",
    "fetch_pypi_release",
    "parse_requirement",
    "pin_known_transitive_rot",
    "pin_version_ceilings",
    "previous_python",
    "python_for_import_errors",
    "python_for_pinned_wheels",
    "relax_unavailable_pins",
    "repair_imports",
    "resolve_pin_conflict",
    "step_down_python",
    "strip_buildkit_prefixes",
    "unpin_torch_companions",
]

TORCH_COMPANIONS = ("torchvision", "torchaudio")


@dataclass(frozen=True)
class FixContext:
    error: str
    requirements: tuple[str, ...]
    python_version: str


@dataclass(frozen=True)
class Fix:
    requirements: tuple[str, ...]
    python_version: str
    changes: tuple[str, ...]


Fixer = Callable[[FixContext], Fix | None]


@dataclass(frozen=True)
class Requirement:
    """Minimal view of a requirement line: enough to pin/unpin, not a full PEP 508 parser."""

    raw: str
    name: str
    extras: str
    spec: str
    marker: str

    @property
    def key(self) -> str:
        return canonical_name(self.name)

    @property
    def pinned_version(self) -> str | None:
        m = _PIN_RE.match(self.spec)
        return m.group(1) if m else None

    def unpinned(self) -> str:
        return self.with_spec("")

    def with_spec(self, spec: str) -> str:
        line = f"{self.name}{self.extras}{spec}"
        return f"{line} ; {self.marker}" if self.marker else line


_NAME = r"[A-Za-z0-9][A-Za-z0-9._-]*"
_REQ_RE = re.compile(rf"^\s*({_NAME})\s*(\[[^\]]*\])?\s*([^;]*?)\s*(?:;\s*(.*?))?\s*$")
_PIN_RE = re.compile(r"^==\s*([^\s,=]+)$")


def canonical_name(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def parse_requirement(line: str) -> Requirement | None:
    if line.startswith("-"):
        return None
    m = _REQ_RE.match(line)
    if m is None:
        return None
    return Requirement(
        raw=line,
        name=m.group(1),
        extras=m.group(2) or "",
        spec=m.group(3) or "",
        marker=m.group(4) or "",
    )


def _required_keys(requirements: tuple[str, ...]) -> set[str]:
    return {r.key for r in map(parse_requirement, requirements) if r is not None}


# `docker build --progress=plain`: `#8 12.34 <output>`, `#8 [3/6] RUN ...`, а в итоговой
# сводке ошибки — `12.34 <output>`
_BUILDKIT_PREFIX_RE = re.compile(r"(?m)^(?:#\d+ (?:\d+\.\d+ )?|\d+\.\d+ )")


def strip_buildkit_prefixes(text: str) -> str:
    """Remove BuildKit plain-progress prefixes so wrapped installer lines join back cleanly."""
    return _BUILDKIT_PREFIX_RE.sub("", text)


def _normalize(text: str) -> str:
    # uv переносит длинные строки — склеиваем, чтобы регэкспы видели фразу целиком
    return " ".join(strip_buildkit_prefixes(text).split())


_ABI_MISMATCH_RE = re.compile(r"matching python abi tag", re.IGNORECASE)


def _is_abi_mismatch(error: str) -> bool:
    return bool(_ABI_MISMATCH_RE.search(error))


# --- a. pinned version not available -------------------------------------------------------

_UNAVAILABLE_PATTERNS = (
    re.compile(rf"no matching distribution found for\s+({_NAME})", re.IGNORECASE),
    re.compile(
        rf"could not find a version that satisfies the requirement\s+({_NAME})", re.IGNORECASE
    ),
    re.compile(rf"({_NAME})(?:\[[^\]]*\])?==\S+ has no (?:usable )?wheels", re.IGNORECASE),
    re.compile(rf"there is no version of\s+({_NAME})", re.IGNORECASE),
    re.compile(rf"only {_NAME}\S* (?:is|are) available and you require\s+({_NAME})", re.IGNORECASE),
)


def relax_unavailable_pins(ctx: FixContext) -> Fix | None:
    """`pkg==X` has no distribution for this Python/platform -> install `pkg` (let uv resolve).

    Never fires for a Python ABI mismatch while an older Python is still on the ladder:
    the author's exact version is worth more than the newest Python.
    """
    error = _normalize(ctx.error)
    if _is_abi_mismatch(error) and previous_python(ctx.python_version) is not None:
        return None
    failing = {canonical_name(m.group(1)) for p in _UNAVAILABLE_PATTERNS for m in p.finditer(error)}
    if not failing:
        return None
    new_lines: list[str] = []
    changes: list[str] = []
    for line in ctx.requirements:
        req = parse_requirement(line)
        if req is not None and req.key in failing and req.pinned_version is not None:
            relaxed = req.unpinned()
            new_lines.append(relaxed)
            changes.append(
                f"{req.name}=={req.pinned_version} -> {relaxed}: no compatible distribution "
                f"for python {ctx.python_version}, letting the resolver pick a version"
            )
        else:
            new_lines.append(line)
    if not changes:
        return None
    return Fix(tuple(new_lines), ctx.python_version, tuple(changes))


# --- b. Python version incompatibility -----------------------------------------------------

_PYTHON_INCOMPATIBLE_RE = re.compile(
    r"requires? a different python|requires-python|does not satisfy python|"
    r"depends on python|python_requires|matching python abi tag",
    re.IGNORECASE,
)


def step_down_python(ctx: FixContext) -> Fix | None:
    """A package does not support this Python -> try the previous minor version."""
    if not _PYTHON_INCOMPATIBLE_RE.search(_normalize(ctx.error)):
        return None
    target = previous_python(ctx.python_version)
    if target is None:
        return None
    change = f"python {ctx.python_version} -> {target}: a dependency does not support this version"
    return Fix(ctx.requirements, target, (change,))


# --- b2. no wheels for this Python ABI: jump to a version that has them ---------------------

_ABI_TAGS_RE = re.compile(
    r"following python abi tags?:\s*((?:`?cp\d+[a-z]*`?(?:\s*,\s*|\s+and\s+|\s+)?)+)",
    re.IGNORECASE,
)
_CP_TAG_RE = re.compile(r"cp(\d)(\d+)", re.IGNORECASE)
MIN_PYTHON = version_tuple(PYTHON_LADDER[-1])


def downgrade_python_for_abi(ctx: FixContext) -> Fix | None:
    """uv lists the ABI tags that do have wheels -> use the newest listed Python on the ladder.

    Better than relaxing the pin: the author's exact version stays, only the base image changes.
    """
    error = _normalize(ctx.error)
    if not _is_abi_mismatch(error):
        return None
    m = _ABI_TAGS_RE.search(error)
    if m is None:
        return None
    current = _version_tuple(ctx.python_version)
    if current is None:
        return None
    available = {(int(a), int(b)) for a, b in _CP_TAG_RE.findall(m.group(1))}
    usable = [v for v in available if MIN_PYTHON <= v < current]
    if not usable:
        return None
    best = max(usable)
    target = f"{best[0]}.{best[1]}"
    if target not in PYTHON_LADDER:
        return None
    change = (
        f"python {ctx.python_version} -> {target}: a pinned package only has wheels for "
        f"{', '.join(sorted({f'cp{a}{b}' for a, b in available}))}"
    )
    return Fix(ctx.requirements, target, (change,))


def _version_tuple(version: str) -> tuple[int, int] | None:
    m = re.match(r"^(\d+)\.(\d+)", version)
    return (int(m.group(1)), int(m.group(2))) if m else None


# --- b3. no wheels for this ABI and no tag list: ask PyPI which Pythons the pin supports ----

ReleaseFetch = Callable[[str, str], dict[str, Any] | None]

PYPI_RELEASE_URL = "https://pypi.org/pypi/{name}/{version}/json"
PYPI_TIMEOUT_S = 10.0
_PYPI_MAX_BYTES = 20_000_000
_VERSION_RE = re.compile(r"^[A-Za-z0-9.+!_-]+$")
_PYPI_CACHE: dict[tuple[str, str], dict[str, Any] | None] = {}


def fetch_pypi_release(name: str, version: str) -> dict[str, Any] | None:
    """Release metadata from the PyPI JSON API (on the host); None on any failure. Cached."""
    if not re.fullmatch(_NAME, name) or not _VERSION_RE.match(version):
        return None
    key = (canonical_name(name), version)
    if key in _PYPI_CACHE:
        return _PYPI_CACHE[key]
    url = PYPI_RELEASE_URL.format(
        name=urllib.parse.quote(key[0], safe=""), version=urllib.parse.quote(version, safe="")
    )
    # без персональных данных: только общий User-Agent
    request = urllib.request.Request(
        url, headers={"User-Agent": "reprolab", "Accept": "application/json"}
    )
    data: dict[str, Any] | None = None
    try:
        with urllib.request.urlopen(request, timeout=PYPI_TIMEOUT_S) as response:
            payload = json.loads(response.read(_PYPI_MAX_BYTES))
        data = payload if isinstance(payload, dict) else None
    except (urllib.error.URLError, TimeoutError, OSError, ValueError):
        data = None
    _PYPI_CACHE[key] = data
    return data


# точка подмены для тестов: юнит-тесты не ходят в сеть
pypi_fetch: ReleaseFetch = fetch_pypi_release

ProjectFetch = Callable[[str], dict[str, Any] | None]
_PROJECT_CACHE: dict[str, dict[str, Any] | None] = {}


def fetch_pypi_project(name: str) -> dict[str, Any] | None:
    """All releases of a project from the PyPI JSON API (`releases` with file lists). Cached."""
    if not re.fullmatch(_NAME, name):
        return None
    key = canonical_name(name)
    if key not in _PROJECT_CACHE:
        url = f"https://pypi.org/pypi/{urllib.parse.quote(key, safe='')}/json"
        request = urllib.request.Request(
            url, headers={"User-Agent": "reprolab", "Accept": "application/json"}
        )
        data: dict[str, Any] | None = None
        try:
            with urllib.request.urlopen(request, timeout=PYPI_TIMEOUT_S) as response:
                payload = json.loads(response.read(_PYPI_MAX_BYTES * 3))
            data = payload if isinstance(payload, dict) else None
        except (urllib.error.URLError, TimeoutError, OSError, ValueError):
            data = None
        _PROJECT_CACHE[key] = data
    return _PROJECT_CACHE[key]


pypi_project_fetch: ProjectFetch = fetch_pypi_project
_RELEASE_RE = re.compile(r"^\d+(?:\.\d+)*$")


def wheel_floor(name: str, below: str, python_version: str) -> str | None:
    """Lowest stable release `< below` with a Linux wheel for this Python (None if unknown).

    Without a floor uv may pick an old release that has no wheel for the image's Python
    and try to build it from source (real DGI run: `scipy==1.6.1` on python 3.10).
    """
    project = pypi_project_fetch(name)
    releases = project.get("releases") if isinstance(project, dict) else None
    if not isinstance(releases, dict):
        return None
    limit = tuple(int(x) for x in below.split("."))
    found: list[tuple[int, ...]] = []
    for version, files in releases.items():
        if not _RELEASE_RE.match(version) or not isinstance(files, list):
            continue
        parsed = tuple(int(x) for x in version.split("."))
        if parsed >= limit:
            continue
        if python_version in wheel_pythons({"urls": files})[0]:
            found.append(parsed)
    return ".".join(map(str, min(found))) if found else None


_NO_WHEEL_PIN_RE = re.compile(
    rf"({_NAME})(?:\[[^\]]*\])?==([^\s,]+) has no wheels with a matching python abi tag",
    re.IGNORECASE,
)
_LINUX_PLATFORM_RE = re.compile(r"(?:^|\.)(?:any|manylinux\w*x86_64|linux_x86_64)(?:\.|$)")


def wheel_pythons(release: dict[str, Any]) -> tuple[set[str], set[str]]:
    """(Python versions with a Linux x86_64 wheel, their cpXY tags) from PyPI release data.

    Versions cover the ladder and older ones; a pure-Python or `abi3` wheel opens all later ones.
    """
    versions: set[str] = set()
    tags: set[str] = set()
    every = tuple(reversed(OLD_PYTHONS)) + tuple(reversed(PYTHON_LADDER))
    files = release.get("urls")
    for item in files if isinstance(files, list) else []:
        filename = item.get("filename") if isinstance(item, dict) else None
        if not isinstance(filename, str) or not filename.endswith(".whl"):
            continue
        parts = filename[: -len(".whl")].split("-")
        if len(parts) < 5:
            continue
        py_tag, abi_tag, platform = parts[-3], parts[-2], parts[-1]
        if not _LINUX_PLATFORM_RE.search(platform):
            continue
        for tag in py_tag.split("."):
            m = re.fullmatch(r"cp(\d)(\d+)", tag)
            if m is not None:
                tags.add(tag)
                minimum = (int(m.group(1)), int(m.group(2)))
                if abi_tag == "abi3":
                    versions.update(v for v in every if version_tuple(v) >= minimum)
                else:
                    versions.add(f"{minimum[0]}.{minimum[1]}")
            elif tag in ("py3", "py2.py3"):
                versions.update(every)
    return versions, tags


def python_for_pinned_wheels(ctx: FixContext, fetch: ReleaseFetch | None = None) -> Fix | None:
    """No wheel for this Python ABI and uv did not list the tags -> look the pin up on PyPI.

    Picks the newest ladder Python older than the current one that has a Linux wheel and
    satisfies `requires_python`. Without PyPI data, steps down one rung.
    """
    error = _normalize(ctx.error)
    if not _is_abi_mismatch(error):
        return None
    current = ctx.python_version
    pins = list(dict.fromkeys((m.group(1), m.group(2)) for m in _NO_WHEEL_PIN_RE.finditer(error)))
    lower = [v for v in PYTHON_LADDER if version_tuple(v) < version_tuple(current)]
    if not lower:
        return None
    fetcher = fetch if fetch is not None else pypi_fetch

    allowed = set(lower)
    reasons: list[str] = []
    too_old = False
    known = False
    for name, version in pins:
        release = fetcher(name, version)
        if release is None:
            continue
        versions, tags = wheel_pythons(release)
        info = release.get("info")
        requires = info.get("requires_python") if isinstance(info, dict) else None
        clauses = parse_python_specifier(requires) if isinstance(requires, str) else None
        if clauses is not None:
            versions = {v for v in versions if satisfies_all(v, clauses)}
        if not versions:
            continue
        known = True
        too_old = too_old or all(version_tuple(v) < MIN_PYTHON for v in versions)
        allowed &= versions
        label = ", ".join(sorted(tags, key=lambda t: (len(t), t))) or "pure-python"
        reasons.append(f"{name}=={version} has Linux wheels for {label}")

    if known and allowed:
        target = max(allowed, key=version_tuple)
        reason = "; ".join(reasons) + " (PyPI)"
    elif known and too_old:
        # колёса есть только для Python старше лестницы: ближе всего — её нижняя ступень
        target = PYTHON_LADDER[-1]
        reason = "; ".join(reasons) + f" (PyPI); {target} is the oldest supported image"
    elif not known:
        fallback = previous_python(current)
        if fallback is None:
            return None
        target = fallback
        reason = "no wheel for this Python ABI and no wheel data from PyPI, stepping down"
    else:
        return None
    if version_tuple(target) >= version_tuple(current):
        return None
    return Fix(ctx.requirements, target, (f"python {current} -> {target}: {reason}",))


# --- c. torch / torchvision / torchaudio coupling ------------------------------------------


def expected_companion(torch_version: str, companion: str) -> str | None:
    """`major.minor` of the companion released together with this torch, if known."""
    m = re.match(r"^(\d+)\.(\d+)", torch_version)
    if m is None:
        return None
    major, minor = int(m.group(1)), int(m.group(2))
    if companion == "torchvision":
        if major == 1 and minor >= 4:
            return f"0.{minor + 1}"
        if major == 2:
            return f"0.{minor + 15}"
    if companion == "torchaudio":
        if major == 1 and minor >= 4:
            return f"0.{minor}"
        if major == 2:
            return f"2.{minor}"
    return None


def _major_minor(version: str) -> str | None:
    m = re.match(r"^(\d+\.\d+)", version)
    return m.group(1) if m else None


def unpin_torch_companions(ctx: FixContext) -> Fix | None:
    """torchvision/torchaudio pinned to a version that does not match torch -> unpin them."""
    error = _normalize(ctx.error)
    reqs = {r.key: r for r in map(parse_requirement, ctx.requirements) if r is not None}
    torch = reqs.get("torch")
    torch_pin = torch.pinned_version if torch is not None else None

    to_unpin: dict[str, str] = {}
    for companion in TORCH_COMPANIONS:
        req = reqs.get(companion)
        if req is None or req.pinned_version is None:
            continue
        if not re.search(rf"\b{companion}\b", error, re.IGNORECASE):
            continue
        depends = re.search(
            rf"\b{companion}\s*(?:==)?\s*\S+ depends on torch", error, re.IGNORECASE
        )
        expected = expected_companion(torch_pin, companion) if torch_pin else None
        mismatch = expected is not None and _major_minor(req.pinned_version) != expected
        if depends or mismatch:
            reason = (
                f"incompatible with torch=={torch_pin}" if torch_pin else "requires another torch"
            )
            to_unpin[companion] = reason
    if not to_unpin:
        return None

    new_lines: list[str] = []
    changes: list[str] = []
    for line in ctx.requirements:
        req = parse_requirement(line)
        if req is not None and req.key in to_unpin:
            relaxed = req.unpinned()
            new_lines.append(relaxed)
            changes.append(
                f"{req.name}=={req.pinned_version} -> {relaxed}: pinned version "
                f"{to_unpin[req.key]}, let the resolver match it to torch"
            )
        else:
            new_lines.append(line)
    return Fix(tuple(new_lines), ctx.python_version, tuple(changes))


# --- d. the author's pins conflict with each other ------------------------------------------

_SPEC_ITEM = r"(?:===|==|!=|<=|>=|~=|<|>)\s*[0-9][0-9A-Za-z.*+!_-]*"
_SPEC = rf"{_SPEC_ITEM}(?:\s*,\s*{_SPEC_ITEM})*"
# uv: `Because tensorflow==1.15.4 depends on numpy>=1.16.0,<1.19.0 and you require numpy==1.15.4`
# или транзитивно: `... we can conclude that tensorflow==1.15.4 depends on setuptools>=41.0.0.
# And because you require setuptools==40.6.3 and tensorflow==1.15.4, ...`
_UV_DEPENDS_RE = re.compile(
    rf"({_NAME})(?:\[[^\]]*\])?==([^\s,]+) depends on ({_NAME})(?:\[[^\]]*\])?\s*({_SPEC})",
    re.IGNORECASE,
)
_PINNED = rf"{_NAME}(?:\[[^\]]*\])?==[^\s,]*[^\s,.]"
_UV_REQUIRE_RE = re.compile(rf"you require ({_PINNED}(?:,? and {_PINNED})*)", re.IGNORECASE)
_PIN_PARTS_RE = re.compile(rf"({_NAME})(?:\[[^\]]*\])?==([^\s,]*[^\s,.])")
# pip: `The user requested numpy==1.15.4` + `tensorflow 1.15.4 depends on numpy<1.19.0 and >=1.16.0`
_PIP_REQUESTED_RE = re.compile(rf"The user requested ({_NAME})(?:\[[^\]]*\])?==(\S+)")
_PIP_DEPENDS_RE = re.compile(
    rf"({_NAME}) ([^\s,]+) depends on ({_NAME})(?:\[[^\]]*\])?\s*"
    rf"({_SPEC_ITEM}(?:\s+and\s+{_SPEC_ITEM})*)"
)
_SAFE_SPEC_RE = re.compile(r"^[<>=!~0-9A-Za-z.*+_,-]+$")


def _conflicts(error: str) -> list[tuple[str, str, str, str, str]]:
    """[(dependent, its version, pinned dep, spec required by dependent, user's pin)]."""
    user_pins: dict[str, str] = {}
    for m in _UV_REQUIRE_RE.finditer(error):
        for name, version in _PIN_PARTS_RE.findall(m.group(1)):
            user_pins.setdefault(canonical_name(name), version)
    found = [
        (m.group(1), m.group(2), m.group(3), m.group(4).rstrip("."), pin)
        for m in _UV_DEPENDS_RE.finditer(error)
        if (pin := user_pins.get(canonical_name(m.group(3)))) is not None
    ]
    requested = {canonical_name(m.group(1)): m.group(2) for m in _PIP_REQUESTED_RE.finditer(error)}
    for m in _PIP_DEPENDS_RE.finditer(error):
        pin = requested.get(canonical_name(m.group(3)))
        if pin is not None:
            spec = ",".join(s.replace(" ", "") for s in re.split(r"\s+and\s+", m.group(4)))
            found.append((m.group(1), m.group(2), m.group(3), spec, pin))
    return found


def resolve_pin_conflict(ctx: FixContext) -> Fix | None:
    """`A==x depends on B<spec>` but the author pinned `B==v` -> use A's range for B.

    The pin of A (usually the framework) is kept; the conflicting secondary pin gives way.
    """
    error = _normalize(ctx.error)
    replace: dict[str, tuple[str, str, str]] = {}
    required = _required_keys(ctx.requirements)
    # транзитивную цепочку объясняем через пакет автора (`tensorflow`), а не через `tensorboard`
    conflicts = sorted(_conflicts(error), key=lambda c: canonical_name(c[0]) not in required)
    for dependent, dep_version, dep, spec, user_pin in conflicts:
        spec = spec.replace(" ", "")
        if not _SAFE_SPEC_RE.match(spec):
            continue
        if canonical_name(dep) == "torch" and canonical_name(dependent) in TORCH_COMPANIONS:
            continue  # это решает unpin_torch_companions: пин torch важнее пина torchvision
        replace.setdefault(canonical_name(dep), (spec, f"{dependent}=={dep_version}", user_pin))
    if not replace:
        return None
    new_lines: list[str] = []
    changes: list[str] = []
    for line in ctx.requirements:
        req = parse_requirement(line)
        target = replace.get(req.key) if req is not None else None
        # меняем только тот пин, о котором говорит ошибка
        if req is None or target is None or req.pinned_version != target[2]:
            new_lines.append(line)
            continue
        spec, required_by, _ = target
        new_line = req.with_spec(spec)
        new_lines.append(new_line)
        changes.append(
            f"{req.name}=={req.pinned_version} -> {new_line} (required by {required_by})"
        )
    if not changes:
        return None
    return Fix(tuple(new_lines), ctx.python_version, tuple(changes))


# порядок важен: сначала меняем только базовый образ, ослабление пинов — запасной вариант
DEFAULT_FIXERS: tuple[Fixer, ...] = (
    downgrade_python_for_abi,
    python_for_pinned_wheels,
    unpin_torch_companions,
    resolve_pin_conflict,
    relax_unavailable_pins,
    step_down_python,
)


# --- import-check fixers ---------------------------------------------------------------------

_FAILURE_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_.]*): ([A-Za-z_][A-Za-z0-9_.]*): (.*)$")
_NO_MODULE_RE = re.compile(r"No module named '([^']+)'")
_CANNOT_IMPORT_RE = re.compile(r"cannot import name '(\w+)' from '([\w.]+)'")
_NO_ATTRIBUTE_RE = re.compile(r"module '([\w.]+)' has no attribute '(\w+)'")
# сломанная нативная библиотека: другой Python тут не поможет
_NATIVE_RE = re.compile(
    r"\.so\b|shared object|undefined symbol|GLIBC|libcuda|DLL load failed", re.IGNORECASE
)
# stdlib API, убранный из Python: (модуль, имя) -> версия, в которой его уже нет
REMOVED_STDLIB_API: dict[tuple[str, str], str] = {
    ("time", "clock"): "3.8",
    ("platform", "linux_distribution"): "3.8",
    ("platform", "dist"): "3.8",
    ("fractions", "gcd"): "3.9",
    ("base64", "encodestring"): "3.9",
    ("base64", "decodestring"): "3.9",
    **{
        ("collections", name): "3.10"
        for name in (
            "Mapping",
            "MutableMapping",
            "Sequence",
            "MutableSequence",
            "Iterable",
            "Iterator",
            "Callable",
            "Hashable",
            "Set",
            "MutableSet",
        )
    },
    ("inspect", "getargspec"): "3.11",
    ("inspect", "formatargspec"): "3.11",
    ("asyncio", "coroutine"): "3.11",
}
_REMOVED_MODULE_IN = {"distutils": "3.12", "imp": "3.12", "asynchat": "3.12", "asyncore": "3.12"}


@dataclass(frozen=True)
class ImportFailure:
    module: str
    exc_type: str
    message: str


def parse_import_failures(text: str) -> list[ImportFailure]:
    """Lines printed by the import check script: `module: ExcType: message`."""
    failures = []
    for line in text.splitlines():
        m = _FAILURE_RE.match(line.strip())
        if m is not None:
            failures.append(ImportFailure(m.group(1), m.group(2), m.group(3)))
    return failures


def _short(text: str, limit: int = 160) -> str:
    return text if len(text) <= limit else text[: limit - 3] + "..."


def unknown_missing_modules(error: str, requirements: tuple[str, ...]) -> list[str]:
    """Missing third-party modules with no known PyPI package (not installed automatically)."""
    required = _required_keys(requirements)
    unknown: list[str] = []
    for failure in parse_import_failures(error):
        m = (
            _NO_MODULE_RE.search(failure.message)
            if failure.exc_type == "ModuleNotFoundError"
            else None
        )
        if m is None:
            continue
        top = m.group(1).split(".")[0]
        if is_stdlib(top) or canonical_name(top) in required or top in unknown:
            continue
        if package_for_module(top) is None:
            unknown.append(top)
    return unknown


def add_missing_modules(ctx: FixContext) -> Fix | None:
    """`No module named 'X'` -> add the PyPI package for X (if it is not required yet)."""
    required = _required_keys(ctx.requirements)
    # canonical name -> (package, module from the error)
    added: dict[str, tuple[str, str]] = {}
    for failure in parse_import_failures(ctx.error):
        if failure.exc_type != "ModuleNotFoundError":
            continue
        m = _NO_MODULE_RE.search(failure.message)
        if m is None:
            continue
        top = m.group(1).split(".")[0]
        if is_stdlib(top):
            continue  # удалённый модуль stdlib — это вопрос версии Python
        package = package_for_module(top)
        if package is None or canonical_name(package) in required:
            continue
        added.setdefault(canonical_name(package), (package, top))
    if not added:
        return None
    packages = tuple(package for package, _ in added.values())
    changes = tuple(
        f"added {package}: import check failed with No module named '{module}'"
        for package, module in added.values()
    )
    return Fix(ctx.requirements + packages, ctx.python_version, changes)


def python_for_import_errors(ctx: FixContext) -> Fix | None:
    """A third-party module fails on an API missing from this Python -> use an older Python.

    Known removals (e.g. `fractions.gcd`, gone in 3.9) jump straight to the newest Python that
    still has the API; other ImportError/AttributeError step down one rung.
    """
    current = version_tuple(ctx.python_version)
    targets: list[tuple[str, str]] = []
    for failure in parse_import_failures(ctx.error):
        removed_in: str | None = None
        if failure.exc_type == "ModuleNotFoundError":
            m = _NO_MODULE_RE.search(failure.message)
            top = m.group(1).split(".")[0] if m else ""
            if top not in REMOVED_STDLIB:
                continue
            removed_in = _REMOVED_MODULE_IN.get(top, "3.13")
        elif failure.exc_type in ("ImportError", "AttributeError"):
            if _NATIVE_RE.search(failure.message):
                continue
            ci = _CANNOT_IMPORT_RE.search(failure.message)
            na = _NO_ATTRIBUTE_RE.search(failure.message)
            api = (ci.group(2), ci.group(1)) if ci else (na.group(1), na.group(2)) if na else None
            if api is not None and is_stdlib(api[0].split(".")[0]):
                removed_in = REMOVED_STDLIB_API.get(api)
        else:
            continue
        if removed_in is not None:
            older = [v for v in PYTHON_LADDER if version_tuple(v) < version_tuple(removed_in)]
            target = older[0] if older else None
        else:
            target = previous_python(ctx.python_version)
        if target is None or version_tuple(target) >= current:
            continue
        targets.append((target, f"{failure.module}: {_short(failure.message)}"))
    if not targets:
        return None
    target = min((t for t, _ in targets), key=version_tuple)
    reason = "; ".join(r for _, r in targets)
    change = f"python {ctx.python_version} -> {target}: import failed on this Python ({reason})"
    return Fix(ctx.requirements, target, (change,))


def repair_imports(ctx: FixContext) -> Fix | None:
    """Both rules at once: add missing packages and switch Python in a single rebuild."""
    python_fix = python_for_import_errors(ctx)
    module_fix = add_missing_modules(ctx)
    if python_fix is None or module_fix is None:
        return None
    return Fix(
        module_fix.requirements,
        python_fix.python_version,
        python_fix.changes + module_fix.changes,
    )


@dataclass(frozen=True)
class VersionCeiling:
    """Known breakage of old code on newer releases -> an upper bound (+ Python cap if needed)."""

    pattern: re.Pattern[str]
    requirement: str  # `name<version`
    reason: str
    max_python: str | None = None  # новейший Python, для которого у потолка есть колёса
    # потолки для зависимых библиотек той же эпохи (только если они уже в требованиях)
    companions: tuple[str, ...] = ()


VERSION_CEILINGS: tuple[VersionCeiling, ...] = (
    # транзитивная зависимость: старые *_pb2 не работают с protobuf 4.x
    VersionCeiling(
        re.compile(r"Descriptors cannot not? be created directly", re.IGNORECASE),
        "protobuf<3.20",
        "generated *_pb2 code predates protobuf 4.x (old TensorFlow and friends)",
    ),
    # API, убранный из SciPy: в v1.7.3 `scipy/sparse/linalg/eigen/` — пакет с `arpack/`,
    # в v1.8.0 он стал модулем-заглушкой `eigen.py` (SciPy 1.8.0 release notes: private
    # namespaces without underscores deprecated), так что `import ...eigen.arpack` падает
    # начиная с 1.8.0. Колёса scipy 1.7.3 есть для cp37-cp310 (requires_python <3.11).
    VersionCeiling(
        re.compile(r"No module named '?scipy\.sparse\.linalg\.eigen(?:\.arpack)?'?"),
        "scipy<1.8",
        "scipy.sparse.linalg.eigen.arpack was removed in SciPy 1.8.0",
        max_python="3.10",
        # networkx >= 2.7 объявляет `scipy>=1.8` (PyPI metadata, extra default) и строит
        # матрицы через `scipy.sparse.coo_array`; 2.6.3 — `coo_matrix`, `scipy>=1.5`
        companions=("networkx<2.7",),
    ),
)


def _apply_ceiling(requirements: tuple[str, ...], ceiling: str) -> tuple[tuple[str, ...], str]:
    """Add `ceiling` to the matching requirement (or append it); (new requirements, change)."""
    wanted = parse_requirement(ceiling)
    assert wanted is not None
    lines: list[str] = []
    change = ""
    for line in requirements:
        req = parse_requirement(line)
        if not change and req is not None and req.key == wanted.key:
            spec = f"{req.spec},{wanted.spec}" if req.spec else wanted.spec
            new_line = req.with_spec(spec)
            lines.append(new_line)
            change = f"{line} -> {new_line}"
        else:
            lines.append(line)
    if not change:
        lines.append(ceiling)
        change = f"added {ceiling}"
    return tuple(lines), change


def pin_version_ceilings(ctx: FixContext) -> Fix | None:
    """Import fails on a known removed API / transitive incompatibility -> cap the version.

    Exact author pins (`pkg==x`) are never changed; a loose or missing requirement gets the
    upper bound, and Python is lowered when the capped releases have no wheels for it.
    """
    pinned = {r.key for r in map(parse_requirement, ctx.requirements) if r and r.pinned_version}
    requirements, python = ctx.requirements, ctx.python_version
    changes: list[str] = []
    applied: set[str] = set()
    for failure in parse_import_failures(ctx.error):
        for ceiling in VERSION_CEILINGS:
            wanted = parse_requirement(ceiling.requirement)
            if wanted is None or wanted.key in pinned or ceiling.requirement in applied:
                continue
            capped = any(
                r is not None and r.key == wanted.key and wanted.spec in r.spec
                for r in map(parse_requirement, requirements)
            )
            if capped or not ceiling.pattern.search(failure.message):
                continue
            requirements, change = _apply_ceiling(requirements, ceiling.requirement)
            applied.add(ceiling.requirement)
            changes.append(
                f"{change}: {failure.module} fails with {failure.exc_type}: "
                f"{_short(failure.message, 80)} ({ceiling.reason})"
            )
            present = {r.key: r for r in map(parse_requirement, requirements) if r is not None}
            for companion in ceiling.companions:
                creq = parse_requirement(companion)
                have = present.get(creq.key) if creq is not None else None
                if creq is None or have is None or have.pinned_version or creq.spec in have.spec:
                    continue
                requirements, cchange = _apply_ceiling(requirements, companion)
                changes.append(f"{cchange}: same era as {ceiling.requirement}")
            cap = ceiling.max_python
            if cap is not None and version_tuple(python) > version_tuple(cap):
                changes.append(
                    f"python {python} -> {cap}: {ceiling.requirement} has no wheels above"
                )
                python = cap
    requirements = _add_wheel_floors(requirements, applied, python, changes)
    if not changes:
        return None
    return Fix(requirements, python, tuple(changes))


def _add_wheel_floors(
    requirements: tuple[str, ...], ceilings: set[str], python: str, changes: list[str]
) -> tuple[str, ...]:
    """`scipy<1.8` -> `scipy>=1.7.2,<1.8` when PyPI says older releases lack wheels."""
    result = list(requirements)
    for ceiling in sorted(ceilings):
        wanted = parse_requirement(ceiling)
        m = re.fullmatch(r"<([\d.]+)", wanted.spec) if wanted is not None else None
        if wanted is None or m is None:
            continue
        for i, line in enumerate(result):
            req = parse_requirement(line)
            if req is None or req.key != wanted.key or ">" in req.spec or "=" in req.spec:
                continue
            floor = wheel_floor(req.name, m.group(1), python)
            if floor is None:
                continue
            new_line = req.with_spec(f">={floor},{req.spec}")
            result[i] = new_line
            changes.append(
                f"{line} -> {new_line}: oldest {req.name} release below {m.group(1)} "
                f"with a wheel for python {python} (PyPI)"
            )
    return tuple(result)


# старое имя: правило protobuf появилось первым
pin_known_transitive_rot = pin_version_ceilings


IMPORT_FIXERS: tuple[Fixer, ...] = (
    pin_version_ceilings,
    repair_imports,
    add_missing_modules,
    python_for_import_errors,
)
