"""Seed requirements for repositories without a requirements file.

Sources, in order: conda `environment.yml`, `setup.py` `install_requires` (literal values
read with `ast`, the file is never executed), `pyproject.toml` `[project].dependencies`,
and finally third-party top-level imports of the repository's own `.py` files.
"""

import ast
import re
import tomllib
import warnings
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

from reprolab.agents.env_fixers import canonical_name, parse_requirement
from reprolab.agents.py_imports import imported_modules, is_stdlib, package_for_module
from reprolab.agents.repo_analyzer import (
    DEFAULT_MAX_FILE_BYTES,
    DEFAULT_MAX_FILES,
    iter_repo_files,
)

ENVIRONMENT_FILES = ("environment.yml", "environment.yaml")

# conda-пакеты без аналога на PyPI (CUDA, BLAS, системные библиотеки) или не нужные в образе
CONDA_SKIP = frozenset(
    {
        "python",
        "pip",
        "conda",
        "cudatoolkit",
        "cudatoolkit-dev",
        "cudnn",
        "cuda",
        "nccl",
        "pytorch-cuda",
        "pytorch-mutex",
        "cpuonly",
        "blas",
        "libblas",
        "libcblas",
        "liblapack",
        "openblas",
        "intel-openmp",
        "ca-certificates",
        "openssl",
        "readline",
        "sqlite",
        "tk",
        "xz",
        "zlib",
        "ncurses",
        "libffi",
        "libuuid",
        "bzip2",
        "ffmpeg",
        "git",
    }
)
CONDA_SKIP_PREFIXES = (
    "mkl",
    "cuda-",
    "libcu",
    "libgcc",
    "libstdcxx",
    "libgfortran",
    "ld_impl",
    "_",
)
CONDA_TO_PIP = {
    "pytorch": "torch",
    "py-opencv": "opencv-python",
    "matplotlib-base": "matplotlib",
}

_CONDA_ITEM_RE = re.compile(r"^(?:[\w.-]+::)?([A-Za-z0-9][A-Za-z0-9._-]*)\s*(.*)$")
_VERSION_RE = re.compile(r"^[0-9][0-9A-Za-z.*+!_-]*$")
_SPEC_RE = re.compile(r"^(?:[<>!~]=?|==)\s*[0-9][0-9A-Za-z.*+!_,<>=-]*$")


@dataclass
class Seed:
    requirements: tuple[str, ...]
    source: str
    python: str | None = None
    notes: list[str] = field(default_factory=list)


def seed_requirements(repo_path: Path) -> Seed | None:
    """First source that yields requirements; None if nothing was found."""
    notes: list[str] = []
    for name in ENVIRONMENT_FILES:
        text = _read(repo_path / name)
        if text is None:
            continue
        reqs, python = parse_environment_yml(text, notes)
        if reqs or python:
            return Seed(reqs, name, python, notes)

    text = _read(repo_path / "setup.py")
    if text is not None:
        found = setup_py_requires(text)
        if found:
            return Seed(_valid(found, notes), "setup.py", None, notes)
        notes.append("setup.py has no literal install_requires")

    text = _read(repo_path / "pyproject.toml")
    if text is not None:
        found = pyproject_dependencies(text)
        if found:
            return Seed(_valid(found, notes), "pyproject.toml", None, notes)
        notes.append("pyproject.toml has no [project].dependencies")

    inferred = infer_from_imports(repo_path, notes)
    if inferred:
        return Seed(inferred, "imports", None, notes)
    return None


def parse_environment_yml(text: str, notes: list[str]) -> tuple[tuple[str, ...], str | None]:
    """Conda dependencies (+ the `pip:` subsection) -> pip requirements and the python spec.

    A deliberately small YAML subset: the `dependencies:` list with optional nested `- pip:`.
    """
    reqs: list[str] = []
    python: str | None = None
    in_deps = False
    pip_indent: int | None = None
    for raw in text.splitlines():
        line = re.sub(r"\s+#.*$", "", raw.rstrip())
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        indent = len(line) - len(line.lstrip())
        stripped = line.strip()
        if indent == 0:
            in_deps = stripped.startswith("dependencies:")
            pip_indent = None
            continue
        if not in_deps or not stripped.startswith("-"):
            continue
        item = stripped[1:].strip().strip("'\"")
        if pip_indent is not None and indent > pip_indent:
            req = _pip_item(item, notes)
            if req is not None:
                reqs.append(req)
            continue
        pip_indent = None
        if item.rstrip(":").strip() == "pip" and item.endswith(":"):
            pip_indent = indent
            continue
        m = _CONDA_ITEM_RE.match(item)
        if m is None:
            notes.append(f"environment.yml: unparsed dependency skipped: {item}")
            continue
        name, rest = m.group(1).lower(), m.group(2).strip()
        if name == "python":
            python = _conda_python(rest)
            continue
        if name in CONDA_SKIP or name.startswith(CONDA_SKIP_PREFIXES):
            notes.append(f"environment.yml: conda-only package skipped: {name}")
            continue
        spec = _conda_spec(rest)
        if spec is None:
            notes.append(f"environment.yml: unsupported version spec skipped: {item}")
            spec = ""
        reqs.append(f"{CONDA_TO_PIP.get(name, name)}{spec}")
    return tuple(dict.fromkeys(_valid(reqs, notes))), python


def _conda_spec(rest: str) -> str | None:
    """conda `=1.11` -> `==1.11.*`, `=1.11.0=build` -> `==1.11.0`, `>=1.2` kept as is."""
    rest = rest.replace(" ", "")
    if not rest:
        return ""
    if rest.startswith("=="):
        version = rest[2:].split("=")[0]
        return f"=={version}" if _VERSION_RE.match(version) else None
    if rest.startswith("=") or rest[0].isdigit():
        version = rest.lstrip("=").split("=")[0]
        if not _VERSION_RE.match(version):
            return None
        if version.endswith("*") or version.count(".") >= 2:
            return f"=={version}"
        return f"=={version}.*"
    return rest if _SPEC_RE.match(rest) else None


def _conda_python(rest: str) -> str | None:
    rest = rest.replace(" ", "")
    if not rest:
        return None
    return rest[1:] if rest.startswith("=") and not rest.startswith("==") else rest


def _pip_item(item: str, notes: list[str]) -> str | None:
    if item.startswith(("-", ".", "/", "file:", "~")) or "@ file:" in item:
        notes.append(f"environment.yml: pip option or local path skipped: {item}")
        return None
    return item


def setup_py_requires(text: str) -> list[str] | None:
    """Literal `install_requires=[...]` of `setup(...)` (or a module-level list it names)."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            tree = ast.parse(text)
    except (SyntaxError, ValueError):
        return None
    assigned: dict[str, ast.expr] = {}
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign):
            for target in stmt.targets:
                if isinstance(target, ast.Name):
                    assigned[target.id] = stmt.value
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        for kw in node.keywords:
            if kw.arg != "install_requires":
                continue
            value = kw.value
            if isinstance(value, ast.Name) and value.id in assigned:
                value = assigned[value.id]
            literal = _literal_strings(value)
            if literal is not None:
                return literal
    return None


def _literal_strings(node: ast.expr) -> list[str] | None:
    if not isinstance(node, ast.List | ast.Tuple):
        return None
    try:
        value = ast.literal_eval(node)
    except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
        return None
    if not all(isinstance(v, str) for v in value):
        return None
    return [v.strip() for v in value if v.strip()]


def pyproject_dependencies(text: str) -> list[str] | None:
    try:
        data = tomllib.loads(text)
    except tomllib.TOMLDecodeError:
        return None
    project = data.get("project")
    deps = project.get("dependencies") if isinstance(project, dict) else None
    if isinstance(deps, list) and all(isinstance(d, str) for d in deps):
        return [d.strip() for d in deps if d.strip()]
    return None


def infer_from_imports(
    repo_path: Path,
    notes: list[str],
    max_files: int = DEFAULT_MAX_FILES,
    max_file_bytes: int = DEFAULT_MAX_FILE_BYTES,
) -> tuple[str, ...]:
    """PyPI packages for third-party top-level imports across the repository (unpinned)."""
    files = iter_repo_files(repo_path)
    local: set[str] = set()
    for rel in files:
        p = PurePosixPath(rel)
        local.update(p.parts[:-1])
        if p.suffix == ".py":
            local.add(p.stem)

    modules: set[str] = set()
    scanned = 0
    for rel in files:
        p = PurePosixPath(rel)
        if p.suffix != ".py" or p.name == "setup.py":
            continue
        if scanned >= max_files:
            notes.append(f"import inference stopped after {max_files} files")
            break
        path = repo_path / rel
        try:
            if path.stat().st_size > max_file_bytes:
                continue
            source = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        scanned += 1
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", SyntaxWarning)
                tree = ast.parse(source, filename=rel)
        except (SyntaxError, ValueError):
            notes.append(f"import inference: cannot parse {rel}")
            continue
        modules.update(m for m in imported_modules(tree) if not is_stdlib(m) and m not in local)

    packages: dict[str, str] = {}
    for module in sorted(modules):
        package = package_for_module(module)
        if package is not None:
            packages.setdefault(canonical_name(package), package)
        else:
            notes.append(f"import {module!r} not mapped to a known PyPI package, not installed")
    return tuple(packages.values())


def _valid(lines: list[str], notes: list[str]) -> tuple[str, ...]:
    """Keep only plain `name[extras] spec ; marker` lines (sources are untrusted)."""
    result: list[str] = []
    for line in lines:
        req = parse_requirement(line)
        if req is None or "@" in line or req.spec and not _SPEC_RE.match(req.spec):
            notes.append(f"requirement skipped (unsupported form): {line}")
            continue
        result.append(line)
    return tuple(result)


def _read(path: Path) -> str | None:
    if not path.is_file() or path.is_symlink():
        return None
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
