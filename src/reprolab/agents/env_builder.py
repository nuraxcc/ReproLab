"""Environment Builder: RepoSpec -> sandboxed environment with a retry/fix loop (ADR-0002).

One loop with a shared attempt budget covers both kinds of failure:
- the build fails -> build fixers read the installer log (`DEFAULT_FIXERS`);
- the build succeeds but the import check fails -> import fixers add missing packages or
  switch Python (`IMPORT_FIXERS`), and the environment is rebuilt.

Pyramid semantics: L1 = some attempt built an image; L2 = `imports_ok` (the final image
imports every third-party module of the entrypoints). An image that builds but cannot import
the code is still L1 only, and the trace says so (`env_incomplete`).
"""

import ast
import re
import shutil
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from reprolab.agents.env_fixers import (
    DEFAULT_FIXERS,
    IMPORT_FIXERS,
    Fix,
    FixContext,
    Fixer,
    canonical_name,
    expected_companion,
    parse_requirement,
    strip_buildkit_prefixes,
    unknown_missing_modules,
)
from reprolab.agents.env_seeds import seed_requirements
from reprolab.agents.py_imports import imported_modules, is_stdlib
from reprolab.agents.python_versions import (
    OLD_PYTHONS,
    PYTHON_LADDER,
    parse_python_specifier,
    satisfies_all,
    version_tuple,
)
from reprolab.sandbox import BuildRequest, BuildResult, Sandbox, wheel_cache
from reprolab.sandbox.base import tail
from reprolab.sandbox.wheel_cache import TORCH_CPU_INDEX, split_torch
from reprolab.schemas import EnvAttempt, EnvSpec, RepoSpec
from reprolab.state import RunState
from reprolab.tracing import Tracer

__all__ = [
    "DOCKER_MISSING",
    "EnvBuildError",
    "EnvBuilder",
    "choose_python_version",
    "collect_requirements",
    "entrypoint_imports",
    "import_check_script",
    "imported_modules",
    "resolve_python_version",
]

DOCKER_MISSING = (
    "Docker is not available: install Docker Desktop (https://docs.docker.com/desktop/), "
    "start it and check that `docker info` works"
)
ERROR_TAIL_CHARS = 1500
# Сетевой сбой самой сборки (реестр образов, PyPI) — не свойство репозитория:
# такую попытку повторяем, не тратя попытку ремонта (и в naive тоже).
TRANSIENT_BUILD_RETRIES = 2
_TRANSIENT_BUILD_RE = re.compile(
    r"dial tcp [^\n]*(?:timeout|timed out|refused|unreachable|connection attempt failed)|"
    r"connection attempt failed because the connected party did not properly respond|"
    r"TLS handshake timeout|i/o timeout|net/http: request canceled|"
    r"failed to (?:resolve source metadata|do request)|"
    r"Temporary failure in name resolution|Could not resolve host",
    re.IGNORECASE,
)


def is_transient_build_error(log: str) -> bool:
    """A build failed on the network (registry, index), not on the repository's dependencies."""
    return bool(_TRANSIENT_BUILD_RE.search(log or ""))


_REQ_FILE_RE = re.compile(r"^requirements.*\.txt$", re.IGNORECASE)
# основной файл зависимостей, в порядке приоритета; остальные (docs/, *-dev.txt...) не ставим
MAIN_REQUIREMENT_FILES = (
    "requirements.txt",
    "requirements/base.txt",
    "requirements/main.txt",
    "requirements/requirements.txt",
)
_AUX_REQ_RE = re.compile(r"(dev|test|tests|testing|doc|docs|lint|ci|example|examples)\b", re.I)
_INCLUDE_RE = re.compile(r"^(?:-r|--requirement)(?:\s+|=)?(.+)$")
_KEPT_OPTIONS = ("--index-url", "-i", "--extra-index-url", "--find-links", "-f")


class EnvBuildError(RuntimeError):
    """Build failed for good. Carries the state with the recorded attempts for the report."""

    def __init__(self, message: str, state: RunState) -> None:
        super().__init__(message)
        self.state = state


@dataclass(frozen=True)
class _Built:
    """A successfully built image and how many entrypoint imports failed in it."""

    image: str
    lockfile: str | None
    failed_imports: int


class EnvBuilder:
    name = "env_builder"

    def __init__(
        self,
        sandbox: Sandbox,
        *,
        max_attempts: int = 8,
        fixers: Sequence[Fixer] = DEFAULT_FIXERS,
        import_fixers: Sequence[Fixer] = IMPORT_FIXERS,
        default_python: str = "3.11",
        build_timeout_s: float = 3600.0,
        import_timeout_s: float = 300.0,
        repair_imports: bool = True,
        torch_variant: str = "auto",
        host_has_cuda: bool | None = None,
    ) -> None:
        if torch_variant not in ("auto", "cpu", "cuda"):
            raise ValueError("torch_variant must be auto, cpu or cuda")
        if max_attempts < 1:
            raise ValueError("max_attempts must be >= 1")
        self.sandbox = sandbox
        self.max_attempts = max_attempts
        self.fixers = list(fixers)
        self.import_fixers = list(import_fixers)
        self.default_python = default_python
        self.build_timeout_s = build_timeout_s
        self.import_timeout_s = import_timeout_s
        # False — «наивный» режим (README-baseline): упавшие импорты не чиним, только фиксируем
        self.repair_imports = repair_imports
        self.torch_variant = torch_variant
        # файлы, по которым выбирается CPU/CUDA torch (задаются в run())
        self._variant_files: list[Path] | None = None
        self.host_has_cuda = (
            shutil.which("nvidia-smi") is not None if host_has_cuda is None else host_has_cuda
        )

    def run(self, state: RunState, tracer: Tracer) -> RunState:
        repo = state.repo
        if repo is None:
            raise ValueError("RepoSpec is missing")
        if not repo.local_path:
            raise ValueError("RepoSpec.local_path is missing: the repository must be cloned first")
        repo_path = Path(repo.local_path)
        if not repo_path.is_dir():
            raise ValueError(f"Repository path does not exist: {repo_path}")
        if not self.sandbox.available():
            raise RuntimeError(DOCKER_MISSING)

        requirements, files, notes = collect_requirements(repo_path, repo.dependency_files)
        tracer.emit(
            self.name,
            "requirements_parsed",
            files=files,
            requirements=list(requirements),
            notes=notes,
        )

        declared_python = repo.python_version
        if not files:
            seed = seed_requirements(repo_path)
            if seed is not None:
                requirements = seed.requirements
                if seed.python:
                    declared_python = seed.python
                tracer.emit(
                    self.name,
                    "requirements_inferred",
                    source=seed.source,
                    requirements=list(requirements),
                    python=seed.python,
                    notes=seed.notes,
                )

        python, python_note = choose_python_version(declared_python, self.default_python)
        tracer.emit(
            self.name,
            "python_resolved",
            declared=declared_python,
            python_version=python,
            note=python_note,
        )

        modules, import_notes = entrypoint_imports(repo_path, repo.entrypoints)
        local = entrypoint_local_imports(repo_path, repo.entrypoints)
        self._variant_files = variant_scan_files(repo_path, repo)
        env, built = self._build_and_verify(
            state.run_id, repo_path, python, requirements, modules, import_notes, tracer, local
        )
        if built is None:
            failed = state.model_copy(update={"env": env})
            last_error = env.attempts[-1].error if env.attempts else None
            raise EnvBuildError(
                f"Environment build failed after {len(env.attempts)} attempt(s): "
                f"{_last_line(last_error)}",
                failed,
            )
        if not env.imports_ok:
            tracer.emit(
                self.name,
                "env_incomplete",
                image=env.image,
                failed_imports=built.failed_imports,
                empty_requirements=not requirements,
                note=(
                    "image built (L1) but entrypoint imports fail, L2 not reached"
                    + ("; no requirements were found or inferred" if not requirements else "")
                ),
            )
        return state.model_copy(update={"env": env})

    def _build_and_verify(
        self,
        run_id: str,
        repo_path: Path,
        python: str,
        requirements: tuple[str, ...],
        modules: list[str],
        import_notes: list[str],
        tracer: Tracer,
        local: "LocalImports | None" = None,
    ) -> tuple[EnvSpec, _Built | None]:
        changes: tuple[str, ...] = ()
        variant_reported: str | None = None
        tried: set[tuple[tuple[str, ...], str]] = set()
        attempts: list[EnvAttempt] = []
        built: list[_Built] = []

        for number in range(1, self.max_attempts + 1):
            tracer.emit(
                self.name,
                "attempt_started",
                number=number,
                python_version=python,
                requirements=list(requirements),
            )
            variant, reason = self._torch_variant(repo_path, requirements)
            if variant is not None and variant != variant_reported:
                tracer.emit(self.name, "torch_variant", torch_variant=variant, reason=reason)
                variant_reported = variant
            # пины CPU-torch — только для этой попытки: после смены python их подбирают заново
            build_requirements = requirements
            if variant == "cpu":
                aligned, align_changes = align_torch_family(requirements, python)
                if align_changes:
                    tracer.emit(self.name, "torch_aligned", number=number, changes=align_changes)
                    build_requirements = aligned
                    changes = changes + tuple(align_changes)

            def progress(info: dict[str, object], number: int = number) -> None:
                tracer.emit(self.name, "build_progress", number=number, **info)

            request = BuildRequest(
                run_id=run_id,
                attempt=number,
                python_version=python,
                requirements=build_requirements,
                repo_path=repo_path,
                timeout_s=self.build_timeout_s,
                torch_index_url=TORCH_CPU_INDEX if variant == "cpu" else None,
                progress=progress,
            )
            result = self.sandbox.build(request)
            for retry in range(1, TRANSIENT_BUILD_RETRIES + 1):
                if result.succeeded or not is_transient_build_error(result.stderr_tail):
                    break
                tracer.emit(
                    self.name,
                    "build_retried",
                    number=number,
                    retry=retry,
                    reason="transient network error",
                    error=tail(strip_buildkit_prefixes(result.stderr_tail), 400),
                )
                result = self.sandbox.build(request)
            tried.add((requirements, python))
            fixers: Sequence[Fixer]
            if result.succeeded:
                image = self._image(result)
                tracer.emit(
                    self.name,
                    "env_ready",
                    number=number,
                    image=image,
                    lockfile=result.lockfile,
                    python_version=python,
                    duration_s=round(result.duration_s, 1),
                )
                failures = self._check_imports(image, modules, import_notes, tracer, local)
                attempts.append(
                    EnvAttempt(
                        number=number,
                        python_version=python,
                        succeeded=True,
                        error=failures,
                        changes=list(changes),
                    )
                )
                failed_count = 0 if failures is None else len(failures.splitlines())
                built.append(_Built(image, result.lockfile, failed_count))
                if failures is None:
                    env = EnvSpec(
                        image=image, lockfile=result.lockfile, attempts=attempts, imports_ok=True
                    )
                    return env, built[-1]
                if not self.repair_imports:
                    tracer.emit(self.name, "import_repair_disabled", number=number)
                    break
                fixers, fix_error = self.import_fixers, failures
            else:
                # префиксы BuildKit (`#8 12.3 `) мешают фиксерам и читаемости отчёта
                build_log = strip_buildkit_prefixes(result.stderr_tail)
                error = tail(build_log, ERROR_TAIL_CHARS)
                attempts.append(
                    EnvAttempt(
                        number=number,
                        python_version=python,
                        succeeded=False,
                        error=error,
                        changes=list(changes),
                    )
                )
                tracer.emit(
                    self.name,
                    "attempt_failed",
                    number=number,
                    error=error,
                    duration_s=round(result.duration_s, 1),
                )
                fixers, fix_error = self.fixers, build_log

            if number == self.max_attempts:
                tracer.emit(self.name, "attempts_exhausted", attempts=number)
                break
            fix = self._next_fix(fixers, FixContext(fix_error, requirements, python), tried)
            if fix is None:
                unknown = (
                    unknown_missing_modules(fix_error, requirements) if result.succeeded else []
                )
                if unknown:
                    # имя пакета по имени импорта не угадываем (typosquat), только подсказываем
                    tracer.emit(
                        self.name,
                        "no_fix_found",
                        number=number,
                        guessed=False,
                        modules=unknown,
                        hint="modules without a known PyPI package; add them to a requirements "
                        "file or to IMPORT_TO_PACKAGE",
                    )
                else:
                    tracer.emit(self.name, "no_fix_found", number=number)
                break
            tracer.emit(self.name, "fix_applied", number=number, changes=list(fix.changes))
            requirements, python, changes = fix.requirements, fix.python_version, fix.changes

        if not built:
            return EnvSpec(attempts=attempts), None
        # лучший из собранных образов: меньше всего упавших импортов, при равенстве — последний
        best = min(reversed(built), key=lambda b: b.failed_imports)
        return EnvSpec(image=best.image, lockfile=best.lockfile, attempts=attempts), best

    def _torch_variant(
        self, repo_path: Path, requirements: tuple[str, ...]
    ) -> tuple[str | None, str]:
        if not split_torch(requirements)[0]:
            return None, "no torch packages"
        if self.torch_variant != "auto":
            return self.torch_variant, "configured"
        return choose_torch_variant(repo_path, self.host_has_cuda, self._variant_files)

    @staticmethod
    def _image(result: BuildResult) -> str:
        if result.env_id is None:
            raise RuntimeError("Sandbox reported a successful build without an environment id")
        return result.env_id

    def _next_fix(
        self,
        fixers: Sequence[Fixer],
        ctx: FixContext,
        tried: set[tuple[tuple[str, ...], str]],
    ) -> Fix | None:
        for fixer in fixers:
            fix = fixer(ctx)
            # конфигурацию, которая уже падала, повторно не пробуем
            if fix is not None and (fix.requirements, fix.python_version) not in tried:
                return fix
        return None

    def _check_imports(
        self,
        env_id: str,
        modules: list[str],
        notes: list[str],
        tracer: Tracer,
        local: "LocalImports | None" = None,
    ) -> str | None:
        """None if every module imports; otherwise the failure text (one module per line).

        Phase 1: third-party modules of the entrypoints. Phase 2 (only if phase 1 passed):
        the entrypoints' first-level local modules — author code, in the container without
        network — so a removed API used inside them (e.g. `scipy...eigen.arpack`) is repaired
        in this stage, not discovered at smoke time. Only dependency errors (ImportError,
        ModuleNotFoundError, AttributeError) of phase 2 count; anything else is a note.
        """
        third_party = self._check_third_party(env_id, modules, notes, tracer)
        if third_party is not None or local is None or not local.modules:
            return third_party
        return self._check_local(env_id, local, tracer)

    def _check_local(self, env_id: str, local: "LocalImports", tracer: Tracer) -> str | None:
        result = self.sandbox.exec(
            env_id,
            ["python", "-c", import_check_script(local.modules, local.paths)],
            timeout=min(self.import_timeout_s, LOCAL_IMPORT_TIMEOUT_S),
            network=False,
        )
        counted: list[str] = []
        ignored: list[str] = []
        if result.timed_out:
            ignored.append("local import check timed out (module runs code at import?)")
        for line in result.stdout_tail.splitlines():
            if not line.strip():
                continue
            parts = line.split(": ", 2)
            exc = parts[1] if len(parts) == 3 else ""
            missing = re.search(r"No module named '([^']+)'", line)
            local_top = missing is not None and missing.group(1).split(".")[0] in local.tops
            if exc in _DEPENDENCY_ERRORS and not local_top:
                counted.append(line)
            else:
                ignored.append(line)
        tracer.emit(
            self.name,
            "local_imports_checked",
            ok=not counted,
            modules=local.modules,
            failed=counted,
            ignored=ignored,
        )
        return tail("\n".join(counted), ERROR_TAIL_CHARS) if counted else None

    def _check_third_party(
        self, env_id: str, modules: list[str], notes: list[str], tracer: Tracer
    ) -> str | None:
        result = self.sandbox.exec(
            env_id,
            ["python", "-c", import_check_script(modules)],
            timeout=self.import_timeout_s,
            network=False,
        )
        ok = result.exit_code == 0
        failed = [line for line in result.stdout_tail.splitlines() if line.strip()]
        stderr = None if ok else tail(result.stderr_tail, ERROR_TAIL_CHARS)
        tracer.emit(
            self.name,
            "imports_checked",
            ok=ok,
            modules=modules,
            failed=failed,
            notes=notes,
            stderr=stderr,
        )
        if ok:
            return None
        text = tail("\n".join(failed) or (stderr or "").strip(), ERROR_TAIL_CHARS)
        return text or f"import check failed (exit {result.exit_code})"


# --- torch variant --------------------------------------------------------------------------


def align_torch_family(
    requirements: tuple[str, ...], python_version: str
) -> tuple[tuple[str, ...], list[str]]:
    """CPU builds: pin an unpinned torch to the newest CPU build for this Python and unpinned
    torchvision/torchaudio to the release paired with it, so the separately installed family
    stays a matching set (checked against the CPU index)."""
    reqs = {r.key: r for r in map(parse_requirement, requirements) if r is not None}
    torch = reqs.get("torch")
    if torch is None:
        return requirements, []
    replace: dict[str, str] = {}
    changes: list[str] = []
    torch_version = torch.pinned_version
    if torch_version is None and not torch.spec:
        torch_version = wheel_cache.newest_cpu_torch(python_version)
        if torch_version is not None:
            replace["torch"] = torch.with_spec(f"=={torch_version}")
            changes.append(
                f"{torch.raw} -> {replace['torch']}: newest CPU build for python {python_version}"
            )
    if torch_version is not None:
        for companion in ("torchvision", "torchaudio"):
            req = reqs.get(companion)
            expected = expected_companion(torch_version, companion)
            if req is None or req.spec or expected is None:
                continue
            if not wheel_cache.index_has(companion, f"{expected}.", python_version):
                continue  # пары нет в индексе — оставляем выбор резолверу
            replace[companion] = req.with_spec(f"=={expected}.*")
            changes.append(f"{req.raw} -> {replace[companion]}: paired with torch {torch_version}")
    lines = tuple(
        replace.get(canonical_name(r.name), line) if (r := parse_requirement(line)) else line
        for line in requirements
    )
    return lines, changes


_CUDA_USE_RE = re.compile(r"\.cuda\(|device\s*=\s*['\"]cuda|torch\.device\(\s*['\"]cuda")
_GUARD_RE = re.compile(r"cuda|gpu|device", re.IGNORECASE)
_MAX_SCAN_FILES = 2000


def variant_scan_files(repo_path: Path, repo: RepoSpec) -> list[Path]:
    """Files whose CUDA use decides the torch variant: the scripts that will be run
    (README commands, else the top entrypoint) and their first-level local modules."""
    from reprolab.agents.repo_analyzer import script_of

    scripts: list[str] = []
    for cmd in repo.commands:
        script = script_of(cmd.command)
        if script is not None:
            scripts.append(f"{cmd.workdir}/{script}" if cmd.workdir else script)
    if not scripts:
        scripts = list(repo.entrypoints[:1])
    files: list[Path] = []
    for script in dict.fromkeys(scripts):
        path = _inside_repo(repo_path, repo_path / script.split()[0])
        if path is None or not path.is_file():
            continue
        files.append(path)
        rel_dirs = [path.parent, repo_path, repo_path / "src"]
        for module in entrypoint_local_imports(repo_path, [script]).modules:
            rel = Path(*module.split("."))
            for d in rel_dirs:
                for candidate in (d / f"{rel}.py", d / rel / "__init__.py"):
                    inside = _inside_repo(repo_path, candidate)
                    if inside is not None and inside.is_file() and inside not in files:
                        files.append(inside)
    return files


def choose_torch_variant(
    repo_path: Path, host_has_cuda: bool, files: Sequence[Path] | None = None
) -> tuple[str, str]:
    """`cpu` unless the code needs a GPU: some CUDA use is not behind a CUDA check.

    A use is guarded when it sits under an `if`/ternary whose test mentions cuda/gpu/device
    (`if torch.cuda.is_available():`, `if args.cuda:`). One unguarded `.cuda()` is enough to
    crash on CPU torch (real DGI run: `tot = tot.cuda()` after a guarded block).
    CPU wheels are ~10x smaller than CUDA ones (no nvidia-* packages).
    """
    if not host_has_cuda:
        return "cpu", "host has no CUDA (nvidia-smi not found)"
    uses = 0
    candidates = sorted(repo_path.rglob("*.py")) if files is None else list(files)
    for i, path in enumerate(candidates):
        if i >= _MAX_SCAN_FILES or ".git" in path.parts:
            break
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        if not _CUDA_USE_RE.search(text):
            continue
        rel = path.resolve().relative_to(repo_path.resolve()).as_posix()
        unguarded = _unguarded_cuda_line(text)
        if unguarded is not None:
            return "cuda", f"unguarded CUDA use in {rel}:{unguarded}"
        uses += 1
    if uses:
        return "cpu", "every CUDA use is behind a CUDA availability check"
    return "cpu", "code does not use CUDA"


def _unguarded_cuda_line(source: str) -> int | None:
    """Line of the first CUDA use outside a CUDA check; unparsable code counts as unguarded."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            tree = ast.parse(source)
    except (SyntaxError, ValueError):
        return 1
    guarded: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.If | ast.IfExp | ast.While) and _GUARD_RE.search(
            ast.unparse(node.test)
        ):
            body = node.body if isinstance(node.body, list) else [node.body]
            for part in body:
                guarded.update(id(sub) for sub in ast.walk(part))
    for node in ast.walk(tree):
        if id(node) in guarded:
            continue
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "cuda"
        ):
            return node.lineno
        if (
            isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and node.value.startswith("cuda")
            and _is_device_value(tree, node)
        ):
            return node.lineno
    return None


def _is_device_value(tree: ast.Module, constant: ast.Constant) -> bool:
    """`device="cuda"` keyword or `torch.device("cuda")` argument."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            if any(kw.arg == "device" and kw.value is constant for kw in node.keywords):
                return True
            func = node.func
            if (
                isinstance(func, ast.Attribute)
                and func.attr == "device"
                and node.args
                and node.args[0] is constant
            ):
                return True
    return False


# --- requirements ---------------------------------------------------------------------------


def is_requirements_file(rel: str) -> bool:
    """`requirements*.txt` anywhere, or any `.txt` inside a `requirements/` directory."""
    p = PurePosixPath(rel)
    return bool(_REQ_FILE_RE.match(p.name)) or (
        p.parent.name == "requirements" and p.suffix == ".txt"
    )


def select_requirement_files(candidates: Sequence[str]) -> tuple[list[str], list[str]]:
    """Pick the main requirements file; return (selected, auxiliary files not installed)."""
    reqs = sorted(dict.fromkeys(c for c in candidates if is_requirements_file(c)))
    for main in MAIN_REQUIREMENT_FILES:
        if main in reqs:
            return [main], [r for r in reqs if r != main]
    # единственный корневой requirements*.txt, не похожий на dev/test/docs, тоже считаем основным
    root = [r for r in reqs if "/" not in r and not _AUX_REQ_RE.search(r.removesuffix(".txt"))]
    if len(root) == 1:
        return root, [r for r in reqs if r != root[0]]
    return [], reqs


def collect_requirements(
    repo_path: Path, dependency_files: Sequence[str]
) -> tuple[tuple[str, ...], list[str], list[str]]:
    """Return (requirement lines, files used, notes about what was skipped)."""
    notes: list[str] = []
    for other in dependency_files:
        if not is_requirements_file(other):
            notes.append(f"dependency file not handled yet: {other}")
    files, aux = select_requirement_files(dependency_files)
    if not files:
        found = [p.name for p in repo_path.glob("requirements*.txt") if p.is_file()]
        found += [f"requirements/{p.name}" for p in repo_path.glob("requirements/*.txt")]
        files, aux_found = select_requirement_files(found)
        aux = sorted(set(aux) | set(aux_found))
    for rel in aux:
        notes.append(f"requirements file not installed (not the main one): {rel}")

    lines: list[str] = []
    for rel in files:
        path = _inside_repo(repo_path, repo_path / rel)
        if path is None or not path.is_file():
            notes.append(f"requirements file not found: {rel}")
            continue
        lines += parse_requirements_file(path, repo_path, notes)
    return tuple(dict.fromkeys(lines)), files, notes


def parse_requirements_file(
    path: Path, repo_root: Path, notes: list[str], depth: int = 0
) -> list[str]:
    """Parse a pip requirements file. `-r` includes are followed one level deep."""
    text = path.read_text(encoding="utf-8", errors="replace").replace("\\\n", " ")
    lines: list[str] = []
    for raw in text.splitlines():
        line = re.sub(r"(^|\s)#.*$", "", raw).strip()
        if not line:
            continue
        include = _INCLUDE_RE.match(line)
        if include:
            target = include.group(1).strip()
            nested = _inside_repo(repo_root, path.parent / target)
            if depth >= 1:
                notes.append(f"nested include ignored: {line} (in {path.name})")
            elif nested is None or not nested.is_file():
                notes.append(f"included file not found: {target}")
            else:
                lines += parse_requirements_file(nested, repo_root, notes, depth + 1)
        elif line.startswith(("-e", "--editable")):
            notes.append(f"editable requirement skipped: {line}")
        elif line.startswith(("-c", "--constraint")):
            notes.append(f"constraints file ignored: {line}")
        elif _is_local_requirement(line):
            # путь внутри репо в контексте сборки недоступен (репо копируется позже)
            notes.append(f"local path requirement skipped: {line}")
        elif line.startswith(_KEPT_OPTIONS):
            lines.append(line)
        elif line.startswith("-"):
            notes.append(f"unsupported option skipped: {line}")
        else:
            lines.append(line)
    return lines


def _is_local_requirement(line: str) -> bool:
    """`.`, `./pkg`, `/abs`, `file:...`, `name @ file:...`, `-f ./wheels`."""
    if line.startswith((".", "/", "file:", "~")) or re.search(r"@\s*file:", line):
        return True
    m = re.match(r"^(?:-f|--find-links)(?:\s+|=)?(\S+)", line)
    return m is not None and not m.group(1).startswith(("http://", "https://"))


def _inside_repo(repo_root: Path, path: Path) -> Path | None:
    # защита от `-r ../../etc/...`: читаем только файлы внутри репозитория
    resolved = path.resolve()
    return resolved if resolved.is_relative_to(repo_root.resolve()) else None


# --- python version -------------------------------------------------------------------------


def resolve_python_version(declared: str | None, default: str) -> str:
    return choose_python_version(declared, default)[0]


def choose_python_version(declared: str | None, default: str) -> tuple[str, str | None]:
    """Pick a base-image Python for a declared specifier; returns (version, note).

    Highest version from `PYTHON_LADDER` that is <= `default` and satisfies every clause;
    if none, the highest satisfying one; versions below the ladder (3.7) are clamped to 3.7.
    """
    if not declared or declared.strip() in ("*", ""):
        return default, None
    clauses = parse_python_specifier(declared)
    if clauses is None:
        return default, f"cannot parse python requirement {declared!r}, using {default}"
    ok = [v for v in PYTHON_LADDER if satisfies_all(v, clauses)]
    not_newer = [v for v in ok if version_tuple(v) <= version_tuple(default)]
    if not_newer:
        return not_newer[0], None
    if ok:
        return ok[-1], None
    if any(satisfies_all(v, clauses) for v in OLD_PYTHONS):
        oldest = PYTHON_LADDER[-1]
        return oldest, f"python {declared} is older than supported, clamped to {oldest}"
    return default, f"no supported python satisfies {declared!r}, using {default}"


def _last_line(text: str | None) -> str:
    if not text:
        return "unknown error"
    lines = [line for line in text.strip().splitlines() if line.strip()]
    return lines[-1].strip() if lines else "unknown error"


# --- import check ---------------------------------------------------------------------------


def entrypoint_imports(repo_path: Path, entrypoints: Sequence[str]) -> tuple[list[str], list[str]]:
    """Top-level third-party modules imported by the entrypoints (stdlib and local excluded)."""
    modules: set[str] = set()
    notes: list[str] = []
    for entry in entrypoints:
        parts = entry.split()
        script = parts[0] if parts else ""
        if not script.endswith(".py"):
            notes.append(f"entrypoint is not a .py file, skipped: {entry}")
            continue
        path = _inside_repo(repo_path, repo_path / script)
        if path is None or not path.is_file():
            notes.append(f"entrypoint not found: {script}")
            continue
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", SyntaxWarning)
                tree = ast.parse(path.read_text(encoding="utf-8", errors="replace"))
        except SyntaxError as exc:
            notes.append(f"cannot parse {script}: {exc.msg} (line {exc.lineno})")
            continue
        search_dirs = [repo_path, repo_path / "src", path.parent]
        for name in imported_modules(tree):
            if is_stdlib(name) or _is_local(name, search_dirs):
                continue
            modules.add(name)
    return sorted(modules), notes


_DEPENDENCY_ERRORS = frozenset({"ImportError", "ModuleNotFoundError", "AttributeError"})
LOCAL_IMPORT_TIMEOUT_S = 120.0
_SAFE_REL_PATH_RE = re.compile(r"^[A-Za-z0-9_.][A-Za-z0-9_./-]*$")


@dataclass(frozen=True)
class LocalImports:
    modules: list[str]  # dotted, e.g. `utils.process`
    paths: list[str]  # каталоги скриптов относительно корня репо
    tops: frozenset[str]  # имена верхнего уровня локальных модулей


def entrypoint_local_imports(repo_path: Path, entrypoints: Sequence[str]) -> LocalImports:
    """First-level repository modules imported by the entrypoints (`from utils import process`
    -> `utils.process`). Imports guarded by try/except ImportError are skipped."""
    modules: set[str] = set()
    paths: list[str] = []
    for entry in entrypoints:
        script = entry.split()[0] if entry.split() else ""
        path = _inside_repo(repo_path, repo_path / script) if script.endswith(".py") else None
        if path is None or not path.is_file():
            continue
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", SyntaxWarning)
                tree = ast.parse(path.read_text(encoding="utf-8", errors="replace"))
        except (SyntaxError, ValueError):
            continue
        rel_dir = path.parent.relative_to(repo_path.resolve()).as_posix()
        if rel_dir not in paths:
            paths.append(rel_dir)
        search_dirs = [path.parent, repo_path, repo_path / "src"]
        guarded = _guarded_ids(tree)
        for node in ast.walk(tree):
            if id(node) in guarded:
                continue
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                names = [_submodule(node.module, alias.name, search_dirs) for alias in node.names]
            else:
                continue
            for name in names:
                top = name.split(".")[0]
                if not is_stdlib(top) and _is_local(top, search_dirs):
                    modules.add(name)
    if "src" not in paths and (repo_path / "src").is_dir():
        paths.append("src")
    tops = frozenset(m.split(".")[0] for m in modules)
    return LocalImports(sorted(modules), paths, tops)


def _submodule(module: str, name: str, search_dirs: Sequence[Path]) -> str:
    rel = Path(*module.split("."))
    for d in search_dirs:
        package = d / rel
        if not package.is_dir():
            continue
        # сравнение с учётом регистра: на Windows `DGI.py` «находит» `dgi.py`
        entries = {p.name for p in package.iterdir()}
        if f"{name}.py" in entries or (name in entries and (package / name).is_dir()):
            return f"{module}.{name}"
    return module


def _guarded_ids(tree: ast.Module) -> set[int]:
    """Ids of nodes inside `try: ... except ImportError` (optional imports)."""
    guarded: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Try) and any(
            h.type is None
            or (isinstance(h.type, ast.Name) and h.type.id in ("ImportError", "Exception"))
            for h in node.handlers
        ):
            for stmt in node.body:
                guarded.update(id(sub) for sub in ast.walk(stmt))
    return guarded


def _is_local(name: str, search_dirs: Sequence[Path]) -> bool:
    return any((d / f"{name}.py").is_file() or (d / name).is_dir() for d in search_dirs)


def import_check_script(modules: Sequence[str], paths: Sequence[str] = ()) -> str:
    """Python snippet that imports each module and prints the failures, one per line.

    `paths` (relative to the repository root, the container's working directory) are put
    in front of `sys.path`, as Python does for the directory of a script.
    """
    for name in modules:
        if not name or not all(part.isidentifier() for part in name.split(".")):
            raise ValueError(f"Invalid module name: {name!r}")
    for path in paths:
        if not _SAFE_REL_PATH_RE.match(path) or ".." in path.split("/"):
            raise ValueError(f"Invalid path: {path!r}")
    return (
        "import importlib, os, sys\n"
        f"sys.path[:0] = [os.path.abspath(p) for p in {list(paths)!r}]\n"
        "failed = []\n"
        f"for name in {sorted(modules)!r}:\n"
        "    try:\n"
        "        importlib.import_module(name)\n"
        "    except Exception as exc:\n"
        # одна строка на модуль: многострочные сообщения склеиваем
        "        msg = ' '.join(str(exc).split())\n"
        "        failed.append(f'{name}: {type(exc).__name__}: {msg}')\n"
        "print('\\n'.join(failed))\n"
        "sys.exit(1 if failed else 0)\n"
    )
