"""Repo Analyzer: deterministic static analysis of an ML research repository -> `RepoSpec`.

M1 version is purely static (no LLM): files are read and parsed with `ast`/regex,
nothing from the analyzed repository is ever executed. An LLM step (e.g. mapping
claims to commands, reading configs/data loaders) can be added later on top of the
`RepoSpec` produced here.
"""

import ast
import os
import re
import shlex
import shutil
import subprocess
import tomllib
import warnings
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath, PureWindowsPath
from urllib.parse import urlsplit

from reprolab.schemas import RepoSpec, RunCommand
from reprolab.security import redact_url
from reprolab.state import RunState
from reprolab.tracing import Tracer

__all__ = ["RepoAnalyzer", "redact_url"]  # redact_url переехал в reprolab.security

SKIP_DIRS = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        ".venv",
        "venv",
        "env",
        ".env",
        "node_modules",
        "site-packages",
        "__pycache__",
        ".tox",
        ".nox",
        ".mypy_cache",
        ".pytest_cache",
        "build",
        "dist",
    }
)

FRAMEWORK_BY_MODULE = {
    "torch": "pytorch",
    "tensorflow": "tensorflow",
    "keras": "tensorflow",
    "jax": "jax",
    "flax": "jax",
}

ENTRYPOINT_PREFIXES = ("train", "main", "run", "execute")
DEPENDENCY_FILE_NAMES = frozenset(
    {
        "setup.py",
        "setup.cfg",
        "pyproject.toml",
        "environment.yml",
        "environment.yaml",
        "Pipfile",
    }
)
README_NAMES = ("README.md", "README.rst", "README.txt", "README", "readme.md", "Readme.md")

# http:// и git:// не шифруются: MITM может подменить код, который мы потом запускаем
ALLOWED_URL_SCHEMES = ("https", "ssh")
SCP_LIKE_URL = re.compile(r"^[\w.-]+@[\w.-]+:[\w./~-]+$")
SAFE_RUN_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
SHA_RE = re.compile(r"^[0-9a-f]{40}([0-9a-f]{24})?$")
FENCE_RE = re.compile(r"^\s*(```|~~~)")
ENV_ASSIGN_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")

DEFAULT_MAX_FILES = 2000
DEFAULT_MAX_FILE_BYTES = 1_000_000
DEFAULT_CLONE_TIMEOUT_S = 300.0


@dataclass
class _PyScan:
    framework_counts: Counter[str] = field(default_factory=Counter)
    main_guard_files: list[str] = field(default_factory=list)
    scanned: int = 0
    skipped_unparsable: list[str] = field(default_factory=list)
    truncated: bool = False


class RepoAnalyzer:
    """Static analyzer. Produces `RepoSpec` without running any repository code.

    Note: `RunCommand.claim_ids` are left empty. Mapping claims to commands needs the
    `PaperSpec` and semantic understanding (LLM step, planned later).
    """

    name = "repo_analyzer"

    def __init__(
        self,
        workspace: Path = Path("workspace"),
        clone_timeout_s: float = DEFAULT_CLONE_TIMEOUT_S,
        max_files: int = DEFAULT_MAX_FILES,
        max_file_bytes: int = DEFAULT_MAX_FILE_BYTES,
        benchmarks_path: Path | None = None,
    ) -> None:
        self.workspace = workspace
        self.clone_timeout_s = clone_timeout_s
        self.max_files = max_files
        self.max_file_bytes = max_file_bytes
        self.benchmarks_path = benchmarks_path

    def run(self, state: RunState, tracer: Tracer) -> RunState:
        repo_dir, commit = self._acquire(state, tracer)

        dep_files = find_dependency_files(repo_dir)
        tracer.emit(self.name, "deps_detected", dependency_files=dep_files)

        scan = self._scan_python(repo_dir)
        framework = pick_framework(scan.framework_counts)
        tracer.emit(
            self.name,
            "framework_detected",
            framework=framework,
            counts=dict(scan.framework_counts),
            files_scanned=scan.scanned,
            skipped_unparsable=scan.skipped_unparsable,
            truncated=scan.truncated,
        )

        readme_cmds = [
            c
            for c in extract_readme_invocations(repo_dir)
            if _is_repo_file(repo_dir, c.script_path)
        ]
        readme_scripts = [c.script_path for c in readme_cmds]
        entrypoints = rank_entrypoints(scan.main_guard_files, readme_scripts)
        tracer.emit(
            self.name,
            "entrypoints_detected",
            entrypoints=entrypoints,
            readme_commands=[{"argv": c.argv, "workdir": c.workdir} for c in readme_cmds],
        )

        if readme_cmds:
            commands = [RunCommand(command=c.argv, workdir=c.workdir) for c in readme_cmds]
        elif entrypoints:
            commands = [RunCommand(command=["python", entrypoints[0]])]
        else:
            commands = []

        if not entrypoints:
            # L0 пирамиды не пройдёт, но RepoSpec всё равно отдаём Scorer'у
            tracer.emit(self.name, "no_entrypoint")

        spec = RepoSpec(
            url=redact_url(state.input.repo_url),
            commit=commit,
            framework=framework,
            entrypoints=entrypoints,
            dependency_files=dep_files,
            python_version=detect_python_version(repo_dir),
            commands=commands,
            local_path=str(repo_dir),
        )
        return state.model_copy(update={"repo": spec})

    # --- acquisition -----------------------------------------------------------------

    def _acquire(self, state: RunState, tracer: Tracer) -> tuple[Path, str | None]:
        url = state.input.repo_url
        local = Path(url)
        if local.is_dir():
            repo_dir = local.resolve()
            commit = read_head_sha(repo_dir)
            tracer.emit(self.name, "local_repo", path=str(repo_dir), commit=commit)
            return repo_dir, commit

        validate_remote_url(url)
        if not SAFE_RUN_ID.match(state.run_id):
            raise ValueError(f"Unsafe run_id for a workspace path: {state.run_id!r}")
        target = (self.workspace / state.run_id / "repo").resolve()
        if target.exists() and any(target.iterdir()):
            raise FileExistsError(f"Clone target is not empty: {target}")
        target.parent.mkdir(parents=True, exist_ok=True)

        safe_url = redact_url(url)
        pin = self._pinned_commit(url)
        tracer.emit(self.name, "clone_started", url=safe_url, target=str(target), pin=pin)
        if pin is None:
            self._clone(url, target)
        else:
            self._clone(url, target, pin=pin)
        commit = read_head_sha(target)
        if pin is not None and commit != pin:
            raise RuntimeError(f"checked out {commit}, expected the pinned commit {pin}")
        tracer.emit(self.name, "clone_finished", url=safe_url, commit=commit)
        return target, commit

    def _pinned_commit(self, url: str) -> str | None:
        """`commit:` of the benchmark entry for this repo: the run uses that exact snapshot."""
        if self.benchmarks_path is None:
            return None
        # ленивый импорт: paper_parser тянет arXiv-клиент, анализатору он не нужен
        from reprolab.agents.paper_parser import find_benchmark_entry

        entry = find_benchmark_entry(url, self.benchmarks_path)
        raw = entry.get("commit") if entry else None
        if raw is None:
            return None
        pin = str(raw).strip().lower()
        if not SHA_RE.match(pin):
            raise ValueError(f"benchmark commit must be a full SHA, got {raw!r}")
        return pin

    def _clone(self, url: str, target: Path, *, pin: str | None = None) -> None:
        git = shutil.which("git")
        if git is None:
            raise RuntimeError("git executable not found in PATH")
        config = [
            "-c",
            "protocol.ext.allow=never",
            "-c",
            "protocol.file.allow=never",
            "-c",
            # иначе на Windows git может переписать окончания строк в файлах авторов
            "core.autocrlf=false",
            # LFS не скачиваем: `.lfsconfig` репозитория задаёт lfs.url (SSRF, объём без границ)
            "-c",
            "filter.lfs.smudge=",
            "-c",
            "filter.lfs.process=",
            "-c",
            "filter.lfs.required=false",
            "-c",
            # пустое значение сбрасывает все помощники: Credential Manager не подставит токен
            # пользователя для чужого хоста
            "credential.helper=",
        ]
        # без интерактивного запроса пароля: приватный репо без токена должен падать, а не висеть
        env = {
            **os.environ,
            "GIT_TERMINAL_PROMPT": "0",
            "GCM_INTERACTIVE": "never",
            "GIT_LFS_SKIP_SMUDGE": "1",
        }
        if pin is None:
            clone = [git, *config, "clone", "--depth", "1", "--no-recurse-submodules"]
            steps = [("clone", [*clone, "--", url, str(target)])]
        else:
            # скачиваем только закреплённый коммит: clone HEAD + fetch тянули бы репозиторий дважды
            tgt = ["-C", str(target)]
            steps = [
                ("init", [git, *config, "init", "-q", str(target)]),
                ("remote add", [git, *config, *tgt, "remote", "add", "origin", url]),
                (
                    "fetch",
                    [git, *config, *tgt, "fetch", "-q", "--depth", "1", "--no-tags", "origin", pin],
                ),
                (
                    "checkout",
                    [git, *config, *tgt, "-c", "advice.detachedHead=false", "checkout", "-q", pin],
                ),
            ]
        for verb, args in steps:
            try:
                subprocess.run(
                    args,
                    check=True,
                    capture_output=True,
                    text=True,
                    timeout=self.clone_timeout_s,
                    env=env,
                )
            except subprocess.TimeoutExpired as exc:
                raise RuntimeError(f"git {verb} timed out after {self.clone_timeout_s}s") from exc
            except subprocess.CalledProcessError as exc:
                tail = (exc.stderr or "").strip()[-500:]
                tail = tail.replace(url, redact_url(url))
                what = f"git {verb}" if pin is None else f"git {verb} of the pinned commit {pin}"
                raise RuntimeError(f"{what} failed (exit {exc.returncode}): {tail}") from exc
        # origin с токеном нужен был только для скачивания
        self._scrub_remote(git, url, target, env)

    def _scrub_remote(self, git: str, url: str, target: Path, env: dict[str, str]) -> None:
        """Remove credentials from `.git/config` of our own fresh clone.

        `git clone https://token@host/...` stores the URL with the token as `origin`.
        """
        try:
            subprocess.run(
                [git, "-C", str(target), "remote", "set-url", "origin", redact_url(url)],
                check=True,
                capture_output=True,
                text=True,
                timeout=60,
                env=env,
            )
        except (subprocess.TimeoutExpired, subprocess.CalledProcessError) as exc:
            raise RuntimeError("failed to remove credentials from the cloned remote URL") from exc

    # --- python sources --------------------------------------------------------------

    def _scan_python(self, repo_dir: Path) -> _PyScan:
        scan = _PyScan()
        for rel in iter_repo_files(repo_dir, suffix=".py"):
            if scan.scanned >= self.max_files:
                scan.truncated = True
                break
            path = repo_dir / rel
            try:
                if path.stat().st_size > self.max_file_bytes:
                    continue
                source = path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            scan.scanned += 1
            try:
                # чужой код часто даёт SyntaxWarning (невалидные escape) — это не наша ошибка
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", SyntaxWarning)
                    tree = ast.parse(source, filename=rel)
            except (SyntaxError, ValueError):
                scan.skipped_unparsable.append(rel)
                continue
            for fw in imported_frameworks(tree):
                scan.framework_counts[fw] += 1
            if has_main_guard(tree) or (
                is_top_level_script(tree) and not _is_excluded_script_path(rel)
            ):
                scan.main_guard_files.append(rel)
        return scan


# --- helpers (module-level for unit testing) ----------------------------------------


def iter_repo_files(repo_dir: Path, suffix: str | None = None) -> list[str]:
    """Relative POSIX paths of regular files, sorted; skips vendored/hidden dirs and symlinks."""
    found: list[str] = []
    for root, dirs, files in os.walk(repo_dir, followlinks=False):
        dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS and not d.startswith("."))
        root_path = Path(root)
        for name in sorted(files):
            if suffix is not None and not name.endswith(suffix):
                continue
            full = root_path / name
            if full.is_symlink():
                continue
            found.append(full.relative_to(repo_dir).as_posix())
    return sorted(found)


def find_dependency_files(repo_dir: Path) -> list[str]:
    result = []
    for rel in iter_repo_files(repo_dir):
        p = PurePosixPath(rel)
        if (
            p.name in DEPENDENCY_FILE_NAMES
            or (p.name.startswith("requirements") and p.suffix == ".txt")
            or (p.parent.name == "requirements" and p.suffix == ".txt")
        ):
            result.append(rel)
    return sorted(result)


def imported_frameworks(tree: ast.Module) -> set[str]:
    """Frameworks imported by a module (counted once per file)."""
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            modules = [node.module]
        else:
            continue
        for mod in modules:
            fw = FRAMEWORK_BY_MODULE.get(mod.split(".")[0])
            if fw is not None:
                found.add(fw)
    return found


def pick_framework(counts: Counter[str]) -> str | None:
    if not counts:
        return None
    # при равенстве — детерминированно по имени
    return sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]


def has_main_guard(tree: ast.Module) -> bool:
    return any(isinstance(node, ast.If) and _is_main_check(node.test) for node in tree.body)


def is_top_level_script(tree: ast.Module) -> bool:
    """Script without a main guard: a module-level loop or a call of a bare name (`main()`).

    Research code (e.g. DGI's execute.py) often trains directly at import time.
    Attribute calls (`sys.path.insert(...)`, `matplotlib.use("Agg")`) and assignments of
    calls (`x = f()`) are not enough — that is common in libraries and configs.
    """
    return any(
        isinstance(node, ast.For | ast.While)
        or (
            isinstance(node, ast.Expr)
            and isinstance(node.value, ast.Call)
            and isinstance(node.value.func, ast.Name)
        )
        for node in tree.body
    )


_NON_SCRIPT_DIRS = frozenset({"docs", "doc", "tests", "test"})


def _is_excluded_script_path(rel: str) -> bool:
    """Files never treated as top-level scripts: package inits, tests, docs."""
    p = PurePosixPath(rel)
    name = p.name
    if name in ("__init__.py", "conftest.py"):
        return True
    if name.startswith("test_") or name.endswith("_test.py"):
        return True
    return any(part in _NON_SCRIPT_DIRS for part in p.parts[:-1])


def _is_main_check(test: ast.expr) -> bool:
    if not (isinstance(test, ast.Compare) and len(test.ops) == 1):
        return False
    if not isinstance(test.ops[0], ast.Eq):
        return False
    sides = [test.left, test.comparators[0]]
    has_name = any(isinstance(s, ast.Name) and s.id == "__name__" for s in sides)
    has_main = any(isinstance(s, ast.Constant) and s.value == "__main__" for s in sides)
    return has_name and has_main


def rank_entrypoints(main_guard_files: list[str], readme_scripts: list[str]) -> list[str]:
    """README-referenced scripts first, then train*/main*/run* names, then shallower paths."""
    readme_set = set(readme_scripts)
    candidates = {f for f in main_guard_files if not _is_packaging_script(f)} | readme_set

    def key(rel: str) -> tuple[int, int, int, str]:
        p = PurePosixPath(rel)
        named = p.stem.lower().startswith(ENTRYPOINT_PREFIXES)
        return (rel not in readme_set, not named, len(p.parts), rel)

    return sorted(candidates, key=key)


def find_readme(repo_dir: Path) -> Path | None:
    for name in README_NAMES:
        p = repo_dir / name
        if p.is_file() and not p.is_symlink():
            return p
    return None


@dataclass(frozen=True)
class ReadmeCommand:
    argv: list[str]
    # каталог, в который README делает `cd` перед запуском (относительно корня репо)
    workdir: str | None = None

    @property
    def script_path(self) -> str:
        """Script path relative to the repository root."""
        script = script_of(self.argv) or ""
        return str(PurePosixPath(self.workdir) / script) if self.workdir else script


def extract_readme_invocations(repo_dir: Path) -> list[ReadmeCommand]:
    readme = find_readme(repo_dir)
    if readme is None:
        return []
    try:
        text = readme.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []
    return parse_readme_invocations(text)


def extract_readme_commands(repo_dir: Path) -> list[list[str]]:
    return [c.argv for c in extract_readme_invocations(repo_dir)]


def parse_readme_commands(text: str) -> list[list[str]]:
    """`python <file>.py ...` commands from fenced code blocks, deduplicated, in order."""
    return [c.argv for c in parse_readme_invocations(text)]


def parse_readme_invocations(text: str) -> list[ReadmeCommand]:
    """Like `parse_readme_commands`, but tracks `cd <dir>` and `( ... )` subshells in a block."""
    found: list[ReadmeCommand] = []
    in_block = False
    pending = ""
    cwd: PurePosixPath | None = None
    for raw in text.splitlines():
        if FENCE_RE.match(raw):
            in_block = not in_block
            pending = ""
            cwd = None  # каждый блок кода начинается из корня репо
            continue
        if not in_block:
            continue
        line = raw.rstrip()
        if line.endswith("\\"):
            pending += line[:-1] + " "
            continue
        line = pending + line
        pending = ""
        segments = _shell_segments(_strip_prompt(line))
        if segments is None:
            continue
        stack: list[PurePosixPath | None] = []
        for kind, tokens in segments:
            if kind == "(":
                stack.append(cwd)
                continue
            if kind == ")":
                if stack:
                    cwd = stack.pop()
                continue
            cwd, is_cd = _apply_cd(tokens, cwd)
            if is_cd:
                continue
            cmd = _python_argv(tokens)
            if cmd is None:
                continue
            item = ReadmeCommand(argv=cmd, workdir=cwd.as_posix() if cwd else None)
            if item not in found:
                found.append(item)
        # подоболочка не закрыта в этой строке — восстанавливаем cwd до неё
        if stack:
            cwd = stack[0]
    return found


_FD_REDIRECT_RE = re.compile(r"(?<=\s)\d+(?=>)")
_SEPARATOR_RE = re.compile(r"\(|\)|[;&|]+")


def _strip_prompt(line: str) -> str:
    text = line.strip()
    for prompt in ("$ ", "> ", "!"):
        if text.startswith(prompt):
            text = text[len(prompt) :].strip()
    return text


def _shell_segments(line: str) -> list[tuple[str, list[str]]] | None:
    """Split a shell line into simple commands; `(` / `)` come back as separate markers.

    Quoted separators (`--msg "x;y"`) stay inside their argument; redirections are dropped.
    Returns None if the line cannot be tokenized (e.g. an unclosed quote).
    """
    # `2>&1`, `2> err.log`: номер дескриптора приклеен к оператору — убираем его до токенизации
    line = _FD_REDIRECT_RE.sub("", line)
    lexer = shlex.shlex(line, posix=True, punctuation_chars=True)
    lexer.whitespace_split = True
    try:
        tokens = list(lexer)
    except ValueError:
        return None
    segments: list[tuple[str, list[str]]] = []
    current: list[str] = []
    skip_next = False
    for tok in tokens:
        if skip_next:
            skip_next = False
            continue
        if not (tok and all(ch in "();<>|&" for ch in tok)):
            current.append(tok)
            continue
        if "<" in tok or ">" in tok:
            skip_next = True  # `> out.log`: оператор и цель перенаправления
            continue
        # `&&`, `||`, `;`, `|`, `&` и скобки подоболочки завершают текущую команду
        if current:
            segments.append(("cmd", current))
            current = []
        for group in _SEPARATOR_RE.findall(tok):
            if group in ("(", ")"):
                segments.append((group, []))
    if current:
        segments.append(("cmd", current))
    return segments


def _apply_cd(tokens: list[str], cwd: PurePosixPath | None) -> tuple[PurePosixPath | None, bool]:
    if not tokens or tokens[0] != "cd":
        return cwd, False
    if len(tokens) != 2 or tokens[1] in ("-", "~"):
        # `cd`, `cd -`, `cd ~` — выход за пределы репо не отслеживаем
        return None, True
    target = PurePosixPath(tokens[1].replace("\\", "/"))
    if target.is_absolute():
        return None, True
    parts = list(cwd.parts) if cwd else []
    for part in target.parts:
        if part == "..":
            if not parts:
                return None, True  # вышли выше корня репо
            parts.pop()
        elif part != ".":
            parts.append(part)
    return (PurePosixPath(*parts) if parts else None), True


def _is_packaging_script(rel: str) -> bool:
    return PurePosixPath(rel).name == "setup.py"


def parse_python_command(line: str) -> list[str] | None:
    try:
        tokens = shlex.split(_strip_prompt(line), comments=True)
    except ValueError:
        return None
    return _python_argv(tokens)


def _python_argv(tokens: list[str]) -> list[str] | None:
    tokens = list(tokens)
    # переменные окружения вида CUDA_VISIBLE_DEVICES=0 в argv не переносим
    while tokens and ENV_ASSIGN_RE.match(tokens[0]):
        tokens.pop(0)
    if not tokens or tokens[0] not in ("python", "python3"):
        return None
    tokens[0] = "python"
    script = script_of(tokens)
    # `python setup.py install` — установка пакета, а не эксперимент
    if script is None or _is_packaging_script(script):
        return None
    return tokens


def script_of(command: list[str]) -> str | None:
    """First positional arg after `python` if it is a .py file (normalized POSIX path)."""
    for tok in command[1:]:
        if tok.startswith("-"):
            if tok in ("-m", "-c"):
                return None
            continue
        if not tok.endswith(".py"):
            return None
        return PurePosixPath(tok.replace("\\", "/").removeprefix("./")).as_posix()
    return None


def _is_repo_file(repo_dir: Path, rel: str) -> bool:
    if PurePosixPath(rel).is_absolute() or ".." in PurePosixPath(rel).parts:
        return False
    path = repo_dir / rel
    return path.is_file() and not path.is_symlink()


def detect_python_version(repo_dir: Path) -> str | None:
    """Raw version hint in order: pyproject, setup.py, setup.cfg, .python-version, environment."""
    for detector in (
        _from_pyproject,
        _from_setup_py,
        _from_setup_cfg,
        _from_python_version_file,
        _from_environment_yml,
    ):
        value = detector(repo_dir)
        if value:
            return value
    return None


def _read(path: Path) -> str | None:
    if not path.is_file() or path.is_symlink():
        return None
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None


def _from_pyproject(repo_dir: Path) -> str | None:
    text = _read(repo_dir / "pyproject.toml")
    if text is None:
        return None
    try:
        data = tomllib.loads(text)
    except tomllib.TOMLDecodeError:
        return None
    project = data.get("project")
    if isinstance(project, dict):
        value = project.get("requires-python")
        if isinstance(value, str):
            return value.strip()
    tool = data.get("tool")
    if isinstance(tool, dict):
        poetry = tool.get("poetry")
        if isinstance(poetry, dict):
            deps = poetry.get("dependencies")
            if isinstance(deps, dict) and isinstance(deps.get("python"), str):
                return str(deps["python"]).strip()
    return None


def _from_setup_py(repo_dir: Path) -> str | None:
    text = _read(repo_dir / "setup.py")
    if text is None:
        return None
    m = re.search(r"python_requires\s*=\s*[\"']([^\"']+)[\"']", text)
    return m.group(1).strip() if m else None


def _from_setup_cfg(repo_dir: Path) -> str | None:
    text = _read(repo_dir / "setup.cfg")
    if text is None:
        return None
    m = re.search(r"^\s*python_requires\s*=\s*(.+?)\s*$", text, re.MULTILINE)
    return m.group(1) if m else None


def _from_python_version_file(repo_dir: Path) -> str | None:
    text = _read(repo_dir / ".python-version")
    if text is None:
        return None
    for line in text.splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            return line
    return None


def _from_environment_yml(repo_dir: Path) -> str | None:
    for name in ("environment.yml", "environment.yaml"):
        text = _read(repo_dir / name)
        if text is None:
            continue
        m = re.search(r"^\s*-\s*python\s*(=?=?[<>!~]?=?\s*[\d.*]+)", text, re.MULTILINE)
        if m:
            # conda-стиль `python=3.8` -> "3.8"; операторы сравнения оставляем как есть
            spec = m.group(1).replace(" ", "")
            if spec.startswith("=") and not spec.startswith("=="):
                spec = spec[1:]
            return spec
    return None


def read_head_sha(repo_dir: Path) -> str | None:
    """Resolve HEAD by reading `.git` files directly (no git process inside foreign repos)."""
    git_dir = repo_dir / ".git"
    head = _read(git_dir / "HEAD")
    if head is None:
        return None
    head = head.strip()
    if SHA_RE.match(head):
        return head
    if not head.startswith("ref:"):
        return None
    ref = head[4:].strip()
    posix_ref = PurePosixPath(ref)
    # абсолютный путь (`/etc/...`, `C:/...`) вывел бы чтение за пределы .git
    if ".." in posix_ref.parts or posix_ref.is_absolute() or PureWindowsPath(ref).anchor:
        return None
    loose = _read(git_dir / ref)
    if loose is not None and SHA_RE.match(loose.strip()):
        return loose.strip()
    packed = _read(git_dir / "packed-refs")
    if packed is not None:
        for line in packed.splitlines():
            parts = line.split()
            if len(parts) == 2 and parts[1] == ref and SHA_RE.match(parts[0]):
                return parts[0]
    return None


def validate_remote_url(url: str) -> None:
    if url.startswith("-"):
        raise ValueError("Repository URL must not start with '-'")
    if SCP_LIKE_URL.match(url):
        return
    scheme = urlsplit(url).scheme.lower()
    if scheme not in ALLOWED_URL_SCHEMES:
        raise ValueError(
            f"Unsupported repository URL {redact_url(url)}: expected an existing local "
            "directory, an https:// URL (recommended) or ssh (ssh://, git@host:path); "
            "unencrypted http:// and git:// are not allowed, use https"
        )
