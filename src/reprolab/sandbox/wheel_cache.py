"""Trusted wheel cache shared by all runs (security finding M2 follow-up).

Prefetch resolves the requirement set with `pip install --dry-run --report` inside a hardened
throwaway `python:X.Y-slim` container (environment markers such as the nvidia-* deps of CUDA
torch resolve as in the build; pip never runs on the host). Resolution uses `--prefer-binary`,
not `--only-binary`: a dependency published only as an sdist (antlr4 for hydra-core 1.x) must
not make pip silently backtrack to an old release, so its metadata is built in that container
(no secrets, nothing from the host but the requirement file). Only wheels reach the cache; the
resolved `name==version` set constrains the offline install. The host reads that report as
untrusted data, downloads only https wheels from allowlisted hosts and checks each file —
regular file (lstat), wheel filename, size cap, sha256 from the report and from its index
(PyPI simple JSON API or the PyTorch index) — before moving it into the cache. If resolution
fails, `pip download` runs in the same hardened container as a fallback. The cache is attached
to builds as a read-only named BuildKit context.

Writers take an exclusive lock file, the manifest is replaced atomically, and `prune()` keeps
the cache under a size limit by deleting the least recently used wheels.
"""

import contextlib
import hashlib
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from reprolab.sandbox.base import tail
from reprolab.sandbox.wheel_download import (
    _NOFOLLOW,
    MAX_WHEEL_BYTES,
    Opener,
    default_opener,
    download,
    parse_report,
    pin_line,
    report_pins,
)

TORCH_FAMILY = frozenset({"torch", "torchvision", "torchaudio"})
TORCH_CPU_INDEX = "https://download.pytorch.org/whl/cpu"
PYPI_SIMPLE = "https://pypi.org/simple"
MANIFEST = "manifest.json"
LOCK = ".lock"
LOCK_WAIT_S = 600.0
MIN_FREE_BYTES = 5 * 1024**3  # перед каждым колесом: не забивать диск хоста
_INDEX_TIMEOUT_S = 30.0
_NAME_RE = re.compile(r"^([A-Za-z0-9][A-Za-z0-9._]*?)-([0-9][^-]*)-")

# (args, timeout, log path, heartbeat) -> (returncode or None on timeout)
Runner = Callable[[list[str], float, Path, Callable[[], None]], int | None]
# url -> body (bytes) or None
Fetch = Callable[[str, dict[str, str]], bytes | None]


def canonical(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


# Строгая грамматика PEP 508 без URL: `name[extras] specifiers [; marker]`. `--only-binary`
# не действует на прямые ссылки (`x @ git+…`, `https://…/x.tar.gz`), по ним pip собрал бы sdist
# на хосте — такие строки (и любые опции/пути/`${VAR}`) в prefetch не попадают, только в сборку.
_PEP508_NAME = r"[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?"
_VERSION_CLAUSE = r"(?:===|==|!=|~=|<=|>=|<|>)\s*[A-Za-z0-9._*+!-]+"
_SPECIFIERS = rf"{_VERSION_CLAUSE}(?:\s*,\s*{_VERSION_CLAUSE})*"
_PLAIN_REQUIREMENT_RE = re.compile(
    rf"^{_PEP508_NAME}"
    rf"(?:\s*\[\s*{_PEP508_NAME}(?:\s*,\s*{_PEP508_NAME})*\s*\])?"
    rf"(?:\s*(?:{_SPECIFIERS}|\(\s*{_SPECIFIERS}\s*\)))?"
    r"(?:\s*;\s*[A-Za-z0-9_. '\"<>=!~(),*+-]+)?"
)


def is_plain_requirement(line: str) -> bool:
    """True for an index-only PEP 508 requirement that is safe to resolve on the host."""
    text = line.strip()
    if not text or text.startswith("-") or not text.isprintable():
        return False  # isprintable: без переводов строк — нельзя дописать строку в файл
    if any(bad in text for bad in ("@", "://", "git+", "/", "\\", "$")):
        return False
    if re.search(r"\s-", text):  # встроенные опции: `x==1 --hash=…`, `--global-option`
        return False
    return _PLAIN_REQUIREMENT_RE.fullmatch(text) is not None


def requirement_name(line: str) -> str | None:
    m = re.match(r"^\s*([A-Za-z0-9][A-Za-z0-9._-]*)", line)
    return canonical(m.group(1)) if m and not line.lstrip().startswith("-") else None


def split_torch(requirements: Sequence[str]) -> tuple[list[str], list[str]]:
    """(torch-family lines, everything else)."""
    torch: list[str] = []
    other: list[str] = []
    for line in requirements:
        (torch if requirement_name(line) in TORCH_FAMILY else other).append(line)
    return torch, other


PREFETCH_IMAGE = "python:{python}-slim"
PREFETCH_MEMORY = "4g"
PREFETCH_PIDS = 256
PIP_SOCKET_TIMEOUT_S = 120
PIP_RETRIES = 20
# pip 24.0 в python:3.11-slim не умеет `--resume-retries`; недокачанный файл теряется, но
# готовые остаются в staging, и повторный запуск их не качает ("already downloaded")
STEP_ATTEMPTS = 3
# ошибки pip, которые повтор не исправит
_PERMANENT_PIP_RE = re.compile(
    r"No matching distribution found|ResolutionImpossible|requires a different Python|"
    r"Could not find a version that satisfies"
)
RESOLVE_TIMEOUT_S = 900.0
MAX_REPORT_BYTES = 50_000_000
_PYTHON_RE = re.compile(r"^\d+\.\d+$")
_WHEEL_FILE_RE = re.compile(
    r"^[A-Za-z0-9_.]+-[A-Za-z0-9_.+!]+(?:-[0-9][A-Za-z0-9_.]*)?"
    r"-[A-Za-z0-9_.]+-[A-Za-z0-9_.]+-[A-Za-z0-9_.]+\.whl$"
)
_SAFE_INDEX_RE = re.compile(r"^https://[A-Za-z0-9./_-]+$")


def container_download_args(
    docker: str,
    name: str,
    python_version: str,
    *,
    staging: Path,
    inputs: Path,
    cache: Path,
    requirements_file: str,
    index_url: str | None = None,
    no_deps: bool = False,
    memory: str = PREFETCH_MEMORY,
    scratch: Path | None = None,
) -> list[str]:
    """`docker run` of pip in the target Python's official image (network on, nothing else).

    Mounts: staging (rw, /out), requirement files (ro, /in), verified cache (ro, /cache) and,
    when given, a disk-backed scratch dir (rw, /scratch) used as TMPDIR: pip downloads into a
    temp dir first, and a large wheel (torch ~0.8 GB) does not fit the 512 MB tmpfs.
    No host environment is forwarded; only constant HOME/PIP settings for a read-only rootfs.
    """
    if not _PYTHON_RE.fullmatch(python_version):
        raise ValueError(f"Invalid python version: {python_version!r}")
    if not re.fullmatch(r"prefetch-[a-z]+\.txt", requirements_file):
        raise ValueError(f"Invalid requirements file name: {requirements_file!r}")
    if index_url is not None and not _SAFE_INDEX_RE.fullmatch(index_url):
        raise ValueError(f"Invalid index url: {index_url!r}")
    for path in (staging, inputs, cache, *([scratch] if scratch else [])):
        if "," in str(path) or '"' in str(path):
            raise ValueError(f"Unsupported characters in path: {path}")
    args = [
        docker,
        "run",
        "--rm",
        "--pull=missing",  # как и `docker build` с `FROM python:X.Y-slim`
        "--name",
        name,
        "--cap-drop",
        "ALL",
        "--security-opt",
        "no-new-privileges",
        "--read-only",
        "--tmpfs",
        "/tmp:rw,nosuid,nodev,size=512m",
        "--user",
        "65534:65534",
        "--memory",
        memory,
        "--memory-swap",
        memory,
        "--pids-limit",
        str(PREFETCH_PIDS),
        "--env",
        "HOME=/tmp",
        "--env",
        "PIP_NO_CACHE_DIR=1",
        "--env",
        "PYTHONDONTWRITEBYTECODE=1",
        "--mount",
        f"type=bind,source={staging.resolve()},target=/out",
        "--mount",
        f"type=bind,source={inputs.resolve()},target=/in,readonly",
        "--mount",
        f"type=bind,source={cache.resolve()},target=/cache,readonly",
        *(
            ["--mount", f"type=bind,source={scratch.resolve()},target=/scratch"]
            + ["--env", "TMPDIR=/scratch"]
            if scratch is not None
            else []
        ),
        "--workdir",
        "/tmp",
        PREFETCH_IMAGE.format(python=python_version),
        "python",
        "-m",
        "pip",
        "download",
        "--disable-pip-version-check",
        "--no-input",
        # не --only-binary: иначе pip молча откатывает пакет, чья зависимость есть только
        # в sdist (hydra-core 1.x -> antlr4 4.9 => 0.11.3). sdist в кэш не попадают (ingest)
        "--prefer-binary",
        # медленный канал с остановками на минуты: длинный таймаут сокета и много повторов
        "--timeout",
        str(PIP_SOCKET_TIMEOUT_S),
        "--retries",
        str(PIP_RETRIES),
        "--progress-bar",
        "off",
        "--dest",
        "/out",
        "--find-links",
        "/out",
        "--find-links",
        "/cache",
    ]
    if index_url is not None:
        args += ["--index-url", index_url]
    if no_deps:
        args.append("--no-deps")
    args += ["-r", f"/in/{requirements_file}"]
    return args


# sha256 колёс pip с PyPI (pip-<v>-py3-none-any.whl), проверено 2026-12-02: resolver-pip
# ставится в контейнер только с --require-hashes
RESOLVER_PIP_SHA256 = {
    "26.3": "f3b60b20ffaadd4415ed7957212a38ac63fa4c5fa375bd0f4a797777940fad13",
    "26.0": "98436feffb9e31bc9339cf369fd55d3331b1580b6a6f1173bacacddcf9c34754",
    "25.0.1": "c46efd13b6aa8279f33f2864459c8ce587ea6a1a59ee20de055868d8f7688f7f",
    "24.0": "ba0d021a166865d2265246961bec0152ff124de910c5cc39f1156ce3fa7c69dc",
}
RESOLVER_PIP_FILE = "resolver-pip.txt"


def resolver_pip_requirement(python_version: str) -> str:
    """Hash-pinned requirement line for the resolver pip (written into the ro /in mount)."""
    version = resolver_pip(python_version)
    return f"pip=={version} --hash=sha256:{RESOLVER_PIP_SHA256[version]}\n"


def resolver_pip(python_version: str) -> str:
    """pip used to resolve: new enough to skip downloads in `--dry-run` (PEP 658 metadata),
    pinned per target Python by its `requires_python` (PyPI): 26.3 >=3.10, 26.0 >=3.9,
    25.0.1 >=3.8, 24.0 >=3.7. With 24.0 pip may still download; the tmpfs cap then makes the
    resolve fail and prefetch falls back to downloading in the container."""
    minor = int(python_version.split(".")[1])
    return "26.3" if minor >= 10 else "26.0" if minor == 9 else "25.0.1" if minor == 8 else "24.0"


def container_resolve_args(
    docker: str,
    name: str,
    python_version: str,
    *,
    staging: Path,
    inputs: Path,
    requirements_file: str,
    extra_index_url: str | None = None,
    memory: str = PREFETCH_MEMORY,
    scratch: Path | None = None,
) -> list[str]:
    """Resolve-only run: `pip install --dry-run --report /out/report.json` (only sdist metadata
    is built, in the container).

    Same hardening as the download run; two mounts only: staging (rw, /out) for the report and
    the requirement files (ro, /in). A pinned newer pip is put into the tmpfs first.
    """
    base = container_download_args(
        docker,
        name,
        python_version,
        staging=staging,
        inputs=inputs,
        cache=staging,
        requirements_file=requirements_file,
        index_url=extra_index_url,
        memory=memory,
        scratch=scratch,
    )
    image = base.index(PREFETCH_IMAGE.format(python=python_version))
    prefix = [a for a in base[:image]]
    cache_mount = prefix.index(f"type=bind,source={staging.resolve()},target=/cache,readonly")
    del prefix[cache_mount - 1 : cache_mount + 1]
    net = f"--timeout {PIP_SOCKET_TIMEOUT_S} --retries {PIP_RETRIES} --disable-pip-version-check"
    extra = f" --extra-index-url {extra_index_url}" if extra_index_url else ""
    # аргументы проверены выше (версия, имя файла, URL индекса) — в shell не попадает ничего
    # недоверенного; строки требований читает pip из файла
    script = (
        f"python -m pip install --quiet {net} --only-binary=:all: --target /tmp/resolver-pip "
        f"--require-hashes -r /in/{RESOLVER_PIP_FILE} && PYTHONPATH=/tmp/resolver-pip "
        f"python -m pip install --quiet {net} --dry-run --ignore-installed "
        f"--prefer-binary --report /out/report.json{extra} -r /in/{requirements_file}"
    )
    return [*prefix, PREFETCH_IMAGE.format(python=python_version), "sh", "-c", script]


@dataclass
class PrefetchResult:
    ok: bool
    files: list[str] = field(default_factory=list)
    rejected: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    duration_s: float = 0.0
    # байты новых колёс, попавших в кэш (скачано по сети за этот prefetch)
    downloaded_bytes: int = 0
    # версии, выбранные резолвером (колёса и sdist): офлайн-установка из кэша идёт строго по
    # ним, иначе при --no-index uv откатится на старые колёса, лежащие в кэше
    pins: list[str] = field(default_factory=list)
    # из pins — те, чьё колесо этого prefetch лежит в кэше (ставятся до сетевой установки)
    cached_pins: list[str] = field(default_factory=list)
    chosen_files: list[str] = field(default_factory=list)


_SDIST_RE = re.compile(r"^(.+?)-([0-9][^-]*?)\.(?:tar\.gz|tar\.bz2|zip)$")


def pin_from_filename(filename: str) -> str | None:
    """`name==version` from a wheel or sdist filename, or None."""
    m = _NAME_RE.match(filename) if filename.endswith(".whl") else _SDIST_RE.match(filename)
    return pin_line(m.group(1), m.group(2)) if m else None


def _pin_key(pin: str) -> tuple[str, str]:
    name, _, version = pin.partition("==")
    return canonical(name), version


def unique_pins(pins: Iterable[str]) -> tuple[list[str], list[str]]:
    """(pins of packages with exactly one version, names seen with several versions)."""
    versions: dict[str, set[str]] = {}
    lines: dict[str, set[str]] = {}
    for pin in pins:
        name, _, version = pin.partition("==")
        versions.setdefault(canonical(name), set()).add(version)
        lines.setdefault(canonical(name), set()).add(pin)
    ambiguous = sorted(n for n, v in versions.items() if len(v) > 1)
    single = sorted(p for n, ps in lines.items() if n not in ambiguous for p in ps)
    return single, ambiguous


def _default_fetch(url: str, headers: dict[str, str]) -> bytes | None:
    request = urllib.request.Request(url, headers={"User-Agent": "reprolab", **headers})
    try:
        with urllib.request.urlopen(request, timeout=_INDEX_TIMEOUT_S) as response:
            body: bytes = response.read(50_000_000)
            return body
    except (urllib.error.URLError, TimeoutError, OSError, ValueError):
        return None


def _default_runner(
    args: list[str], timeout: float, log_path: Path, heartbeat: Callable[[], None]
) -> int | None:
    with log_path.open("wb") as log:
        proc = subprocess.Popen(
            args, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT
        )
        deadline = time.monotonic() + timeout
        while True:
            try:
                return proc.wait(timeout=min(30.0, max(0.1, deadline - time.monotonic())))
            except subprocess.TimeoutExpired:
                if time.monotonic() >= deadline:
                    proc.kill()
                    with contextlib.suppress(subprocess.TimeoutExpired):
                        proc.wait(timeout=30)
                    return None
                heartbeat()


def _try_lock(fd: int) -> bool:
    try:
        if sys.platform == "win32":
            import msvcrt

            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        return False
    return True


def _unlock(fd: int) -> None:
    with contextlib.suppress(OSError):
        if sys.platform == "win32":
            import msvcrt

            os.lseek(fd, 0, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(fd, fcntl.LOCK_UN)


@contextlib.contextmanager
def cache_lock(root: Path, wait_s: float = LOCK_WAIT_S) -> Iterator[None]:
    """Exclusive cross-process lock for manifest/file changes.

    An OS lock (msvcrt / flock) on a persistent lock file: the kernel releases it when the
    holder dies, so there is no stale-lock takeover (and no race between two takers).
    """
    _private_dir(root)
    lock_path = root / LOCK
    # на Windows нет O_NOFOLLOW: подменённый ссылкой lock-файл отклоняем явной проверкой
    if lock_path.is_symlink():
        raise OSError(f"wheel cache lock file is a link: {lock_path}")
    fd = os.open(lock_path, os.O_RDWR | os.O_CREAT | _NOFOLLOW, 0o600)
    try:
        deadline = time.monotonic() + wait_s
        while not _try_lock(fd):
            if time.monotonic() >= deadline:
                raise TimeoutError(f"wheel cache is locked by another run: {root / LOCK}")
            time.sleep(0.5)
        try:
            yield
        finally:
            _unlock(fd)
    finally:
        os.close(fd)


def _scratch_dir(path: Path) -> None:
    """Disk-backed TMPDIR for the prefetch container: its user (nobody) must be able to write."""
    _private_dir(path)
    with contextlib.suppress(OSError):
        os.chmod(path, 0o777)  # как staging; иначе tempfile молча уйдёт в tmpfs 512 МБ


def _private_dir(path: Path) -> None:
    """Create `path` for this user only; refuse a directory another user owns (e.g. in /tmp)."""
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    getuid = getattr(os, "getuid", None)
    if getuid is not None and os.lstat(path).st_uid != getuid():
        raise PermissionError(f"wheel cache directory is owned by another user: {path}")


class WheelCache:
    def __init__(
        self,
        root: Path,
        *,
        runner: Runner = _default_runner,
        fetch: Fetch = _default_fetch,
        docker: str = "docker",
        opener: Opener = default_opener,
    ) -> None:
        self.root = root
        self.wheels = root / "wheels"
        self._runner = runner
        self._fetch = fetch
        self.docker = docker
        self._opener = opener
        self._hashes: dict[tuple[str, str], dict[str, str]] = {}

    def variant(self, name: str) -> "WheelCache":
        """Separate cache per torch variant: a `+cpu` torch next to CUDA torchvision in one
        find-links directory gives a broken pair (`operator torchvision::nms does not exist`)."""
        if name not in ("cpu", "default"):
            raise ValueError(f"unknown wheel cache variant: {name}")
        return WheelCache(
            self.root / name,
            runner=self._runner,
            fetch=self._fetch,
            docker=self.docker,
            opener=self._opener,
        )

    def manifest(self) -> dict[str, str]:
        try:
            data = json.loads((self.root / MANIFEST).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return {str(k): str(v) for k, v in data.items()} if isinstance(data, dict) else {}

    def _write_manifest(self, manifest: dict[str, str]) -> None:
        # атомарно: читатель никогда не увидит обрезанный JSON
        tmp = self.root / f"{MANIFEST}.{uuid.uuid4().hex}.tmp"
        tmp.write_text(json.dumps(manifest, indent=1, sort_keys=True), encoding="utf-8")
        os.replace(tmp, self.root / MANIFEST)

    def prune(self, max_bytes: int) -> list[str]:
        """Delete least recently used wheels until the cache is at most `max_bytes`.

        A wheel's mtime is refreshed whenever a prefetch finds it already cached.
        Returns the deleted file names.
        """
        removed: list[str] = []
        if not self.wheels.is_dir():
            return removed
        with cache_lock(self.root):
            files = [p for p in self.wheels.glob("*.whl") if p.is_file() and not p.is_symlink()]
            files.sort(key=lambda p: p.stat().st_mtime)
            total = sum(p.stat().st_size for p in files)
            manifest = self.manifest()
            for path in files:
                if total <= max_bytes:
                    break
                size = path.stat().st_size
                with contextlib.suppress(OSError):
                    path.unlink()
                    total -= size
                    removed.append(path.name)
                    manifest.pop(path.name, None)
            if removed:
                self._write_manifest(manifest)
        return removed

    def size_bytes(self) -> int:
        return sum(p.stat().st_size for p in self.wheels.glob("*.whl") if p.is_file())

    def prefetch(
        self,
        python_version: str,
        requirements: Sequence[str],
        *,
        torch_index_url: str | None,
        work_dir: Path,
        timeout_s: float,
        progress: Callable[[dict[str, Any]], None] | None = None,
    ) -> PrefetchResult:
        """Download wheels for the requirement set into the cache and verify them."""
        started = time.monotonic()
        result = PrefetchResult(ok=True)
        try:
            _private_dir(self.root)
        except PermissionError as exc:
            # чужой каталог кэша (например, в /tmp) — его manifest доверять нельзя
            return PrefetchResult(ok=False, notes=[str(exc)])
        self.wheels.mkdir(parents=True, exist_ok=True)
        work_dir.mkdir(parents=True, exist_ok=True)
        options = [line for line in requirements if line.lstrip().startswith("-")]
        if options:
            # свои индексы автора на хосте не используем: колёса оттуда возьмёт сборка
            result.notes.append(f"index options not used for prefetch: {options}")
        plain = [line.strip() for line in requirements if is_plain_requirement(line)]
        skipped = [
            line
            for line in requirements
            if not line.lstrip().startswith("-") and not is_plain_requirement(line)
        ]
        if skipped:
            # прямые ссылки/пути на хосте не качаем: их установит только сборка в контейнере
            result.notes.append(f"non-index requirements not used for prefetch: {skipped}")
        torch_lines, _ = split_torch(plain)
        staging = work_dir / "prefetch-out"
        inputs = work_dir / "prefetch-in"
        for d in (staging, inputs, _host_dir(staging)):
            _remove(d)
            d.mkdir(parents=True)
        # загрузки хоста — в каталог только для этого пользователя (контейнер туда не пишет)
        with contextlib.suppress(OSError):
            os.chmod(_host_dir(staging), 0o700)
        # пользователь контейнера (nobody) должен писать в staging
        with contextlib.suppress(OSError):
            os.chmod(staging, 0o777)

        def beat() -> None:
            if progress is not None:
                progress(
                    {
                        "phase": "prefetch",
                        "elapsed_s": round(time.monotonic() - started),
                        "cache_bytes": self.size_bytes(),
                        "downloaded_bytes": _tree_bytes(staging),
                    }
                )

        cache_before = self.size_bytes()
        if self._prefetch_via_report(
            python_version,
            plain,
            torch_index_url,
            staging,
            inputs,
            work_dir,
            started,
            timeout_s,
            progress,
            result,
        ):
            return self._finish(staging, torch_index_url, result, started, cache_before)
        result.notes.append("resolve-only prefetch failed, downloading inside the container")
        # torch-семейство первым отдельным шагом: самые большие колёса (CUDA: nvidia-*),
        # прогресс по ним виден; CPU-вариант — без зависимостей из своего индекса
        steps: list[tuple[str, list[str], str | None, bool]] = []
        if torch_lines:
            no_deps = torch_index_url is not None
            steps.append(("torch", torch_lines, torch_index_url, no_deps))
        steps.append(("all", plain, None, False))
        for label, lines, index, no_deps in steps:
            if not lines:
                continue
            req_name = f"prefetch-{label}.txt"
            (inputs / req_name).write_text("".join(f"{line}\n" for line in lines), "utf-8")
            code = self._run_step(
                label,
                python_version,
                staging,
                inputs,
                req_name,
                index,
                no_deps,
                work_dir,
                started,
                timeout_s,
                beat,
                result,
            )
            if code != 0:
                result.ok = False
                if code is None:
                    break  # бюджет времени исчерпан
        return self._finish(staging, torch_index_url, result, started, cache_before, fallback=True)

    def _finish(
        self,
        staging: Path,
        torch_index_url: str | None,
        result: PrefetchResult,
        started: float,
        cache_before: int,
        *,
        fallback: bool = False,
    ) -> PrefetchResult:
        if fallback and staging.is_dir():
            # запасной путь (pip download): выбор резолвера — это скачанные файлы, включая sdist
            staged = sorted(p.name for p in staging.iterdir())
            result.pins, ambiguous = unique_pins(p for p in map(pin_from_filename, staged) if p)
            if ambiguous:
                # шаги torch и all разрешаются раздельно и могут выбрать разные версии пакета:
                # такой пакет не ограничиваем, иначе ограничения противоречат друг другу
                result.notes.append(f"several versions staged, not pinned: {ambiguous}")
            result.chosen_files = [n for n in staged if _WHEEL_FILE_RE.fullmatch(n)]
            sdists = [n for n in staged if _SDIST_RE.match(n) and not n.endswith(".whl")]
            for n in sdists:
                _remove(staging / n)  # кэш хранит только колёса; sdist соберёт сборка
            if sdists:
                result.notes.append(f"sdists not cached (built by the install): {sdists}")
        with cache_lock(self.root):
            staged_rejected = self.ingest(_host_dir(staging), torch_index_url)
            staged_rejected += self.ingest(staging, torch_index_url)
            _remove(staging)
            _remove(_host_dir(staging))
            verified, rejected = self.verify(torch_index_url)
        result.files, result.rejected = verified, staged_rejected + rejected
        in_cache = set(verified)
        # имя в отчёте (`hydra-core`) и в файле (`hydra_core`) сравниваем в канонической форме
        pinned = {_pin_key(p) for p in result.pins}
        result.cached_pins = sorted(
            {
                p
                for p in (pin_from_filename(f) for f in result.chosen_files if f in in_cache)
                if p is not None and _pin_key(p) in pinned
            }
        )
        result.duration_s = time.monotonic() - started
        result.downloaded_bytes = max(0, self.size_bytes() - cache_before)
        return result

    def _force_remove(self, name: str, work_dir: Path, result: PrefetchResult) -> None:
        """`docker rm -f` a timed-out prefetch container; a failure is recorded, not hidden."""
        try:
            code = self._runner(
                [self.docker, "rm", "-f", name], 60, work_dir / "prefetch-rm.log", _noop
            )
        except OSError as exc:
            result.notes.append(f"could not remove container {name}: {exc}")
            return
        if code != 0:
            result.notes.append(f"could not remove container {name} (exit {code})")

    def _prefetch_via_report(
        self,
        python_version: str,
        plain: list[str],
        torch_index_url: str | None,
        staging: Path,
        inputs: Path,
        work_dir: Path,
        started: float,
        timeout_s: float,
        progress: Callable[[dict[str, Any]], None] | None,
        result: PrefetchResult,
    ) -> bool:
        """Resolve in the container, download on the host. False -> caller falls back."""
        if not plain:
            return True
        req_name = "prefetch-all.txt"
        (inputs / req_name).write_text("".join(f"{line}\n" for line in plain), "utf-8")
        (inputs / RESOLVER_PIP_FILE).write_text(resolver_pip_requirement(python_version), "utf-8")
        name = f"reprolab-prefetch-{uuid.uuid4().hex[:12]}"
        # старый pip (Python 3.8: 25.0.1) при --dry-run всё же качает крупные колёса во
        # временную папку: в tmpfs 512 МБ это ENOSPC и долгий запасной путь
        scratch = work_dir / "prefetch-tmp"
        _scratch_dir(scratch)
        args = container_resolve_args(
            self.docker,
            name,
            python_version,
            staging=staging,
            inputs=inputs,
            requirements_file=req_name,
            extra_index_url=torch_index_url,
            scratch=scratch,
        )
        budget = min(RESOLVE_TIMEOUT_S, timeout_s - (time.monotonic() - started))
        log_path = work_dir / "prefetch-resolve.log"
        try:
            code = self._runner(args, max(1.0, budget), log_path, _noop)
        except OSError as exc:
            result.notes.append(f"resolve failed to start: {exc}")
            return False
        finally:
            shutil.rmtree(scratch, ignore_errors=True)
        if code is None:
            self._force_remove(name, work_dir, result)
        report_path = staging / "report.json"
        report = _read_report(report_path) if code == 0 else None
        _remove(report_path)
        if report is None:
            log_tail = ""
            with contextlib.suppress(OSError):
                log_tail = tail(log_path.read_text(encoding="utf-8", errors="replace"), 600)
            reason = "timed out" if code is None else f"exit {code}"
            result.notes.append(f"resolve {reason}: {log_tail.strip()}")
            return False

        planned, refused = parse_report(report)
        result.notes += [f"report entry refused: {r}" for r in refused]
        result.pins = report_pins(report)
        result.chosen_files = [w.filename for w in planned]
        manifest = self.manifest()
        todo = [
            w
            for w in planned
            if not (w.filename in manifest and (self.wheels / w.filename).is_file())
        ]
        result.notes.append(f"resolved {len(planned)} wheels, {len(todo)} to download")
        pending = {w.filename for w in todo}
        for w in planned:
            if w.filename not in pending:
                with contextlib.suppress(OSError):
                    os.utime(self.wheels / w.filename)  # LRU для prune()
        done = 0
        total = [0]
        last = [time.monotonic()]

        def on_bytes(n: int) -> None:
            total[0] += n
            now = time.monotonic()
            if progress is not None and now - last[0] >= 30.0:
                last[0] = now
                progress(
                    {
                        "phase": "prefetch",
                        "mode": "host",
                        "elapsed_s": round(now - started),
                        "files_done": done,
                        "files_total": len(todo),
                        "downloaded_bytes": total[0],
                    }
                )

        host_dir = _host_dir(staging)
        for wheel in todo:
            if time.monotonic() - started >= timeout_s:
                result.ok = False
                result.notes.append("prefetch time budget exhausted")
                break
            if shutil.disk_usage(host_dir).free < MIN_FREE_BYTES:
                result.ok = False
                result.notes.append("prefetch stopped: less than 5 GB free on the host disk")
                break
            try:
                download(wheel, host_dir, opener=self._opener, on_bytes=on_bytes)
            except (RuntimeError, OSError, ValueError) as exc:
                result.ok = False
                result.notes.append(f"download failed: {wheel.filename}: {exc}")
                with contextlib.suppress(OSError):
                    (host_dir / f"{wheel.filename}.part").unlink()
            done += 1
        return True

    def _run_step(
        self,
        label: str,
        python_version: str,
        staging: Path,
        inputs: Path,
        req_name: str,
        index: str | None,
        no_deps: bool,
        work_dir: Path,
        started: float,
        timeout_s: float,
        beat: Callable[[], None],
        result: PrefetchResult,
    ) -> int | None:
        """One prefetch step, re-run up to STEP_ATTEMPTS times; staging keeps finished files."""
        code: int | None = -1
        for attempt in range(1, STEP_ATTEMPTS + 1):
            name = f"reprolab-prefetch-{uuid.uuid4().hex[:12]}"
            scratch = work_dir / "prefetch-tmp"
            _scratch_dir(scratch)
            args = container_download_args(
                self.docker,
                name,
                python_version,
                staging=staging,
                inputs=inputs,
                cache=self.wheels,
                requirements_file=req_name,
                index_url=index,
                no_deps=no_deps,
                scratch=scratch,
            )
            remaining = timeout_s - (time.monotonic() - started)
            if remaining < 1.0:
                result.notes.append(f"prefetch {label}: no time left")
                return None
            log_path = work_dir / f"prefetch-{label}-{attempt}.log"
            try:
                code = self._runner(args, remaining, log_path, beat)
            except OSError as exc:
                result.notes.append(f"prefetch {label} failed to start: {exc}")
                return -1
            finally:
                shutil.rmtree(scratch, ignore_errors=True)
            if code is None:
                # убитый docker CLI не останавливает контейнер
                self._force_remove(name, work_dir, result)
            if code == 0:
                if attempt > 1:
                    result.notes.append(f"prefetch {label} succeeded on attempt {attempt}")
                return 0
            log_tail = ""
            with contextlib.suppress(OSError):
                log_tail = tail(log_path.read_text(encoding="utf-8", errors="replace"), 600)
            reason = "timed out" if code is None else f"exit {code}"
            result.notes.append(
                f"prefetch {label} attempt {attempt}/{STEP_ATTEMPTS} {reason}: {log_tail.strip()}"
            )
            if code is None:
                return None
            if _PERMANENT_PIP_RE.search(log_tail):
                # повтор даст тот же результат (нет колеса для этой версии и т.п.)
                result.notes.append(f"prefetch {label}: permanent error, not retried")
                return code
        return code

    def ingest(self, staging: Path, torch_index_url: str | None = None) -> list[str]:
        """Move verified wheels from a staging dir into the cache.

        Each file is opened once without following links; its type and size come from that
        descriptor, and the bytes that are hashed are the bytes copied into the cache (no
        window to swap the file between the check and the move). Rejected: anything not a
        regular file, names that are not wheel filenames, files over the size cap, sha256
        mismatches with the index or with this cache's manifest. Returns the rejected names.
        """
        self.wheels.mkdir(parents=True, exist_ok=True)
        manifest = self.manifest()
        rejected: list[str] = []
        entries = sorted(os.scandir(staging), key=lambda e: e.name) if staging.is_dir() else []
        for entry in entries:
            path = Path(entry.path)
            name = entry.name
            copied = self._copy_in(path) if _WHEEL_FILE_RE.fullmatch(name) is not None else None
            _remove(path)
            if copied is None:
                rejected.append(name)
                continue
            tmp, digest = copied
            expected = (
                manifest[name] if name in manifest else self._expected_sha256(name, torch_index_url)
            )
            target = self.wheels / name
            if expected is None or expected != digest:
                rejected.append(name)
                _remove(tmp)
            elif target.exists():
                _remove(tmp)  # уже в кэше
                manifest[name] = digest
                with contextlib.suppress(OSError):
                    os.utime(target)  # использовано сейчас: LRU для prune()
            else:
                os.replace(tmp, target)
                manifest[name] = digest
        self._write_manifest(manifest)
        return rejected

    def _copy_in(self, path: Path) -> tuple[Path, str] | None:
        """Copy a staged regular file into a temp file in the cache; (temp, sha256) or None."""
        try:
            fd = os.open(path, os.O_RDONLY | _NOFOLLOW)
        except OSError:
            return None  # симлинк (O_NOFOLLOW), исчез или недоступен
        tmp = self.wheels / f".{uuid.uuid4().hex}.tmp"
        try:
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode) or info.st_size > MAX_WHEEL_BYTES:
                return None
            h = hashlib.sha256()
            size = 0
            with os.fdopen(fd, "rb", closefd=False) as src, tmp.open("xb") as dst:
                for chunk in iter(lambda: src.read(1 << 20), b""):
                    size += len(chunk)
                    if size > MAX_WHEEL_BYTES:
                        raise OSError("staged file grew past the size cap")
                    h.update(chunk)
                    dst.write(chunk)
            return tmp, h.hexdigest()
        except OSError:
            _remove(tmp)
            return None
        finally:
            os.close(fd)

    def verify(self, torch_index_url: str | None = None) -> tuple[list[str], list[str]]:
        """Check new wheels against their index sha256; delete mismatches and unknown files."""
        manifest = self.manifest()
        verified: list[str] = []
        rejected: list[str] = []
        for path in sorted(self.wheels.iterdir()) if self.wheels.is_dir() else []:
            name = path.name
            if not path.is_file() or path.is_symlink():
                continue
            digest = _sha256(path)
            if manifest.get(name) == digest:
                verified.append(name)
                continue
            expected = self._expected_sha256(name, torch_index_url)
            if expected is not None and expected == digest:
                manifest[name] = digest
                verified.append(name)
            else:
                rejected.append(name)
                with contextlib.suppress(OSError):
                    path.unlink()
                manifest.pop(name, None)
        self._write_manifest(manifest)
        return verified, rejected

    def _expected_sha256(self, filename: str, torch_index_url: str | None) -> str | None:
        m = _NAME_RE.match(filename)
        if m is None or not filename.endswith(".whl"):
            return None
        project = canonical(m.group(1))
        indexes = [PYPI_SIMPLE]
        if "+" in m.group(2) or project in TORCH_FAMILY:
            indexes.insert(0, torch_index_url or TORCH_CPU_INDEX)
        for index in indexes:
            hashes = self._index_hashes(index, project)
            if filename in hashes:
                return hashes[filename]
        return None

    def _index_hashes(self, index: str, project: str) -> dict[str, str]:
        key = (index, project)
        if key in self._hashes:
            return self._hashes[key]
        url = f"{index.rstrip('/')}/{urllib.parse.quote(project)}/"
        hashes: dict[str, str] = {}
        if index == PYPI_SIMPLE:
            body = self._fetch(url, {"Accept": "application/vnd.pypi.simple.v1+json"})
            try:
                data = json.loads(body) if body else {}
            except ValueError:
                data = {}
            for item in data.get("files", []) if isinstance(data, dict) else []:
                sha = item.get("hashes", {}).get("sha256") if isinstance(item, dict) else None
                if isinstance(sha, str) and isinstance(item.get("filename"), str):
                    hashes[item["filename"]] = sha
        else:
            body = self._fetch(url, {})
            text = body.decode("utf-8", errors="replace") if body else ""
            for href in re.findall(r'href="([^"]+)"', text):
                path, _, frag = href.partition("#sha256=")
                if frag:
                    hashes[urllib.parse.unquote(path.rsplit("/", 1)[-1])] = frag
        self._hashes[key] = hashes
        return hashes


_TORCH_FILE_RE = re.compile(
    r"^torch-(\d+)\.(\d+)\.(\d+)\+cpu-(cp\d+)-[^-]+-(?:manylinux[^-]*_x86_64|linux_x86_64)\.whl$"
)


def _index_files(fetch: Fetch, index: str, project: str) -> list[str]:
    body = fetch(f"{index.rstrip('/')}/{project}/", {})
    text = body.decode("utf-8", errors="replace") if body else ""
    return [
        urllib.parse.unquote(href.split("#")[0].rsplit("/", 1)[-1])
        for href in re.findall(r'href="([^"]+)"', text)
    ]


def newest_cpu_torch(
    python_version: str, fetch: Fetch | None = None, index: str = TORCH_CPU_INDEX
) -> str | None:
    """Newest stable torch with a CPU Linux wheel for this Python (`2.4.1`), from the index."""
    major, minor = python_version.split(".")[:2]
    tag = f"cp{major}{minor}"
    best: tuple[int, int, int] | None = None
    for name in _index_files(fetch or index_fetch, index, "torch"):
        m = _TORCH_FILE_RE.match(name)
        if m is not None and m.group(4) == tag:
            version = (int(m.group(1)), int(m.group(2)), int(m.group(3)))
            best = version if best is None or version > best else best
    return ".".join(map(str, best)) if best else None


def index_has(
    project: str,
    version_prefix: str,
    python_version: str,
    fetch: Fetch | None = None,
    index: str = TORCH_CPU_INDEX,
) -> bool:
    """Whether the index has a `project-<version_prefix>*` wheel for this Python."""
    major, minor = python_version.split(".")[:2]
    tag = f"-cp{major}{minor}-"
    prefix = f"{project}-{version_prefix}"
    return any(
        n.startswith(prefix) and tag in n
        for n in _index_files(fetch or index_fetch, index, project)
    )


# точка подмены для тестов: юнит-тесты не ходят в сеть
index_fetch: Fetch = _default_fetch


def _read_report(path: Path) -> Any:
    """pip report written by the container: untrusted, regular file, size-capped JSON."""
    try:
        info = os.lstat(path)
        if not stat.S_ISREG(info.st_mode) or info.st_size > MAX_REPORT_BYTES:
            return None
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _noop() -> None:
    return None


def _tree_bytes(path: Path) -> int:
    total = 0
    with contextlib.suppress(OSError):
        for entry in os.scandir(path):
            with contextlib.suppress(OSError):
                total += os.lstat(entry.path).st_size
    return total


def _remove(path: Path) -> None:
    """Delete a file, symlink or directory without following symlinks."""
    with contextlib.suppress(FileNotFoundError):
        info = os.lstat(path)
        if stat.S_ISDIR(info.st_mode):
            shutil.rmtree(path)
        else:
            os.unlink(path)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _host_dir(staging: Path) -> Path:
    """Host-only download dir next to the container's staging dir."""
    return staging.parent / "prefetch-host"
