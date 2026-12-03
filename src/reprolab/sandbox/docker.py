"""Docker implementation of the sandbox (ADR-0002).

Build: a generated Dockerfile in a separate build context (`<workspace>/<run_id>/build/attempt-N/`).
The author's repository is first copied into `<workspace>/<run_id>/build/repo-snapshot/`
without `.git` (it may hold the remote URL and other metadata we do not want in an image),
then attached as a named BuildKit context and copied into the image. The host clone is
never modified. Dependencies are installed with `uv pip install --system` during the build
(the only step with network access).

Exec: `docker run --rm --network none --pull=never` as a non-root user; no host environment
variables are forwarded, so no secrets end up in the container.

All docker CLI calls go through an injectable Popen-like factory. Output is written to files,
not pipes: on Windows a killed `docker` CLI can leave child processes (buildx plugin) holding
the pipes open, and reading them would hang past the timeout.
"""

import contextlib
import os
import re
import shutil
import signal
import subprocess
import tempfile
import time
import uuid
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import IO, Any, NamedTuple, Protocol

from reprolab.sandbox.base import TAIL_CHARS, BuildRequest, BuildResult, ExecResult, tail
from reprolab.sandbox.wheel_cache import WheelCache, split_torch


class Process(Protocol):
    """The part of `subprocess.Popen` the sandbox relies on."""

    @property
    def pid(self) -> int: ...

    def wait(self, timeout: float | None = None) -> int: ...


PopenFactory = Callable[..., Process]

IMAGE_REPO = "reprolab-env"
REPO_DIR = "/workspace/repo"
OUT_DIR = "/workspace/out"
LOCKFILE_IN_IMAGE = "/opt/reprolab/requirements.lock"
REQUIREMENTS_IN_IMAGE = "/opt/reprolab/requirements.txt"
# версия uv закреплена: иначе одна и та же попытка сборки не воспроизводится
UV_VERSION = "0.11.30"
UV_IMAGE = "ghcr.io/astral-sh/uv"
UV_CACHE_ID = "reprolab-uv"
# Docker Desktop на Windows: процессы, запущенные до установки, не видят его в PATH
WINDOWS_DOCKER = Path("C:/Program Files/Docker/Docker/resources/bin/docker.exe")


KILL_WAIT_S = 30.0
PROGRESS_INTERVAL_S = 30.0
PREFETCH_SHARE = 0.75
_DOWNLOADING_RE = re.compile(r"Downloading (\S+) \(([\d.]+)(KiB|MiB|GiB|B)\)")
_DOWNLOADED_RE = re.compile(r"Downloaded (\S+)")
_UNITS = {"B": 1, "KiB": 1024, "MiB": 1024**2, "GiB": 1024**3}


def download_progress(log: str) -> dict[str, Any]:
    """Bytes of large packages uv finished downloading, from `Downloading x (size)` lines."""
    sizes = {
        m.group(1): float(m.group(2)) * _UNITS[m.group(3)] for m in _DOWNLOADING_RE.finditer(log)
    }
    done = {m.group(1) for m in _DOWNLOADED_RE.finditer(log)} & set(sizes)
    return {
        "downloaded_bytes": int(sum(sizes[name] for name in done)),
        "total_bytes": int(sum(sizes.values())),
        "pending": sorted(set(sizes) - done),
    }


_PYTHON_VERSION_RE = re.compile(r"^\d+\.\d+(\.\d+)?$")
_INDEX_URL_RE = re.compile(r"^https://[A-Za-z0-9./_-]+$")
WHEELS_DIR = "/wheels"
PINS_FILE = "prefetch-pins.txt"
CACHED_PINS_FILE = "prefetch-cached.txt"
# установка: сначала только из кэша колёс без сети, затем — с сетью; torch-семейство
# ставится отдельным шагом из своего индекса (CPU-сборки), остальное — с PyPI
INSTALL_SCRIPT = """#!/bin/sh
set -e
R=/opt/reprolab
FL=""
[ -d /wheels ] && FL="--find-links /wheels"
C=""
# версии, выбранные резолвером prefetch: без них --no-index откатился бы на старые колёса кэша
[ -s $R/prefetch-pins.txt ] && C="-c $R/prefetch-pins.txt"
offline() {
  [ -d /wheels ] || return 1
  if [ -s $R/torch.txt ]; then
    uv pip install --system --offline --no-index $FL $C --no-deps -r $R/torch.txt || return 1
  fi
  uv pip install --system --offline --no-index $FL $C -r $R/requirements.txt
}
# вывод неудачной офлайн-попытки не печатаем: фиксеры читают только ошибку сетевой установки
if offline > /tmp/reprolab-offline.log 2>&1; then
  echo "reprolab: installed from the wheel cache"
  exit 0
fi
echo "reprolab: wheel cache incomplete, installing from the network"
if [ -d /wheels ] && [ -s $R/prefetch-cached.txt ]; then
  # что есть в кэше в нужных версиях — ставим без сети, сеть докачает только недостающее
  uv pip install --system --offline --no-index $FL --no-deps -r $R/prefetch-cached.txt \\
    > /tmp/reprolab-prefill.log 2>&1 || echo "reprolab: cache prefill skipped"
fi
if [ -s $R/torch.txt ] && [ -n "$TORCH_INDEX" ]; then
  uv pip install --system $FL --index-url "$TORCH_INDEX" --no-deps -r $R/torch.txt
fi
uv pip install --system $FL -r $R/requirements.txt
"""
_CACHE_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_.-]{0,127}$")


def resolve_docker() -> str:
    """Docker CLI: from PATH, else the default Docker Desktop location on Windows."""
    found = shutil.which("docker")
    if found:
        return found
    if _is_windows() and WINDOWS_DOCKER.is_file():
        return str(WINDOWS_DOCKER)
    return "docker"


def image_tag(run_id: str, attempt: int) -> str:
    # docker допускает в теге только [A-Za-z0-9_.-], до 128 символов
    return f"{IMAGE_REPO}:{_safe_run_id(run_id)}-a{attempt}"


def remove_run_images(
    run_id: str,
    *,
    docker: str | None = None,
    run: Callable[..., "subprocess.CompletedProcess[str]"] = subprocess.run,
) -> list[str]:
    """Delete every `reprolab-env:<run_id>-a<N>` image of a finished run; returns the tags.

    The report and trace do not need the image (it is rebuilt offline from the wheel cache);
    a CUDA env image is ~9 GB, so keeping one per run fills a laptop disk within a benchmark.
    Never raises: cleanup failure must not hide the run's result.
    """
    prefix = f"{_safe_run_id(run_id)}-a"
    exe = docker or resolve_docker()
    try:
        listed = run(
            [exe, "images", IMAGE_REPO, "--format", "{{.Tag}}"],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    tags = [
        f"{IMAGE_REPO}:{t.strip()}"
        for t in listed.stdout.splitlines()
        if t.strip().startswith(prefix) and t.strip()[len(prefix) :].isdigit()
    ]
    removed: list[str] = []
    for tag in tags:
        with contextlib.suppress(OSError, subprocess.SubprocessError):
            done = run([exe, "rmi", tag], capture_output=True, text=True, timeout=120, check=False)
            if done.returncode == 0:
                removed.append(tag)
    return removed


def _safe_run_id(run_id: str) -> str:
    return (re.sub(r"[^a-z0-9_.-]", "-", run_id.lower()).strip(".-") or "run")[:100]


def needs_git(requirements: Sequence[str]) -> bool:
    return any("git+" in line for line in requirements)


def uv_cache_id(run_id: str) -> str:
    """BuildKit cache id per run: shared by the attempts of one run, never across runs.

    A shared cache would let a malicious repository poison wheels for later runs.
    """
    return f"{UV_CACHE_ID}-{_safe_run_id(run_id)}"


def render_dockerfile(
    python_version: str,
    *,
    has_requirements: bool,
    has_repo: bool,
    install_git: bool = False,
    cache_id: str = UV_CACHE_ID,
    use_wheels: bool = False,
    torch_index_url: str | None = None,
) -> str:
    if not _PYTHON_VERSION_RE.match(python_version):
        raise ValueError(f"Invalid python version: {python_version!r}")
    if not _CACHE_ID_RE.match(cache_id):
        raise ValueError(f"Invalid cache id: {cache_id!r}")
    if torch_index_url is not None and not _INDEX_URL_RE.match(torch_index_url):
        raise ValueError(f"Invalid torch index url: {torch_index_url!r}")
    cache_mount = f"--mount=type=cache,id={cache_id},target=/root/.cache/uv"
    if use_wheels:
        # доверенный кэш колёс хоста, только чтение (bind из именованного контекста)
        cache_mount += f" --mount=type=bind,from=wheels,target={WHEELS_DIR}"
    lines = [
        f"FROM python:{python_version}-slim",
        "ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 "
        "PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 UV_LINK_MODE=copy",
    ]
    if install_git:
        # для зависимостей вида `git+https://...`
        lines.append(
            "RUN apt-get update && apt-get install -y --no-install-recommends git "
            "&& rm -rf /var/lib/apt/lists/*"
        )
    lines += [
        # официальный бинарь uv: работает и на python 3.7 (пакет uv с PyPI требует >= 3.8)
        f"COPY --from={UV_IMAGE}:{UV_VERSION} /uv /usr/local/bin/uv",
        f"COPY requirements.txt torch.txt {PINS_FILE} {CACHED_PINS_FILE} install.sh /opt/reprolab/",
    ]
    if has_requirements:
        # кэш uv — BuildKit cache mount вне образа: повторные попытки и другие запуски не качают
        # заново гигабайты колёс torch/CUDA; в слой образа кэш не попадает
        env = f"TORCH_INDEX={torch_index_url} " if torch_index_url else ""
        lines.append(f"RUN {cache_mount} {env}sh /opt/reprolab/install.sh")
    lines += [
        f"RUN uv pip freeze --system > {LOCKFILE_IN_IMAGE}",
        "RUN useradd --create-home --uid 1000 reprolab "
        f"&& mkdir -p {OUT_DIR} && chown reprolab:reprolab {OUT_DIR}",
    ]
    if has_repo:
        # копия принадлежит пользователю контейнера: скрипты авторов пишут чекпоинты рядом
        # с собой. Это только одноразовая копия в контейнере, клон на хосте не меняется.
        lines.append(f"COPY --from=repo --chown=reprolab:reprolab . {REPO_DIR}")
    else:
        lines.append(f"RUN mkdir -p {REPO_DIR} && chown reprolab:reprolab {REPO_DIR}")
    lines += ["USER reprolab", f"WORKDIR {REPO_DIR}", ""]
    return "\n".join(lines)


def build_command(
    tag: str, build_dir: Path, repo_context: Path | None, wheels_context: Path | None = None
) -> list[str]:
    cmd = [
        "docker",
        "build",
        "--progress=plain",
        "--tag",
        tag,
        "--file",
        str(build_dir / "Dockerfile"),
    ]
    if repo_context is not None:
        cmd += ["--build-context", f"repo={repo_context}"]
    if wheels_context is not None:
        cmd += ["--build-context", f"wheels={wheels_context}"]
    cmd.append(str(build_dir))
    return cmd


def run_command(
    image: str,
    cmd: Sequence[str],
    *,
    name: str,
    network: bool = False,
    gpus: bool = False,
    memory: str | None = None,
    cpus: float | None = None,
    pids_limit: int | None = 4096,
    out_dir: Path | None = None,
) -> list[str]:
    """`docker run` arguments. `out_dir` (host) is bind-mounted to `/workspace/out`.

    The repository inside the container is writable by the container user — a deliberate
    deviation from "read-only repo": it is a disposable copy, the host clone stays untouched.
    """
    args = [
        "docker",
        "run",
        "--rm",
        "--pull=never",
        "--name",
        name,
        "--cap-drop",
        "ALL",
        "--security-opt",
        "no-new-privileges",
    ]
    if not network:
        args += ["--network", "none"]
    if gpus:
        args += ["--gpus", "all"]
    if memory is not None:
        # swap = memory: без этого контейнер может уйти в swap сверх лимита
        args += ["--memory", memory, "--memory-swap", memory]
    if cpus is not None:
        args += ["--cpus", str(cpus)]
    if pids_limit is not None:
        args += ["--pids-limit", str(pids_limit)]
    if out_dir is not None:
        source = str(out_dir.resolve())
        if "," in source or '"' in source:
            # `--mount` разбирает значение как CSV
            raise ValueError(f"Unsupported characters in output directory path: {source}")
        args += ["--mount", f"type=bind,source={source},target={OUT_DIR}"]
    args.append(image)
    args += list(cmd)
    return args


def _is_windows() -> bool:
    return os.name == "nt"


class _Outcome(NamedTuple):
    returncode: int | None  # None, если процесс убит по таймауту
    timed_out: bool


class DockerSandbox:
    def __init__(
        self,
        workspace: Path = Path("workspace"),
        *,
        gpus: bool = False,
        memory: str | None = None,
        cpus: float | None = None,
        popen: PopenFactory = subprocess.Popen,
        wheel_cache: WheelCache | None = None,
    ) -> None:
        self.workspace = workspace
        self.gpus = gpus
        self.memory = memory
        self.cpus = cpus
        self._popen = popen
        # с подменённым popen (тесты) путь не разрешаем: команды остаются `docker ...`
        self._docker = resolve_docker() if popen is subprocess.Popen else "docker"
        self._snapshots: dict[str, Path] = {}
        self._ncpu: int | None = None
        self._ncpu_checked = False
        # доверенный кэш колёс, общий для всех запусков: <workspace>/../wheel-cache
        if wheel_cache is None and popen is subprocess.Popen:
            wheel_cache = WheelCache(
                workspace.resolve().parent / "wheel-cache", docker=self._docker
            )
        self.wheel_cache = wheel_cache

    def available(self) -> bool:
        # BuildKit-фича `--build-context` требует buildx
        for args in (["docker", "info"], ["docker", "buildx", "version"]):
            try:
                code, _, _ = self._capture(args, timeout=20)
            except OSError:
                return False
            if code != 0:
                return False
        return True

    def docker_ncpu(self) -> int | None:
        """CPUs of the Docker engine (VM on Docker Desktop); cached, None if unknown."""
        if not self._ncpu_checked:
            self._ncpu_checked = True
            try:
                code, out, _ = self._capture(
                    ["docker", "info", "--format", "{{.NCPU}}"], timeout=20
                )
            except OSError:
                code, out = None, ""
            value = out.strip()
            self._ncpu = int(value) if code == 0 and value.isdigit() and int(value) > 0 else None
        return self._ncpu

    def effective_cpus(self) -> float | None:
        """`cpus` clamped to the engine's CPU count: `--cpus` above it makes `docker run` fail."""
        if self.cpus is None:
            return None
        ncpu = self.docker_ncpu()
        return min(self.cpus, float(ncpu)) if ncpu is not None else self.cpus

    def build_dir(self, spec: BuildRequest) -> Path:
        return self.workspace / spec.run_id / "build" / f"attempt-{spec.attempt}"

    def snapshot_dir(self, run_id: str) -> Path:
        return self.workspace / run_id / "build" / "repo-snapshot"

    def prepare_context(self, spec: BuildRequest) -> Path:
        """Write Dockerfile + requirements.txt into a fresh build context outside the repo."""
        build_dir = self.build_dir(spec)
        build_dir.mkdir(parents=True, exist_ok=True)
        (build_dir / "requirements.txt").write_text(
            "".join(f"{line}\n" for line in spec.requirements), encoding="utf-8"
        )
        torch_lines = split_torch(spec.requirements)[0] if spec.torch_index_url else []
        (build_dir / "torch.txt").write_text(
            "".join(f"{line}\n" for line in torch_lines), encoding="utf-8"
        )
        (build_dir / "install.sh").write_text(INSTALL_SCRIPT, encoding="utf-8", newline="\n")
        for pins in (PINS_FILE, CACHED_PINS_FILE):
            (build_dir / pins).write_text("", encoding="utf-8")  # заполняет prefetch
        (build_dir / "Dockerfile").write_text(
            render_dockerfile(
                spec.python_version,
                has_requirements=bool(spec.requirements),
                has_repo=spec.repo_path is not None,
                install_git=needs_git(spec.requirements),
                cache_id=uv_cache_id(spec.run_id),
                use_wheels=self._use_wheels(spec),
                torch_index_url=spec.torch_index_url,
            ),
            encoding="utf-8",
        )
        return build_dir

    def prepare_repo_snapshot(self, run_id: str, repo_path: Path) -> Path:
        """Copy of the repo without `.git`, created once per run and reused by all attempts."""
        cached = self._snapshots.get(run_id)
        if cached is not None and cached.is_dir():
            return cached
        target = self.snapshot_dir(run_id)
        if target.exists():
            shutil.rmtree(target)  # остаток прошлого запуска с тем же run_id
        target.parent.mkdir(parents=True, exist_ok=True)
        # symlinks=True: ссылки копируются как ссылки, файлы хоста вне репо в образ не попадут
        shutil.copytree(repo_path, target, symlinks=True, ignore=shutil.ignore_patterns(".git"))
        self._snapshots[run_id] = target
        return target

    def build(self, spec: BuildRequest) -> BuildResult:
        build_dir = self.prepare_context(spec)
        repo_context: Path | None = None
        if spec.repo_path is not None:
            try:
                repo_context = self.prepare_repo_snapshot(spec.run_id, spec.repo_path)
            except (OSError, shutil.Error) as exc:
                return BuildResult(
                    succeeded=False, stderr_tail=f"failed to snapshot the repository: {exc}"
                )
        tag = image_tag(spec.run_id, spec.attempt)
        log_path = build_dir / "build.log"
        started = time.monotonic()
        wheels_context: Path | None = None
        if self.wheel_cache is not None and self._use_wheels(spec):
            cache = self.wheel_cache.variant("cpu" if spec.torch_index_url else "default")
            prefetch = cache.prefetch(
                spec.python_version,
                spec.requirements,
                torch_index_url=spec.torch_index_url,
                work_dir=build_dir,
                # prefetch — долгая часть на медленном канале; сборке остаётся четверть
                timeout_s=spec.timeout_s * PREFETCH_SHARE,
                progress=spec.progress,
            )
            if spec.progress is not None:
                spec.progress(
                    {
                        "phase": "prefetch_done",
                        "ok": prefetch.ok,
                        "files": len(prefetch.files),
                        "rejected": prefetch.rejected,
                        "notes": prefetch.notes,
                        "duration_s": round(prefetch.duration_s, 1),
                        "downloaded_bytes": prefetch.downloaded_bytes,
                        "avg_bytes_per_s": round(
                            prefetch.downloaded_bytes / max(prefetch.duration_s, 1e-9)
                        ),
                    }
                )
            wheels_context = cache.wheels
            for file_name, lines in (
                (PINS_FILE, prefetch.pins),
                (CACHED_PINS_FILE, prefetch.cached_pins),
            ):
                (build_dir / file_name).write_text(
                    "".join(f"{line}\n" for line in lines), encoding="utf-8", newline="\n"
                )
        heartbeat: Callable[[], None] | None = None
        if spec.progress is not None:
            report = spec.progress

            def beat() -> None:
                report(
                    {
                        "phase": "build",
                        "elapsed_s": round(time.monotonic() - started),
                        **download_progress(_read_tail(log_path, 200_000)),
                    }
                )

            heartbeat = beat
        try:
            # без буфера: heartbeat читает лог во время сборки
            with log_path.open("wb", buffering=0) as log:
                outcome = self._spawn(
                    build_command(tag, build_dir, repo_context, wheels_context),
                    max(1.0, spec.timeout_s - (time.monotonic() - started)),
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    heartbeat=heartbeat,
                )
        except OSError as exc:
            return BuildResult(succeeded=False, stderr_tail=f"docker build failed to start: {exc}")
        duration = time.monotonic() - started
        if outcome.timed_out:
            return BuildResult(
                succeeded=False,
                stderr_tail=tail(
                    _read_tail(log_path) + f"\ndocker build timed out after {spec.timeout_s:.0f}s"
                ),
                duration_s=duration,
            )
        if outcome.returncode != 0:
            return BuildResult(
                succeeded=False, stderr_tail=_read_tail(log_path), duration_s=duration
            )
        return BuildResult(
            succeeded=True,
            env_id=tag,
            lockfile=self._export_lockfile(tag, build_dir),
            duration_s=duration,
        )

    def exec(
        self,
        env_id: str,
        cmd: list[str],
        timeout: float,
        network: bool = False,
        out_dir: Path | None = None,
    ) -> ExecResult:
        name = f"reprolab-{uuid.uuid4().hex[:12]}"
        args = run_command(
            env_id,
            cmd,
            name=name,
            network=network,
            gpus=self.gpus,
            memory=self.memory,
            cpus=self.effective_cpus(),
            out_dir=out_dir,
        )
        started = time.monotonic()
        try:
            with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
                try:
                    outcome = self._spawn(args, timeout, stdout=out, stderr=err)
                except OSError:
                    raise
                except BaseException:
                    # Ctrl+C и т.п.: контейнер не должен пережить нас
                    self._remove_container(name)
                    raise
                stdout, stderr = _read_file_tail(out), _read_file_tail(err)
        except OSError as exc:
            return ExecResult(
                exit_code=-1,
                stderr_tail=f"docker run failed to start: {exc}",
                duration_s=time.monotonic() - started,
            )
        if outcome.timed_out:
            # убитый docker CLI не останавливает контейнер — удаляем его явно
            self._remove_container(name)
            return ExecResult(
                exit_code=-1,
                stdout_tail=stdout,
                stderr_tail=tail(stderr + f"\ntimed out after {timeout:.0f}s"),
                duration_s=time.monotonic() - started,
                timed_out=True,
            )
        return ExecResult(
            exit_code=outcome.returncode if outcome.returncode is not None else -1,
            stdout_tail=stdout,
            stderr_tail=stderr,
            duration_s=time.monotonic() - started,
        )

    def _export_lockfile(self, tag: str, build_dir: Path) -> str | None:
        args = run_command(
            tag, ["cat", LOCKFILE_IN_IMAGE], name=f"reprolab-{uuid.uuid4().hex[:12]}"
        )
        try:
            code, stdout, _ = self._capture(args, timeout=60, limit=None)
        except OSError:
            return None
        if code != 0:
            return None
        path = build_dir / "requirements.lock"
        path.write_text(stdout, encoding="utf-8")
        return str(path)

    def _remove_container(self, name: str) -> None:
        with contextlib.suppress(OSError):
            self._capture(["docker", "rm", "-f", name], timeout=KILL_WAIT_S)

    def _capture(
        self, args: list[str], timeout: float, limit: int | None = TAIL_CHARS
    ) -> tuple[int | None, str, str]:
        """Run a short command; (returncode or None on timeout, stdout, stderr)."""
        with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
            outcome = self._spawn(args, timeout, stdout=out, stderr=err)
            return outcome.returncode, _read_file_tail(out, limit), _read_file_tail(err, limit)

    def _use_wheels(self, spec: BuildRequest) -> bool:
        return self.wheel_cache is not None and bool(spec.requirements)

    def _spawn(
        self,
        args: list[str],
        timeout: float,
        *,
        stdout: IO[bytes],
        stderr: IO[bytes] | int,
        heartbeat: Callable[[], None] | None = None,
    ) -> _Outcome:
        kwargs: dict[str, Any] = {} if _is_windows() else {"start_new_session": True}
        if args and args[0] == "docker":
            args = [self._docker, *args[1:]]
        proc = self._popen(args, stdin=subprocess.DEVNULL, stdout=stdout, stderr=stderr, **kwargs)
        try:
            if heartbeat is None:
                return _Outcome(proc.wait(timeout=timeout), False)
            deadline = time.monotonic() + timeout
            while True:
                try:
                    wait = min(PROGRESS_INTERVAL_S, max(0.1, deadline - time.monotonic()))
                    return _Outcome(proc.wait(timeout=wait), False)
                except subprocess.TimeoutExpired:
                    if time.monotonic() >= deadline:
                        raise
                    heartbeat()
        except subprocess.TimeoutExpired:
            self._kill_tree(proc)
            return _Outcome(None, True)
        except BaseException:
            self._kill_tree(proc)
            raise

    def _kill_tree(self, proc: Process) -> None:
        """Kill the docker CLI together with its children (e.g. the buildx plugin)."""
        with contextlib.suppress(OSError, subprocess.TimeoutExpired):
            if _is_windows():
                killer = self._popen(
                    ["taskkill", "/T", "/F", "/PID", str(proc.pid)],
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                killer.wait(timeout=KILL_WAIT_S)
            else:
                killpg = getattr(os, "killpg", None)
                if killpg is not None:
                    killpg(proc.pid, getattr(signal, "SIGKILL", signal.SIGTERM))
            proc.wait(timeout=KILL_WAIT_S)


def _read_tail(path: Path, limit: int = TAIL_CHARS) -> str:
    try:
        with path.open("rb") as f:
            return _read_file_tail(f, limit)
    except OSError:
        return ""


def _read_file_tail(f: IO[bytes], limit: int | None = TAIL_CHARS) -> str:
    """Last `limit` characters of a binary file (whole file if `limit` is None)."""
    f.seek(0, os.SEEK_END)
    size = f.tell()
    # UTF-8 — до 4 байт на символ; лишнее обрежет tail()
    start = 0 if limit is None else max(0, size - limit * 4)
    f.seek(start)
    text = f.read().decode("utf-8", errors="replace")
    return text if limit is None else tail(text, limit)
