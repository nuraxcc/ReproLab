"""Sandbox hardening: repo snapshot without secrets, lockfile export, output-dir limit."""

import contextlib
import shutil
import subprocess
from pathlib import Path
from typing import IO, Any

import pytest

from reprolab.sandbox import BuildRequest, DockerSandbox
from reprolab.sandbox.docker import copy_repo_snapshot, dir_size, is_secret_path
from reprolab.sandbox.wheel_download import lock_pins

HAS_GIT = shutil.which("git") is not None


def write(root: Path, rel: str, text: str = "x") -> None:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def git(repo: Path, *args: str) -> None:
    subprocess.run(
        ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.com", *args],
        check=True,
        capture_output=True,
    )


def listing(root: Path) -> set[str]:
    return {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}


@pytest.mark.parametrize(
    "rel",
    [
        ".env",
        ".env.local",
        "sub/.netrc",
        "certs/server.pem",
        "deploy.key",
        "keys/id_rsa.pub",
        "id_ed25519",
        "gha-creds-abc123.json",
        ".aws/credentials",
        ".ssh/config",
        ".docker/config.json",
        ".git-credentials",
        ".pypirc",
        ".git/config",
        "ID_RSA",
    ],
)
def test_secret_paths(rel: str) -> None:
    assert is_secret_path(rel)


@pytest.mark.parametrize(
    "rel", ["train.py", "config.json", "env.py", ".github/workflows/ci.yml", "keys.py"]
)
def test_regular_paths_are_not_secret(rel: str) -> None:
    assert not is_secret_path(rel)


def test_plain_directory_snapshot_skips_secrets(tmp_path: Path) -> None:
    src = tmp_path / "src"
    for rel in ("train.py", "data/a.csv", ".env", ".ssh/id_rsa", "gha-creds-1.json", ".git/HEAD"):
        write(src, rel)
    stats = copy_repo_snapshot(src, tmp_path / "snap")

    assert listing(tmp_path / "snap") == {"train.py", "data/a.csv"}
    assert stats["mode"] == "directory" and stats["skipped_secret"] == 4


@pytest.mark.skipif(not HAS_GIT, reason="git not installed")
def test_git_work_tree_snapshot_copies_only_tracked_files(tmp_path: Path) -> None:
    src = tmp_path / "src"
    src.mkdir()
    git(src, "init", "-q")
    write(src, "train.py")
    write(src, "pkg/model.py")
    write(src, "deploy.key")  # закоммичен по ошибке — всё равно не копируется
    git(src, "add", ".")
    git(src, "commit", "-q", "-m", "init")
    write(src, ".env", "TOKEN=secret")  # не отслеживается
    write(src, "outputs/ckpt.bin")
    stats = copy_repo_snapshot(src, tmp_path / "snap")

    assert listing(tmp_path / "snap") == {"train.py", "pkg/model.py"}
    assert stats == {"mode": "git_tracked", "files": 2, "skipped_secret": 1}


@pytest.mark.skipif(not HAS_GIT, reason="git not installed")
def test_subdirectory_of_a_git_repo_is_not_read_through_the_parent(tmp_path: Path) -> None:
    # без GIT_CEILING_DIRECTORIES ls-files взял бы родительский репо и вернул пустой список
    git(tmp_path, "init", "-q")
    src = tmp_path / "ignored"
    write(src, "train.py")
    (src / ".git").mkdir()  # не настоящий репозиторий
    stats = copy_repo_snapshot(src, tmp_path / "snap")
    assert stats["mode"] == "directory"
    assert listing(tmp_path / "snap") == {"train.py"}


class Proc:
    def __init__(self, code: int, hang: bool = False) -> None:
        self.pid = 4242
        self.code = code
        self.hang = hang
        self.killed = False

    def wait(self, timeout: float | None = None) -> int:
        if self.hang and not self.killed:
            raise subprocess.TimeoutExpired(["docker"], timeout or 0)
        return self.code


class Popen:
    """Scripted docker CLI: (exit code, stdout) per call, in order; records the calls."""

    def __init__(self, *outputs: tuple[int, bytes]) -> None:
        self.outputs = list(outputs)
        self.calls: list[list[str]] = []
        self.procs: list[Proc] = []

    def __call__(self, args: list[str], **kwargs: Any) -> Proc:
        self.calls.append(args)
        if args[0] == "taskkill":
            for proc in self.procs:
                proc.killed = True
            return Proc(0)
        code, data = self.outputs.pop(0) if self.outputs else (0, b"")
        out: IO[bytes] = kwargs["stdout"]
        out.write(data)
        proc = Proc(code)
        self.procs.append(proc)
        return proc


def test_build_reports_local_snapshot_counts(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    write(repo, "train.py")
    write(repo, ".env", "TOKEN=secret")
    popen = Popen((1, b"boom"))
    events: list[dict[str, Any]] = []
    DockerSandbox(tmp_path / "ws", popen=popen).build(
        BuildRequest(
            run_id="r", attempt=1, python_version="3.11", repo_path=repo, progress=events.append
        )
    )
    (snap,) = [e for e in events if e["phase"] == "local_snapshot"]
    assert snap == {"phase": "local_snapshot", "mode": "directory", "skipped_secret": 1}
    assert "TOKEN" not in str(events) and ".env" not in str(events)
    assert not (tmp_path / "ws" / "r" / "build" / "repo-snapshot" / ".env").exists()


def test_lock_pins_keep_only_plain_pins() -> None:
    text = (
        "numpy==1.26.4\n--index-url https://evil.example/simple\n"
        "evil @ git+https://evil.example/x.git\n-e file:///tmp/x\n# comment\n"
        "torch==2.3.1+cpu\nbad name==1\nx==1; os.system('id')\n  scipy==1.13.0  \n"
    )
    assert lock_pins(text) == ["numpy==1.26.4", "torch==2.3.1+cpu", "scipy==1.13.0"]


def test_export_lockfile_is_limited_and_filtered(tmp_path: Path) -> None:
    lock = b"numpy==1.26.4\n--extra-index-url https://evil.example\n"
    popen = Popen((0, b""), (0, lock))  # docker build, затем чтение лока
    sandbox = DockerSandbox(tmp_path / "ws", popen=popen, memory="4g", cpus=2.0)
    sandbox._ncpu_checked = True  # без `docker info`
    result = sandbox.build(BuildRequest(run_id="r", attempt=1, python_version="3.11"))

    assert result.lockfile is not None
    assert Path(result.lockfile).read_text(encoding="utf-8") == "numpy==1.26.4\n"
    run = popen.calls[1]
    assert run[run.index("--memory") + 1] == "4g" and run[run.index("--cpus") + 1] == "2.0"
    assert "head" in run and "--network" in run


def test_oversized_lockfile_is_dropped(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("reprolab.sandbox.docker.LOCKFILE_MAX_BYTES", 20)
    popen = Popen((0, b""), (0, b"numpy==1.26.4\n" * 10))
    sandbox = DockerSandbox(tmp_path / "ws", popen=popen)
    result = sandbox.build(BuildRequest(run_id="r", attempt=1, python_version="3.11"))
    assert result.succeeded and result.lockfile is None


def test_dir_size_does_not_follow_links(tmp_path: Path) -> None:
    write(tmp_path / "out", "a.bin", "12345")
    write(tmp_path / "outside", "big.bin", "x" * 1000)
    # на Windows без прав на симлинки — проверяем только подсчёт
    with contextlib.suppress(OSError):
        (tmp_path / "out" / "link").symlink_to(tmp_path / "outside", target_is_directory=True)
    assert dir_size(tmp_path / "out") == 5


def test_exec_stops_container_when_output_dir_grows_past_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out_dir = tmp_path / "out"
    write(out_dir, "dataset.bin", "d" * 100)  # уже было до запуска — не считается

    class Filling(Popen):
        def __call__(self, args: list[str], **kwargs: Any) -> Proc:
            proc = super().__call__(args, **kwargs)
            if args[1:2] == ["run"]:
                write(out_dir, "junk.bin", "j" * 50)
                proc.hang = True
            return proc

    monkeypatch.setattr("reprolab.sandbox.docker.OUTPUT_CHECK_INTERVAL_S", 0.01)
    popen = Filling()
    sandbox = DockerSandbox(tmp_path / "ws", popen=popen, max_output_bytes=10)
    result = sandbox.exec("img", ["python", "t.py"], timeout=60, out_dir=out_dir)

    assert result.timed_out and result.stop_reason == "output_limit"
    assert "output directory grew" in result.stderr_tail
    assert any(c[1:3] == ["rm", "-f"] for c in popen.calls)


def test_exec_with_network_has_no_output_limit(tmp_path: Path) -> None:
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    popen = Popen((0, b"ok"))
    sandbox = DockerSandbox(tmp_path / "ws", popen=popen, max_output_bytes=1)
    write(out_dir, "data.bin", "x" * 100)
    result = sandbox.exec("img", ["true"], timeout=60, network=True, out_dir=out_dir)
    assert not result.timed_out and result.stop_reason is None
