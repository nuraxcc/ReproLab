"""Trusted wheel cache, CPU torch variant, build progress (no network, no docker)."""

import hashlib
import json
import os
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from reprolab.agents.env_builder import EnvBuilder, choose_torch_variant
from reprolab.sandbox import BuildRequest, BuildResult, DockerSandbox, ExecResult
from reprolab.sandbox.docker import INSTALL_SCRIPT, download_progress, render_dockerfile
from reprolab.sandbox.docker import remove_run_images as real_remove_run_images
from reprolab.sandbox.wheel_cache import (
    LOCK,
    MANIFEST,
    TORCH_CPU_INDEX,
    WheelCache,
    cache_lock,
    container_download_args,
    is_plain_requirement,
    split_torch,
)
from reprolab.schemas import RepoSpec
from reprolab.state import RunInput, RunState
from reprolab.tracing import Tracer

GOOD = b"good wheel bytes"
TORCH = b"torch cpu wheel"
TORCH_NAME = "torch-2.4.1+cpu-cp38-cp38-linux_x86_64.whl"


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def fake_fetch(url: str, headers: dict[str, str]) -> bytes | None:
    if url == "https://pypi.org/simple/tabulate/":
        files = [{"filename": "tabulate-0.9.0-py3-none-any.whl", "hashes": {"sha256": sha(GOOD)}}]
        return json.dumps({"files": files}).encode()
    if url == "https://pypi.org/simple/evil/":
        return json.dumps(
            {"files": [{"filename": "evil-1.0-py3-none-any.whl", "hashes": {"sha256": "0" * 64}}]}
        ).encode()
    if url == f"{TORCH_CPU_INDEX}/torch/":
        href = (
            "https://download-r2.pytorch.org/whl/cpu/torch-2.4.1%2Bcpu-cp38-cp38-linux_x86_64.whl"
        )
        return f'<a href="{href}#sha256={sha(TORCH)}">torch</a>'.encode()
    return None


class FakeRunner:
    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def __call__(
        self, args: list[str], timeout: float, log: Path, heartbeat: Callable[[], None]
    ) -> int | None:
        self.calls.append(args)
        if args[1] == "rm":
            return 0
        if "--dry-run" in " ".join(args):
            return 1  # resolve-only путь не сработал — проверяем запасной (скачивание в контейнере)
        # каталог staging на хосте — источник монтирования в /out
        mount = next(a for a in args if a.startswith("type=bind,") and a.endswith("target=/out"))
        dest = Path(mount.split("source=", 1)[1].split(",target=", 1)[0])
        heartbeat()
        if "--no-deps" in args:
            (dest / TORCH_NAME).write_bytes(TORCH)
        else:
            (dest / "tabulate-0.9.0-py3-none-any.whl").write_bytes(GOOD)
            # подменённый файл: хеш не совпадает с индексом — должен быть удалён
            (dest / "evil-1.0-py3-none-any.whl").write_bytes(b"tampered")
        log.write_text("ok", encoding="utf-8")
        return 0


def test_container_download_args_are_hardened(tmp_path: Path) -> None:
    staging, inputs, cache = tmp_path / "out", tmp_path / "in", tmp_path / "cache"
    args = container_download_args(
        "docker",
        "reprolab-prefetch-x",
        "3.8",
        staging=staging,
        inputs=inputs,
        cache=cache,
        requirements_file="prefetch-torch.txt",
        index_url=TORCH_CPU_INDEX,
        no_deps=True,
    )
    image = args.index("python:3.8-slim")
    docker_opts, pip_cmd = args[:image], args[image + 1 :]
    assert docker_opts[:3] == ["docker", "run", "--rm"]
    for flag in ("--read-only", "--pull=missing"):
        assert flag in docker_opts
    pairs = {(docker_opts[i], docker_opts[i + 1]) for i in range(len(docker_opts) - 1)}
    assert {
        ("--cap-drop", "ALL"),
        ("--security-opt", "no-new-privileges"),
        ("--user", "65534:65534"),
        ("--memory", "4g"),
        ("--memory-swap", "4g"),
        ("--pids-limit", "256"),
    } <= pairs
    assert any(o.startswith("/tmp:rw,") for o in docker_opts)
    # только три монтирования: staging (rw), требования и проверенный кэш (ro)
    mounts = [docker_opts[i + 1] for i, a in enumerate(docker_opts) if a == "--mount"]
    assert mounts == [
        f"type=bind,source={staging.resolve()},target=/out",
        f"type=bind,source={inputs.resolve()},target=/in,readonly",
        f"type=bind,source={cache.resolve()},target=/cache,readonly",
    ]
    assert "-v" not in docker_opts and "--volume" not in docker_opts
    assert "--env-file" not in docker_opts and "--network" not in docker_opts
    envs = [docker_opts[i + 1] for i, a in enumerate(docker_opts) if a == "--env"]
    assert envs == ["HOME=/tmp", "PIP_NO_CACHE_DIR=1", "PYTHONDONTWRITEBYTECODE=1"]
    assert pip_cmd[:4] == ["python", "-m", "pip", "download"]
    # не --only-binary: иначе pip молча откатывает пакеты с зависимостями только в sdist
    assert "--prefer-binary" in pip_cmd and "--only-binary=:all:" not in pip_cmd
    assert "--no-deps" in pip_cmd
    assert pip_cmd[-2:] == ["-r", "/in/prefetch-torch.txt"]
    assert pip_cmd[pip_cmd.index("--index-url") + 1] == TORCH_CPU_INDEX
    # маркеры разрешает Python образа: никаких --platform/--python-version с хоста
    assert "--platform" not in args and "--python-version" not in args
    for bad in (
        {"requirements_file": "../x.txt"},
        {"index_url": "https://x.example/simple --trusted-host y"},
    ):
        kwargs: dict[str, Any] = {
            "staging": staging,
            "inputs": inputs,
            "cache": cache,
            "requirements_file": "prefetch-all.txt",
            **bad,
        }
        with pytest.raises(ValueError):
            container_download_args("docker", "n", "3.8", **kwargs)
    with pytest.raises(ValueError):
        container_download_args(
            "docker",
            "n",
            "3.8; rm",
            staging=staging,
            inputs=inputs,
            cache=cache,
            requirements_file="prefetch-all.txt",
        )
    assert split_torch(["torch==1.11.*", "numpy", "TorchVision", "-i x"]) == (
        ["torch==1.11.*", "TorchVision"],
        ["numpy", "-i x"],
    )


def test_prefetch_verifies_sha256_and_rejects_tampered(tmp_path: Path) -> None:
    runner = FakeRunner()
    cache = WheelCache(tmp_path / "wheel-cache", runner=runner, fetch=fake_fetch)
    beats: list[dict[str, Any]] = []
    result = cache.prefetch(
        "3.8",
        ("torch", "tabulate", "--extra-index-url https://x.example/simple"),
        torch_index_url=TORCH_CPU_INDEX,
        work_dir=tmp_path / "work",
        timeout_s=60,
        progress=beats.append,
    )
    assert result.ok
    assert sorted(result.files) == sorted([TORCH_NAME, "tabulate-0.9.0-py3-none-any.whl"])
    assert result.rejected == ["evil-1.0-py3-none-any.whl"]
    assert not (cache.wheels / "evil-1.0-py3-none-any.whl").exists()
    assert cache.manifest()[TORCH_NAME] == sha(TORCH)
    resolve, torch_step, all_step = runner.calls
    assert any("resolve-only prefetch failed" in n for n in result.notes)
    # pip запускается только в контейнере с образом целевого Python, не на хосте
    for call in runner.calls:
        assert call[:2] == ["docker", "run"] and "python:3.8-slim" in call
    assert torch_step[torch_step.index("--index-url") + 1] == TORCH_CPU_INDEX
    assert "--index-url" not in all_step and "--find-links" in all_step
    assert any("index options not used" in n for n in result.notes)
    assert beats and beats[0]["phase"] == "prefetch"
    # повторная проверка берёт хеш из манифеста, без сети
    offline = WheelCache(tmp_path / "wheel-cache", runner=runner, fetch=lambda u, h: None)
    assert sorted(offline.verify()[0]) == sorted(result.files)


UNSAFE_REQUIREMENTS = (
    "evilpkg @ git+https://example.com/evil.git",
    "git+https://example.com/evil.git#egg=evilpkg",
    "evilpkg @ https://example.com/evilpkg-1.0.tar.gz",
    "https://example.com/evilpkg-1.0.zip",
    "torch @ https://example.com/torch-2.4.1.tar.gz",
    "-e .",
    "--hash=sha256:" + "0" * 64,
    "numpy==1.26.4 --hash=sha256:" + "0" * 64,
    "numpy --config-settings=x=y",
    "numpy --global-option=build_ext",
    "-r other.txt",
    "-c constraints.txt",
    "./local",
    "../sibling",
    "file:///tmp/evil",
    "evilpkg @ file:///tmp/evil",
    "C:\\evil\\pkg",
    "evilpkg==${GITHUB_TOKEN}",
    "numpy\n-e git+https://example.com/evil.git",
    "numpy; python_version > '3'\t--global-option=x",
)
SAFE_REQUIREMENTS = (
    "numpy",
    "numpy==1.26.4",
    "torch==2.4.1+cpu",
    "scipy>=1.10,<2",
    "Pillow (>=9.0)",
    "requests[socks,security]~=2.31",
    'tqdm; python_version >= "3.8" and sys_platform == "linux"',
    "pyyaml===6.0.1",
)


def test_plain_requirement_grammar() -> None:
    for line in UNSAFE_REQUIREMENTS:
        assert not is_plain_requirement(line), line
    for line in SAFE_REQUIREMENTS:
        assert is_plain_requirement(line), line


def test_prefetch_never_sends_direct_urls_or_options_to_host_pip(tmp_path: Path) -> None:
    runner = FakeRunner()
    cache = WheelCache(tmp_path / "wheel-cache", runner=runner, fetch=fake_fetch)
    result = cache.prefetch(
        "3.8",
        (*UNSAFE_REQUIREMENTS, *SAFE_REQUIREMENTS),
        torch_index_url=TORCH_CPU_INDEX,
        work_dir=tmp_path / "work",
        timeout_s=60,
    )
    written = "".join(
        (tmp_path / "work" / "prefetch-in" / f"prefetch-{label}.txt").read_text(encoding="utf-8")
        for label in ("torch", "all")
    )
    lines = written.splitlines()
    for marker in ("@", "://", "git+", "--", "-e", "./", "file:", "${", "evil", "\\"):
        assert all(marker not in line for line in lines), (marker, lines)
    assert lines.count("torch==2.4.1+cpu") == 2  # шаг torch и общий шаг
    for line in SAFE_REQUIREMENTS:
        assert line in lines
    assert any("non-index requirements not used for prefetch" in n for n in result.notes)
    # и в аргументах pip нет ничего из недоверенных строк, кроме пути к файлу
    for args in runner.calls:
        assert not any("example.com" in a for a in args)


def test_build_mounts_wheel_cache_read_only_and_reports_progress(tmp_path: Path) -> None:
    from test_env_builder import FakePopen, Script

    cache = WheelCache(tmp_path / "wc", runner=FakeRunner(), fetch=fake_fetch)
    popen = FakePopen(
        [
            Script(0, stdout="Downloading torch (180.0MiB)\n Downloaded torch\n", timeout=True),
            Script(0, stdout="torch==2.4.1+cpu\n"),
        ]
    )
    sandbox = DockerSandbox(tmp_path / "ws", popen=popen, wheel_cache=cache)
    events: list[dict[str, Any]] = []
    result = sandbox.build(
        BuildRequest(
            run_id="r",
            attempt=1,
            python_version="3.8",
            requirements=("torch", "tabulate"),
            torch_index_url=TORCH_CPU_INDEX,
            progress=events.append,
        )
    )
    assert result.succeeded
    cmd = popen.calls[0]
    # CPU-вариант — свой каталог кэша, не смешивается с CUDA-колёсами
    assert f"wheels={cache.variant('cpu').wheels}" in cmd
    build_dir = tmp_path / "ws" / "r" / "build" / "attempt-1"
    dockerfile = (build_dir / "Dockerfile").read_text(encoding="utf-8")
    assert "--mount=type=bind,from=wheels,target=/wheels" in dockerfile
    assert ",rw" not in dockerfile  # bind-монтирование BuildKit по умолчанию только для чтения
    assert f"TORCH_INDEX={TORCH_CPU_INDEX} sh /opt/reprolab/install.sh" in dockerfile
    assert (build_dir / "torch.txt").read_text(encoding="utf-8") == "torch\n"
    assert (build_dir / "install.sh").read_bytes() == INSTALL_SCRIPT.encode()
    assert "prefetch-pins.txt prefetch-cached.txt install.sh /opt/reprolab/" in dockerfile
    assert (build_dir / "prefetch-cached.txt").read_text(encoding="utf-8").splitlines() == [
        "tabulate==0.9.0",
        "torch==2.4.1+cpu",
    ]
    phases = [e["phase"] for e in events]
    assert phases[:1] == ["prefetch"] and "prefetch_done" in phases and "build" in phases
    build_event = next(e for e in events if e["phase"] == "build")
    assert build_event["downloaded_bytes"] == 180 * 1024**2


def test_install_script_offline_first_then_network() -> None:
    offline = INSTALL_SCRIPT.index("--offline --no-index")
    network = INSTALL_SCRIPT.index('--index-url "$TORCH_INDEX" --no-deps')
    assert offline < network
    assert "> /tmp/reprolab-offline.log" in INSTALL_SCRIPT
    # офлайн — строго по версиям резолвера; перед сетью кэш ставит то, что у него есть
    assert '[ -s $R/prefetch-pins.txt ] && C="-c $R/prefetch-pins.txt"' in INSTALL_SCRIPT
    assert "--offline --no-index $FL $C -r $R/requirements.txt" in INSTALL_SCRIPT
    prefill = INSTALL_SCRIPT.index("--no-deps -r $R/prefetch-cached.txt")
    assert INSTALL_SCRIPT.index("installing from the network") < prefill < network
    plain = render_dockerfile("3.11", has_requirements=True, has_repo=False)
    assert "from=wheels" not in plain and "TORCH_INDEX" not in plain


def test_download_progress_parses_uv_log() -> None:
    log = (
        "#12 3.1 Downloading torch (2.3GiB)\n#12 3.2 Downloading numpy (13.5MiB)\n"
        "#12 40.0  Downloaded numpy\n"
    )
    info = download_progress(log)
    assert info["downloaded_bytes"] == int(13.5 * 1024**2)
    assert info["pending"] == ["torch"]


def test_choose_torch_variant(tmp_path: Path) -> None:
    gpu = tmp_path / "gpu"
    gpu.mkdir()
    (gpu / "train.py").write_text("model = Net().cuda()\n", encoding="utf-8")
    assert choose_torch_variant(gpu, host_has_cuda=True)[0] == "cuda"
    assert choose_torch_variant(gpu, host_has_cuda=False)[0] == "cpu"
    sgc = tmp_path / "sgc"
    sgc.mkdir()
    (sgc / "args.py").write_text("cuda = torch.cuda.is_available()\n", encoding="utf-8")
    (sgc / "citation.py").write_text("if cuda:\n    model.cuda()\n", encoding="utf-8")
    assert choose_torch_variant(sgc, host_has_cuda=True) == (
        "cpu",
        "every CUDA use is behind a CUDA availability check",
    )


class RecordingSandbox:
    def __init__(self) -> None:
        self.requests: list[BuildRequest] = []

    def available(self) -> bool:
        return True

    def build(self, spec: BuildRequest) -> BuildResult:
        self.requests.append(spec)
        assert spec.progress is not None
        spec.progress({"phase": "build", "elapsed_s": 30})
        return BuildResult(succeeded=True, env_id="img:1")

    def exec(
        self,
        env_id: str,
        cmd: list[str],
        timeout: float,
        network: bool = False,
        out_dir: Path | None = None,
    ) -> ExecResult:
        return ExecResult(exit_code=0)


def test_env_builder_passes_cpu_index_and_emits_variant_and_progress(tmp_path: Path) -> None:
    repo = tmp_path / "sgc"
    repo.mkdir()
    (repo / "requirements.txt").write_text("torch\nnumpy\n", encoding="utf-8")
    (repo / "citation.py").write_text(
        "import torch\nif torch.cuda.is_available():\n    x.cuda()\n", encoding="utf-8"
    )
    state = RunState(
        run_id="r",
        input=RunInput(repo_url=str(repo)),
        repo=RepoSpec(
            url=str(repo),
            entrypoints=["citation.py"],
            dependency_files=["requirements.txt"],
            local_path=str(repo),
        ),
    )
    sandbox = RecordingSandbox()
    tracer = Tracer("t")
    EnvBuilder(sandbox, host_has_cuda=True).run(state, tracer)
    assert sandbox.requests[0].torch_index_url == TORCH_CPU_INDEX
    assert sandbox.requests[0].timeout_s == 3600.0
    variant = next(e for e in tracer.events if e["event"] == "torch_variant")
    assert variant["data"]["torch_variant"] == "cpu"
    progress = next(e for e in tracer.events if e["event"] == "build_progress")
    assert progress["data"] == {"number": 1, "phase": "build", "elapsed_s": 30}

    forced = RecordingSandbox()
    EnvBuilder(forced, torch_variant="cuda").run(state, Tracer("t"))
    assert forced.requests[0].torch_index_url is None


def test_default_sandbox_uses_shared_cache_next_to_workspace(tmp_path: Path) -> None:
    sandbox = DockerSandbox(tmp_path / "workspace", popen=subprocess.Popen)
    assert sandbox.wheel_cache is not None
    assert sandbox.wheel_cache.root == (tmp_path / "wheel-cache").resolve()


CPU_INDEX_TORCH = (
    '<a href="https://download-r2.pytorch.org/whl/cpu/torch-2.4.0%2Bcpu-cp38-cp38-linux_x86_64.whl'
    '#sha256=aa">x</a>'
    '<a href="https://download-r2.pytorch.org/whl/cpu/torch-2.4.1%2Bcpu-cp38-cp38-linux_x86_64.whl'
    '#sha256=bb">x</a>'
    '<a href="https://download-r2.pytorch.org/whl/cpu/torch-2.5.0%2Bcpu-cp39-cp39-linux_x86_64.whl'
    '#sha256=cc">x</a>'
    '<a href="https://download-r2.pytorch.org/whl/cpu/torch-2.6.0.dev20241001%2Bcpu-cp38-cp38-'
    'linux_x86_64.whl#sha256=dd">x</a>'
)
CPU_INDEX_TV = (
    '<a href="https://download-r2.pytorch.org/whl/cpu/torchvision-0.19.1%2Bcpu-cp38-cp38-'
    'linux_x86_64.whl#sha256=ee">x</a>'
)


def test_align_torch_family_pins_matching_cpu_set(monkeypatch: Any) -> None:
    from reprolab.agents.env_builder import align_torch_family
    from reprolab.sandbox import wheel_cache

    pages = {
        f"{TORCH_CPU_INDEX}/torch/": CPU_INDEX_TORCH,
        f"{TORCH_CPU_INDEX}/torchvision/": CPU_INDEX_TV,
    }
    monkeypatch.setattr(
        wheel_cache, "index_fetch", lambda url, h: pages[url].encode() if url in pages else None
    )
    reqs = ("numpy", "hydra-core", "torch", "torchvision", "torchaudio")
    aligned, changes = align_torch_family(reqs, "3.8")
    # torchaudio 2.4 нет в индексе (в фикстуре) — оставлен резолверу
    assert aligned == ("numpy", "hydra-core", "torch==2.4.1", "torchvision==0.19.*", "torchaudio")
    assert changes == [
        "torch -> torch==2.4.1: newest CPU build for python 3.8",
        "torchvision -> torchvision==0.19.*: paired with torch 2.4.1",
    ]
    # пин автора сохраняется, компаньон подстраивается под него
    pinned, _ = align_torch_family(("torch==1.11.0", "torchvision"), "3.8")
    assert pinned == ("torch==1.11.0", "torchvision")  # 0.12 нет в индексе фикстуры
    assert align_torch_family(("numpy",), "3.8") == (("numpy",), [])


def test_wheel_cache_variants_are_separate_dirs(tmp_path: Path) -> None:
    cache = WheelCache(tmp_path / "wc")
    assert cache.variant("cpu").wheels == tmp_path / "wc" / "cpu" / "wheels"
    assert cache.variant("default").wheels == tmp_path / "wc" / "default" / "wheels"


def test_choose_torch_variant_finds_unguarded_use_and_scopes_to_run_scripts(tmp_path: Path) -> None:
    from reprolab.agents.env_builder import variant_scan_files
    from reprolab.schemas import RunCommand

    dgi = tmp_path / "dgi"
    dgi.mkdir()
    # реальный DGI: блок под is_available(), но `tot = tot.cuda()` ниже — без проверки
    (dgi / "execute.py").write_text(
        "import torch\nif torch.cuda.is_available():\n    model.cuda()\n"
        "x = a.cuda() if use_cuda else a\ntot = torch.zeros(1)\ntot = tot.cuda()\n",
        encoding="utf-8",
    )
    assert choose_torch_variant(dgi, True) == ("cuda", "unguarded CUDA use in execute.py:6")
    dev = tmp_path / "dev"
    dev.mkdir()
    (dev / "run.py").write_text("t = torch.ones(1, device='cuda')\n", encoding="utf-8")
    assert choose_torch_variant(dev, True)[0] == "cuda"

    sgc = tmp_path / "sgc"
    sgc.mkdir()
    (sgc / "citation.py").write_text(
        "from utils import load\nif args.cuda:\n    model.cuda()\n", encoding="utf-8"
    )
    (sgc / "utils.py").write_text("def load(cuda):\n    if cuda:\n    \tx = x.cuda()\n", "utf-8")
    (sgc / "downstream").mkdir()
    (sgc / "downstream" / "train.py").write_text("model.cuda()\n", encoding="utf-8")
    spec = RepoSpec(
        url="x",
        entrypoints=["citation.py", "downstream/train.py"],
        commands=[RunCommand(command=["python", "citation.py", "--tuned"])],
        local_path=str(sgc),
    )
    files = variant_scan_files(sgc, spec)
    assert [f.name for f in files] == ["citation.py", "utils.py"]
    assert choose_torch_variant(sgc, True, files)[0] == "cpu"
    assert choose_torch_variant(sgc, True)[0] == "cuda"  # весь репозиторий — уже не так


def test_ingest_rejects_symlinks_dirs_non_wheels_oversize_and_bad_hashes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from reprolab.sandbox import wheel_cache

    cache = WheelCache(tmp_path / "wc", fetch=fake_fetch)
    staging = tmp_path / "out"
    staging.mkdir()
    (staging / "tabulate-0.9.0-py3-none-any.whl").write_bytes(GOOD)
    (staging / "evil-1.0-py3-none-any.whl").write_bytes(b"tampered")
    (staging / "notes.txt").write_bytes(b"x")
    (staging / "tabulate-0.9.0.tar.gz").write_bytes(GOOD)
    (staging / "dir-1.0-py3-none-any.whl").mkdir()
    secret = tmp_path / "host-secret.txt"
    secret.write_text("secret", encoding="utf-8")
    try:
        os.symlink(secret, staging / "link-1.0-py3-none-any.whl")
        has_symlink = True
    except OSError:  # Windows без прав на symlink
        has_symlink = False
    rejected = cache.ingest(staging)
    expected = {
        "evil-1.0-py3-none-any.whl",
        "notes.txt",
        "tabulate-0.9.0.tar.gz",
        "dir-1.0-py3-none-any.whl",
    } | ({"link-1.0-py3-none-any.whl"} if has_symlink else set())
    assert set(rejected) == expected
    assert sorted(p.name for p in cache.wheels.iterdir()) == ["tabulate-0.9.0-py3-none-any.whl"]
    assert cache.manifest() == {"tabulate-0.9.0-py3-none-any.whl": sha(GOOD)}
    assert list(staging.iterdir()) == [] and secret.read_text(encoding="utf-8") == "secret"

    # копия из /cache с тем же содержимым — принимается без сети, дубль удаляется
    (staging / "tabulate-0.9.0-py3-none-any.whl").write_bytes(GOOD)
    offline = WheelCache(tmp_path / "wc", fetch=lambda u, h: None)
    assert offline.ingest(staging) == [] and list(staging.iterdir()) == []
    # подмена под именем файла из кэша — отклоняется по манифесту
    (staging / "tabulate-0.9.0-py3-none-any.whl").write_bytes(b"swapped")
    assert offline.ingest(staging) == ["tabulate-0.9.0-py3-none-any.whl"]
    assert (cache.wheels / "tabulate-0.9.0-py3-none-any.whl").read_bytes() == GOOD

    monkeypatch.setattr(wheel_cache, "MAX_WHEEL_BYTES", 4)
    (staging / "tabulate-0.9.0-py3-none-any.whl").write_bytes(GOOD)
    assert offline.ingest(staging) == ["tabulate-0.9.0-py3-none-any.whl"]


def test_prefetch_timeout_removes_container(tmp_path: Path) -> None:
    calls: list[list[str]] = []

    def runner(args: list[str], timeout: float, log: Path, beat: Callable[[], None]) -> int | None:
        calls.append(args)
        return None if args[1] == "run" else 0

    cache = WheelCache(tmp_path / "wc", runner=runner, fetch=fake_fetch, docker="C:/d/docker.exe")
    result = cache.prefetch(
        "3.11", ("numpy",), torch_index_url=None, work_dir=tmp_path / "w", timeout_s=5
    )
    assert not result.ok and any("timed out" in n for n in result.notes)
    resolve, rm_resolve, run, rm = calls
    for started, removed in ((resolve, rm_resolve), (run, rm)):
        name = started[started.index("--name") + 1]
        assert removed == ["C:/d/docker.exe", "rm", "-f", name]
    assert run[0] == "C:/d/docker.exe"
    assert not (tmp_path / "w" / "prefetch-out").exists()


# --- resolve in the container, download on the host ----------------------------------------

TAB = "tabulate-0.9.0-py3-none-any.whl"
PYPI_FILES = "https://files.pythonhosted.org/packages/ab/cd"


def report_entry(
    url: str, sha256: str | None, name: str = "x", version: str | None = None
) -> dict[str, Any]:
    archive: dict[str, Any] = {"hashes": {"sha256": sha256}} if sha256 else {}
    meta: dict[str, Any] = {"name": name} if version is None else {"name": name, "version": version}
    return {"metadata": meta, "download_info": {"url": url, "archive_info": archive}}


def test_report_pins_include_sdists_and_drop_unsafe_values() -> None:
    from reprolab.sandbox.wheel_download import report_pins

    report = {
        "install": [
            report_entry(f"{PYPI_FILES}/{TAB}", sha(GOOD), "tabulate", "0.9.0"),
            # зависимость только в sdist: в кэш не попадёт, но её версия ограничивает установку
            report_entry(f"{PYPI_FILES}/antlr4-python3-runtime-4.9.3.tar.gz", None,
                         "antlr4-python3-runtime", "4.9.3"),
            report_entry(f"{PYPI_FILES}/{TAB}", sha(GOOD), "--index-url", "1.0"),
            report_entry(f"{PYPI_FILES}/{TAB}", sha(GOOD), "x", "1.0 --pre"),
            report_entry(f"{PYPI_FILES}/{TAB}", sha(GOOD), "noversion"),
        ]
    }  # fmt: skip
    assert report_pins(report) == ["antlr4-python3-runtime==4.9.3", "tabulate==0.9.0"]
    assert report_pins("junk") == []


def test_pin_from_filename() -> None:
    from reprolab.sandbox.wheel_cache import pin_from_filename

    assert pin_from_filename("hydra_core-1.3.8-py3-none-any.whl") == "hydra_core==1.3.8"
    assert pin_from_filename(TORCH_NAME) == "torch==2.4.1+cpu"
    assert pin_from_filename("antlr4-python3-runtime-4.9.3.tar.gz") == (
        "antlr4-python3-runtime==4.9.3"
    )
    assert pin_from_filename("report.json") is None


def test_unique_pins_drop_packages_seen_with_several_versions() -> None:
    from reprolab.sandbox.wheel_cache import unique_pins

    pins, ambiguous = unique_pins(
        ["fsspec==2024.9.0", "fsspec==2024.6.1", "Hydra_Core==1.3.8", "hydra-core==1.3.8", "x==1"]
    )
    # шаги torch и all выбрали разные fsspec: противоречивые ограничения не пишем
    assert ambiguous == ["fsspec"]
    assert pins == ["Hydra_Core==1.3.8", "hydra-core==1.3.8", "x==1"]


def test_report_path_cached_pins_match_wheel_filenames(tmp_path: Path) -> None:
    # в отчёте имя `hydra-core`, в файле колеса `hydra_core` — сопоставление каноническое
    hydra = "hydra_core-1.3.8-py3-none-any.whl"
    body = b"hydra wheel"

    def fetch(url: str, headers: dict[str, str]) -> bytes | None:
        if url == "https://pypi.org/simple/hydra-core/":
            return json.dumps(
                {"files": [{"filename": hydra, "hashes": {"sha256": sha(body)}}]}
            ).encode()
        return None

    def opener(request: Any, timeout: float) -> FakeResponse:
        return FakeResponse(body)

    def runner(args: list[str], timeout: float, log: Path, beat: Callable[[], None]) -> int | None:
        mount = next(a for a in args if a.endswith("target=/out"))
        out = Path(mount.split("source=", 1)[1].split(",target=", 1)[0])
        report = {
            "install": [
                report_entry(f"{PYPI_FILES}/{hydra}", sha(body), "hydra-core", "1.3.8"),
                report_entry(f"{PYPI_FILES}/antlr4-python3-runtime-4.9.3.tar.gz", None,
                             "antlr4-python3-runtime", "4.9.3"),
            ]
        }  # fmt: skip
        (out / "report.json").write_text(json.dumps(report), encoding="utf-8")
        return 0

    cache = WheelCache(tmp_path / "wc", runner=runner, fetch=fetch, opener=opener)
    result = cache.prefetch(
        "3.8", ("hydra-core",), torch_index_url=None, work_dir=tmp_path / "w", timeout_s=60
    )
    assert result.pins == ["antlr4-python3-runtime==4.9.3", "hydra-core==1.3.8"]
    assert result.cached_pins == ["hydra_core==1.3.8"]


def test_fallback_pins_cover_sdists_which_are_not_cached(tmp_path: Path) -> None:
    def runner(args: list[str], timeout: float, log: Path, beat: Callable[[], None]) -> int | None:
        if args[1] == "rm":
            return 0
        if "--dry-run" in " ".join(args):
            return 1
        mount = next(a for a in args if a.endswith("target=/out"))
        out = Path(mount.split("source=", 1)[1].split(",target=", 1)[0])
        (out / TAB).write_bytes(GOOD)
        (out / "antlr4-python3-runtime-4.9.3.tar.gz").write_bytes(b"sdist")
        log.write_text("ok", encoding="utf-8")
        return 0

    cache = WheelCache(tmp_path / "wc", runner=runner, fetch=fake_fetch)
    result = cache.prefetch(
        "3.8", ("tabulate",), torch_index_url=None, work_dir=tmp_path / "w", timeout_s=60
    )
    assert result.pins == ["antlr4-python3-runtime==4.9.3", "tabulate==0.9.0"]
    assert result.cached_pins == ["tabulate==0.9.0"]
    assert result.files == [TAB] and result.rejected == []
    assert any("sdists not cached" in n for n in result.notes)


class FakeResponse:
    def __init__(self, body: bytes, status: int = 200) -> None:
        self.body, self.status, self.pos = body, status, 0
        self.headers = {"Content-Length": str(len(body))}

    def read(self, amt: int = -1) -> bytes:
        chunk = self.body[self.pos : self.pos + (amt if amt > 0 else len(self.body))]
        self.pos += len(chunk)
        return chunk

    def close(self) -> None:
        pass


def test_resolve_args_two_mounts_pinned_pip_dry_run(tmp_path: Path) -> None:
    from reprolab.sandbox.wheel_cache import container_resolve_args, resolver_pip

    args = container_resolve_args(
        "docker",
        "n",
        "3.11",
        staging=tmp_path / "out",
        inputs=tmp_path / "in",
        requirements_file="prefetch-all.txt",
        extra_index_url=TORCH_CPU_INDEX,
        scratch=tmp_path / "scratch",
    )
    mounts = [args[i + 1] for i, a in enumerate(args) if a == "--mount"]
    # временные файлы pip — на диске, не в tmpfs 512 МБ (pip 25.0.1 качает torch при --dry-run)
    assert [m.rsplit("target=", 1)[1] for m in mounts] == ["/out", "/in,readonly", "/scratch"]
    assert "TMPDIR=/scratch" in args
    assert args[:3] == ["docker", "run", "--rm"] and "--read-only" in args
    image = args.index("python:3.11-slim")
    assert args[image + 1 : image + 3] == ["sh", "-c"]
    script = args[-1]
    assert "--require-hashes -r /in/resolver-pip.txt" in script
    assert "--dry-run" in script and "--ignore-installed" in script
    # resolver pip ставится только колесом с хешем; разрешение — --prefer-binary
    assert "--only-binary=:all: --target /tmp/resolver-pip" in script
    assert "--prefer-binary --report /out/report.json" in script
    assert f"--extra-index-url {TORCH_CPU_INDEX}" in script
    assert [resolver_pip(v) for v in ("3.7", "3.8", "3.9", "3.12")] == [
        "24.0",
        "25.0.1",
        "26.0",
        "26.3",
    ]


def test_parse_report_rejects_malicious_entries() -> None:
    from reprolab.sandbox.wheel_download import parse_report

    good = report_entry(f"{PYPI_FILES}/{TAB}", sha(GOOD), "tabulate")
    report = {
        "install": [
            good,
            report_entry(f"http://files.pythonhosted.org/p/{TAB}", sha(GOOD)),
            report_entry(f"https://evil.example/{TAB}", sha(GOOD)),
            report_entry(f"https://files.pythonhosted.org.evil.example/{TAB}", sha(GOOD)),
            report_entry(f"https://user@files.pythonhosted.org/p/{TAB}", sha(GOOD)),
            report_entry(
                "https://files.pythonhosted.org/p/../../etc/x-1-py3-none-any.whl", sha(GOOD)
            ),
            report_entry(
                "https://files.pythonhosted.org/p/%2e%2e%2fx-1-py3-none-any.whl", sha(GOOD)
            ),
            report_entry("https://files.pythonhosted.org/p/evil-1.0.tar.gz", sha(GOOD)),
            report_entry(f"{PYPI_FILES}/{TAB}", None),
            report_entry(f"{PYPI_FILES}/{TAB}", "zz" * 32),
            {"download_info": {"url": 5}},
            "junk",
        ]
    }
    accepted, refused = parse_report(report)
    assert [w.filename for w in accepted] == [TAB]
    assert len(refused) == 11
    assert parse_report({"install": "x"}) == ([], [])


def test_prefetch_resolves_in_container_and_downloads_on_host(tmp_path: Path) -> None:
    requested: list[str] = []
    bodies = {f"{PYPI_FILES}/{TAB}": GOOD, f"{PYPI_FILES}/evil-1.0-py3-none-any.whl": b"bad"}

    def opener(request: Any, timeout: float) -> FakeResponse:
        requested.append(request.full_url)
        return FakeResponse(bodies[request.full_url])

    calls: list[list[str]] = []

    def runner(args: list[str], timeout: float, log: Path, beat: Callable[[], None]) -> int | None:
        calls.append(args)
        mount = next(a for a in args if a.endswith("target=/out"))
        out = Path(mount.split("source=", 1)[1].split(",target=", 1)[0])
        report = {
            "install": [
                report_entry(f"{PYPI_FILES}/{TAB}", sha(GOOD), "tabulate"),
                # хеш в отчёте не совпадёт с файлом — файл в кэш не попадёт
                report_entry(f"{PYPI_FILES}/evil-1.0-py3-none-any.whl", sha(b"other"), "evil"),
                report_entry(f"https://evil.example/{TAB}", sha(GOOD)),
            ]
        }
        (out / "report.json").write_text(json.dumps(report), encoding="utf-8")
        return 0

    cache = WheelCache(tmp_path / "wc", runner=runner, fetch=fake_fetch, opener=opener)
    result = cache.prefetch(
        "3.11", ("tabulate", "evil"), torch_index_url=None, work_dir=tmp_path / "w", timeout_s=60
    )
    assert (
        len(calls) == 1 and "--dry-run" in calls[0][-1]
    )  # один запуск контейнера, без pip download
    assert requested == [f"{PYPI_FILES}/{TAB}", f"{PYPI_FILES}/evil-1.0-py3-none-any.whl"]
    assert result.files == [TAB] and cache.manifest() == {TAB: sha(GOOD)}
    assert result.downloaded_bytes == len(GOOD) and not result.ok
    assert any("sha256 mismatch for evil" in n for n in result.notes)
    assert any("host not allowed: evil.example" in n for n in result.notes)
    # повторный prefetch: всё уже в кэше, ничего не качается
    requested.clear()
    again = cache.prefetch(
        "3.11", ("tabulate",), torch_index_url=None, work_dir=tmp_path / "w", timeout_s=60
    )
    # tabulate уже в кэше — не качается; отвергнутый evil пробуется снова
    assert requested == [f"{PYPI_FILES}/evil-1.0-py3-none-any.whl"]
    assert again.downloaded_bytes == 0


def test_download_resumes_with_range_after_a_stall(tmp_path: Path) -> None:
    from reprolab.sandbox.wheel_download import PlannedWheel, download

    body = b"0123456789" * 1000
    seen: list[str | None] = []

    def opener(request: Any, timeout: float) -> FakeResponse:
        rng = request.get_header("Range")
        seen.append(rng)
        if rng is None:
            response = FakeResponse(body)

            # обрыв на середине: отдаём половину и «зависаем»
            def stall(amt: int = -1, r: FakeResponse = response) -> bytes:
                if r.pos >= len(body) // 2:
                    raise TimeoutError("stalled")
                chunk = r.body[r.pos : r.pos + min(amt, len(body) // 2 - r.pos)]
                r.pos += len(chunk)
                return chunk

            response.read = stall  # type: ignore[method-assign]
            return response
        start = int(rng.split("=")[1].rstrip("-"))
        return FakeResponse(body[start:], status=206)

    wheel = PlannedWheel(f"{PYPI_FILES}/{TAB}", TAB, sha(body), "tabulate")
    path = download(wheel, tmp_path, opener=opener, sleep=lambda s: None)
    assert path.read_bytes() == body
    assert seen == [None, f"bytes={len(body) // 2}-"]


def test_redirects_only_to_allowlisted_hosts() -> None:
    import urllib.error

    from reprolab.sandbox.wheel_download import _AllowlistRedirect, check_url

    handler = _AllowlistRedirect()
    with pytest.raises(urllib.error.URLError):
        handler.redirect_request(None, None, 302, "Found", {}, "https://evil.example/x.whl")
    assert check_url("https://download-r2.pytorch.org/whl/cpu/torch-2.4.1%2Bcpu-x.whl") is None


def _wheel(cache: WheelCache, name: str, size: int, age_s: float) -> None:
    cache.wheels.mkdir(parents=True, exist_ok=True)
    path = cache.wheels / name
    path.write_bytes(b"x" * size)
    stamp = 1_700_000_000 - age_s
    os.utime(path, (stamp, stamp))


def test_prune_removes_least_recently_used_until_under_limit(tmp_path: Path) -> None:
    cache = WheelCache(tmp_path / "default")
    _wheel(cache, "old-1.0-py3-none-any.whl", 100, age_s=300)
    _wheel(cache, "mid-1.0-py3-none-any.whl", 100, age_s=200)
    _wheel(cache, "new-1.0-py3-none-any.whl", 100, age_s=100)
    (cache.root / MANIFEST).write_text(
        json.dumps({n.name: "h" for n in cache.wheels.iterdir()}), encoding="utf-8"
    )
    removed = cache.prune(max_bytes=150)
    assert removed == ["old-1.0-py3-none-any.whl", "mid-1.0-py3-none-any.whl"]
    assert [p.name for p in cache.wheels.iterdir()] == ["new-1.0-py3-none-any.whl"]
    assert cache.manifest() == {"new-1.0-py3-none-any.whl": "h"}
    assert cache.prune(max_bytes=150) == []


def test_cache_lock_is_exclusive_and_released(tmp_path: Path) -> None:
    with cache_lock(tmp_path), pytest.raises(TimeoutError), cache_lock(tmp_path, wait_s=0.1):
        pass
    # после выхода lock снят ядром/разблокировкой — следующий берёт его сразу
    with cache_lock(tmp_path, wait_s=0.1):
        pass


def test_leftover_lock_file_of_a_dead_process_does_not_block(tmp_path: Path) -> None:
    # OS-lock снимается при смерти процесса: оставшийся файл ничего не значит
    (tmp_path / LOCK).write_text("12345", encoding="utf-8")
    with cache_lock(tmp_path, wait_s=0.1):
        pass


def test_lock_file_symlink_is_not_followed(tmp_path: Path) -> None:
    victim = tmp_path / "victim.txt"
    victim.write_text("keep", encoding="utf-8")
    root = tmp_path / "cache"
    root.mkdir()
    try:
        (root / LOCK).symlink_to(victim)
    except OSError:
        pytest.skip("symlinks need privileges on this Windows host")
    with pytest.raises(OSError), cache_lock(root, wait_s=0.1):
        pass
    assert victim.read_text(encoding="utf-8") == "keep"


def test_manifest_write_is_atomic_and_leaves_no_temp_files(tmp_path: Path) -> None:
    cache = WheelCache(tmp_path)
    tmp_path.mkdir(exist_ok=True)
    cache._write_manifest({"a-1-py3-none-any.whl": "h"})
    assert cache.manifest() == {"a-1-py3-none-any.whl": "h"}
    assert [p.name for p in tmp_path.iterdir()] == [MANIFEST]  # без *.tmp


def test_cli_cache_reports_and_prunes(tmp_path: Path) -> None:
    from typer.testing import CliRunner

    from reprolab.cli import app

    root = WheelCache(tmp_path / "wheel-cache")
    _wheel(root.variant("default"), "big-1.0-py3-none-any.whl", 2048, age_s=10)
    out = CliRunner().invoke(app, ["cache", "--workspace", str(tmp_path / "workspace")])
    assert out.exit_code == 0 and "default: 0.00 GB" in out.output
    out = CliRunner().invoke(
        app, ["cache", "--workspace", str(tmp_path / "workspace"), "--max-gb", "0"]
    )
    assert out.exit_code == 0 and "default: removed 1 wheels" in out.output
    assert not any(root.variant("default").wheels.iterdir())


def test_remove_run_images_deletes_only_this_runs_attempt_tags() -> None:
    calls: list[list[str]] = []

    def run(args: list[str], **_: Any) -> subprocess.CompletedProcess[str]:
        calls.append(args)
        out = "\n".join(["run-ab12-a1", "run-ab12-a2", "run-ab12-a1x", "run-ab123-a1", "run-zz-a1"])
        return subprocess.CompletedProcess(args, 0, out if args[1] == "images" else "", "")

    # оригинал импортирован при сборке модуля, до autouse-подмены в conftest
    removed = real_remove_run_images("run-ab12", docker="docker", run=run)
    assert removed == ["reprolab-env:run-ab12-a1", "reprolab-env:run-ab12-a2"]
    assert [c[1:] for c in calls[1:]] == [
        ["rmi", "reprolab-env:run-ab12-a1"],
        ["rmi", "reprolab-env:run-ab12-a2"],
    ]


def test_resolver_pip_is_installed_only_with_pinned_hashes() -> None:
    from reprolab.sandbox.wheel_cache import (
        RESOLVER_PIP_FILE,
        RESOLVER_PIP_SHA256,
        container_resolve_args,
        resolver_pip,
        resolver_pip_requirement,
    )

    for py in ("3.7", "3.8", "3.9", "3.10", "3.13"):
        line = resolver_pip_requirement(py)
        assert (
            line
            == f"pip=={resolver_pip(py)} --hash=sha256:{RESOLVER_PIP_SHA256[resolver_pip(py)]}\n"
        )
    args = container_resolve_args(
        "docker",
        "n",
        "3.11",
        staging=Path("s"),
        inputs=Path("i"),
        requirements_file="prefetch-all.txt",
    )
    script = args[-1]
    assert f"--require-hashes -r /in/{RESOLVER_PIP_FILE}" in script
    assert "pip==" not in script  # версия только в файле с хешем


def test_download_rejects_oversize_by_header_and_by_stream(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import reprolab.sandbox.wheel_download as wd

    monkeypatch.setattr(wd, "MAX_WHEEL_BYTES", 100)
    wheel = wd.PlannedWheel(f"{PYPI_FILES}/{TAB}", TAB, sha(b"x" * 200), "tabulate")

    def by_header(request: Any, timeout: float) -> FakeResponse:
        return FakeResponse(b"x" * 200)  # Content-Length 200 > 100

    with pytest.raises(RuntimeError, match="size cap"):
        wd.download(wheel, tmp_path, opener=by_header, sleep=lambda s: None)

    def no_length(request: Any, timeout: float) -> FakeResponse:
        response = FakeResponse(b"x" * 200)
        response.headers = {}  # сервер не сказал длину — режем по потоку
        return response

    with pytest.raises(RuntimeError, match="size cap"):
        wd.download(wheel, tmp_path, opener=no_length, sleep=lambda s: None)
    assert not (tmp_path / f"{TAB}.part").exists()


def test_directory_in_place_of_part_file_is_removed_not_followed(tmp_path: Path) -> None:
    from reprolab.sandbox.wheel_download import PlannedWheel, download

    body = b"wheel-bytes"
    (tmp_path / f"{TAB}.part").mkdir()
    (tmp_path / f"{TAB}.part" / "keep").write_text("x", encoding="utf-8")
    wheel = PlannedWheel(f"{PYPI_FILES}/{TAB}", TAB, sha(body), "tabulate")
    path = download(wheel, tmp_path, opener=lambda r, t: FakeResponse(body), sleep=lambda s: None)
    assert path.read_bytes() == body


def test_fallback_download_uses_disk_scratch_not_tmpfs(tmp_path: Path) -> None:
    # torch ~0.8 ГБ не влезает в tmpfs 512 МБ: временная папка pip — на диске (/scratch)
    runner = FakeRunner()
    cache = WheelCache(tmp_path / "wheel-cache", runner=runner, fetch=fake_fetch)
    work = tmp_path / "work"
    cache.prefetch("3.8", ("tabulate",), torch_index_url=None, work_dir=work, timeout_s=60)
    step = next(c for c in runner.calls if "download" in c and "--dry-run" not in " ".join(c))
    pairs = {(step[i], step[i + 1]) for i in range(len(step) - 1)}
    assert ("--env", "TMPDIR=/scratch") in pairs
    scratch = (work / "prefetch-tmp").resolve()
    assert ("--mount", f"type=bind,source={scratch},target=/scratch") in pairs
    assert not (work / "prefetch-tmp").exists()  # убрана после шага


def test_permanent_pip_errors_are_not_retried(tmp_path: Path) -> None:
    calls: list[list[str]] = []

    def runner(
        args: list[str], timeout: float, log: Path, heartbeat: Callable[[], None]
    ) -> int | None:
        calls.append(args)
        if args[1] == "rm":
            return 0
        log.write_text(
            "ERROR: No matching distribution found for networkx==2.2\n", encoding="utf-8"
        )
        return 1

    cache = WheelCache(tmp_path / "wheel-cache", runner=runner, fetch=fake_fetch)
    result = cache.prefetch(
        "3.8", ("networkx==2.2",), torch_index_url=None, work_dir=tmp_path / "w", timeout_s=60
    )
    downloads = [c for c in calls if "--dry-run" not in " ".join(c) and c[1] != "rm"]
    assert len(downloads) == 1
    assert any("permanent error, not retried" in n for n in result.notes)
