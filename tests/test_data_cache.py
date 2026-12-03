"""Shared, content-addressed dataset cache across runs (host-side, checksum-verified)."""

import hashlib
import json
from pathlib import Path

import pytest

from reprolab.agents import data_prep
from reprolab.agents.data_prep import TRUSTED_TORCHVISION_MD5, prepare_data, shared_cache_dir
from reprolab.sandbox import BuildRequest, BuildResult, ExecResult
from reprolab.state import TORCHVISION_DATASETS, DataItem
from reprolab.tracing import Tracer

CIFAR = DataItem(kind="torchvision", name="CIFAR10", root="cifar10")
ARCHIVE = b"cifar archive bytes" * 100
MD5 = hashlib.md5(ARCHIVE).hexdigest()
EVIL = b"attacker-controlled archive"
EVIL_MD5 = hashlib.md5(EVIL).hexdigest()


@pytest.fixture(autouse=True)
def trusted_fake_cifar(monkeypatch: pytest.MonkeyPatch) -> None:
    # тестовый «архив» вместо настоящего CIFAR-10: подменяем доверенную сумму только в тесте
    monkeypatch.setitem(
        data_prep.TRUSTED_TORCHVISION_MD5, "CIFAR10", {"cifar-10-python.tar.gz": MD5}
    )


class PrepSandbox:
    """Imitates the prep script: writes files + manifest.json into the mounted out dir."""

    def __init__(self, files: dict[str, bytes], manifest: list[dict[str, object]]) -> None:
        self.files = files
        self.manifest = manifest
        self.calls: list[tuple[bool, Path | None]] = []

    def available(self) -> bool:
        return True

    def build(self, spec: BuildRequest) -> BuildResult:
        raise NotImplementedError

    def exec(
        self,
        env_id: str,
        cmd: list[str],
        timeout: float,
        network: bool = False,
        out_dir: Path | None = None,
    ) -> ExecResult:
        self.calls.append((network, out_dir))
        assert out_dir is not None
        data = out_dir / "data"
        for rel, content in self.files.items():
            target = data / rel
            if not target.exists():  # из общего кэша файл уже на месте — «загрузки» нет
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(content)
        (data / "manifest.json").write_text(json.dumps(self.manifest), encoding="utf-8")
        return ExecResult(exit_code=0)


def manifest(rel: str = "0/cifar-10-python.tar.gz", md5: str = MD5) -> list[dict[str, object]]:
    return [{"rel": rel, "md5": md5, "sha256": None}]


def test_first_run_fills_cache_second_run_hits_offline(tmp_path: Path) -> None:
    shared = tmp_path / "data-cache"
    sandbox = PrepSandbox({"0/cifar-10-python.tar.gz": ARCHIVE}, manifest())
    tracer = Tracer("t")
    prepare_data(sandbox, "img", [CIFAR], tmp_path / "run1", tracer, "r", shared=shared)

    assert (shared / MD5 / "cifar-10-python.tar.gz").read_bytes() == ARCHIVE
    index = json.loads((shared / "index" / "torchvision-CIFAR10.json").read_text("utf-8"))
    assert index == [{"rel": "cifar-10-python.tar.gz", "md5": MD5}]
    assert sandbox.calls[0][0] is True  # первый раз — с сетью
    assert any(e["event"] == "data_cache_stored" for e in tracer.events)
    # общий кэш в контейнер не монтируется: только кэш прогона
    assert sandbox.calls[0][1] == tmp_path / "run1"

    tracer2 = Tracer("t2")
    sandbox2 = PrepSandbox({"0/cifar-10-python.tar.gz": b"WOULD BE A DOWNLOAD"}, manifest())
    prepare_data(sandbox2, "img", [CIFAR], tmp_path / "run2", tracer2, "r", shared=shared)
    assert sandbox2.calls[0][0] is False  # всё из кэша — сеть не нужна
    hit = next(e["data"] for e in tracer2.events if e["event"] == "data_cache_hit")
    assert hit == {"name": "CIFAR10", "bytes": len(ARCHIVE), "item": 0}
    copied = tmp_path / "run2" / "data" / "0" / "cifar-10-python.tar.gz"
    assert copied.read_bytes() == ARCHIVE


def test_corrupted_cache_entry_is_not_used(tmp_path: Path) -> None:
    shared = tmp_path / "data-cache"
    prepare_data(
        PrepSandbox({"0/cifar-10-python.tar.gz": ARCHIVE}, manifest()),
        "img",
        [CIFAR],
        tmp_path / "run1",
        Tracer("t"),
        "r",
        shared=shared,
    )
    (shared / MD5 / "cifar-10-python.tar.gz").write_bytes(b"tampered")
    sandbox = PrepSandbox({"0/cifar-10-python.tar.gz": ARCHIVE}, manifest())
    tracer = Tracer("t")
    prepare_data(sandbox, "img", [CIFAR], tmp_path / "run2", tracer, "r", shared=shared)
    assert sandbox.calls[0][0] is True
    assert not any(e["event"] == "data_cache_hit" for e in tracer.events)
    # свежая проверенная копия заменила испорченную
    assert (shared / MD5 / "cifar-10-python.tar.gz").read_bytes() == ARCHIVE


def test_manifest_lies_are_not_stored(tmp_path: Path) -> None:
    shared = tmp_path / "data-cache"
    bad: list[dict[str, object]] = [
        {"rel": "0/cifar-10-python.tar.gz", "md5": "0" * 32, "sha256": None},  # не та сумма
        {"rel": "../../secret", "md5": MD5, "sha256": None},  # выход из каталога
        {"rel": "7/x", "md5": MD5, "sha256": None},  # нет такого item
    ]
    sandbox = PrepSandbox({"0/cifar-10-python.tar.gz": ARCHIVE}, bad)
    prepare_data(sandbox, "img", [CIFAR], tmp_path / "run", Tracer("t"), "r", shared=shared)
    assert not (shared / ("0" * 32)).exists() or not any((shared / ("0" * 32)).iterdir())
    assert not (shared / MD5).exists()
    assert not (shared / "index").exists()


def test_url_without_declared_checksum_is_not_shared(tmp_path: Path) -> None:
    shared = tmp_path / "data-cache"
    item = DataItem(kind="url", url="https://example.com/d.bin")
    content = b"payload"
    sha = hashlib.sha256(content).hexdigest()
    sandbox = PrepSandbox({"0/d.bin": content}, [{"rel": "0/d.bin", "md5": None, "sha256": sha}])
    prepare_data(sandbox, "img", [item], tmp_path / "run", Tracer("t"), "r", shared=shared)
    assert not shared.exists() or not (shared / sha).exists()

    declared = DataItem(kind="url", url="https://example.com/d.bin", sha256=sha)
    sandbox = PrepSandbox({"0/d.bin": content}, [{"rel": "0/d.bin", "md5": None, "sha256": sha}])
    prepare_data(sandbox, "img", [declared], tmp_path / "run2", Tracer("t"), "r", shared=shared)
    assert (shared / sha / "d.bin").read_bytes() == content


def test_shared_cache_location(tmp_path: Path) -> None:
    assert shared_cache_dir(tmp_path / "workspace") == (tmp_path / "data-cache").resolve()


def test_poisoned_manifest_md5_is_rejected(tmp_path: Path) -> None:
    # контейнер подменил файл и честно посчитал его md5 — таблица хоста этого не примет
    shared = tmp_path / "data-cache"
    sandbox = PrepSandbox({"0/cifar-10-python.tar.gz": EVIL}, manifest(md5=EVIL_MD5))
    prepare_data(sandbox, "img", [CIFAR], tmp_path / "run", Tracer("t"), "r", shared=shared)
    assert not (shared / EVIL_MD5).exists() or not any((shared / EVIL_MD5).iterdir())
    assert not (shared / "index").exists()


def test_file_not_in_trusted_table_is_rejected(tmp_path: Path) -> None:
    # верная сумма, но под чужим именем — тоже не кэшируем
    shared = tmp_path / "data-cache"
    sandbox = PrepSandbox({"0/other.tar.gz": ARCHIVE}, manifest(rel="0/other.tar.gz"))
    prepare_data(sandbox, "img", [CIFAR], tmp_path / "run", Tracer("t"), "r", shared=shared)
    assert not (shared / "index").exists()


def test_index_with_untrusted_md5_is_ignored(tmp_path: Path) -> None:
    shared = tmp_path / "data-cache"
    (shared / EVIL_MD5).mkdir(parents=True)
    (shared / EVIL_MD5 / "cifar-10-python.tar.gz").write_bytes(EVIL)
    (shared / "index").mkdir()
    (shared / "index" / "torchvision-CIFAR10.json").write_text(
        json.dumps([{"rel": "cifar-10-python.tar.gz", "md5": EVIL_MD5}]), encoding="utf-8"
    )
    sandbox = PrepSandbox({"0/cifar-10-python.tar.gz": ARCHIVE}, manifest())
    tracer = Tracer("t")
    prepare_data(sandbox, "img", [CIFAR], tmp_path / "run", tracer, "r", shared=shared)
    assert sandbox.calls[0][0] is True  # кэш не принят — качаем заново
    assert not any(e["event"] == "data_cache_hit" for e in tracer.events)
    copied = tmp_path / "run" / "data" / "0" / "cifar-10-python.tar.gz"
    assert copied.read_bytes() == ARCHIVE
    index = json.loads((shared / "index" / "torchvision-CIFAR10.json").read_text("utf-8"))
    assert index == [{"rel": "cifar-10-python.tar.gz", "md5": MD5}]


def test_trusted_table_covers_supported_datasets() -> None:
    assert set(TRUSTED_TORCHVISION_MD5) == set(TORCHVISION_DATASETS)
    assert all(
        len(files) == 4 for name, files in TRUSTED_TORCHVISION_MD5.items() if "MNIST" in name
    )
