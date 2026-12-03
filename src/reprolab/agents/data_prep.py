"""Data preparation (contract v2.1): datasets are downloaded by OUR script, never by authors' code.

Many repositories download their dataset at run time (`torchvision.datasets.CIFAR10(...,
download=True)`), but experiments run without network. Declared `data:` items (RunInput or the
benchmark entry) are fetched before the smoke run:

1. a separate "prep" container from the built env image runs `python -I` with the script below
   (cwd `/`, isolated mode: nothing from the repository is importable) WITH network, writing into
   the bind-mounted `<workspace>/<run_id>/data-cache/data/<n>/`;
2. the experiment container gets the same directory at `/workspace/out` and the wrapper copies
   each item into `/workspace/repo/<root>` before starting the command. The copy lives in the
   disposable repository copy inside the container, so code that writes next to its data
   (e.g. airbench's `train.pt` cache) works and the host cache stays as prepared.

The sandbox exposes a single bind mount, so a read-only mount of the cache is not possible
without changing sandbox code; the copy is the "writable overlay" variant.
"""

import hashlib
import json
import os
import re
import shlex
import shutil
import stat
import tempfile
import time
from collections.abc import Sequence
from pathlib import Path, PurePosixPath
from typing import Any, BinaryIO
from urllib.parse import urlsplit

from pydantic import ValidationError

from reprolab.sandbox import Sandbox
from reprolab.sandbox.base import tail
from reprolab.state import DataItem, RunState
from reprolab.tracing import Tracer

CONTAINER_DATA = "/workspace/out/data"
# медленный канал: CIFAR-10 (170 МБ) при ~100 КБ/с качается ~30 мин
PREP_TIMEOUT_S = 3600.0

# Совместим с Python 3.7 (старые образы): без walrus, без tarfile filter.
PREP_SCRIPT = r"""
import hashlib, json, os, shutil, sys, tarfile, time, urllib.request, zipfile
from urllib.parse import urlsplit

OUT = "/workspace/out/data"
UA = {"User-Agent": "reprolab-data-prep"}
# проверенные файлы этого запуска: хост кладёт их в общий кэш (ключ — ожидаемая контрольная сумма)
RECORDED = []


def record(path, md5, sha256):
    if md5 or sha256:
        RECORDED.append({"rel": os.path.relpath(path, OUT).replace(os.sep, "/"),
                         "md5": md5, "sha256": sha256})


def file_digest(path, algo):
    h = hashlib.new(algo)
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url, path, md5=None, sha256=None, attempts=8, timeout=60):
    # Докачка через Range: на медленном канале соединение рвётся, а urllib/torchvision молча
    # оставляют обрезанный файл ("File not found or corrupted"). Длину и хэш проверяем сами.
    def valid(p):
        if md5 and file_digest(p, "md5") != md5:
            return False
        if sha256 and file_digest(p, "sha256") != sha256:
            return False
        return True

    if os.path.isfile(path) and (md5 or sha256) and valid(path):
        record(path, md5, sha256)  # уже есть (например, из общего кэша) — без загрузки
        return
    part = path + ".part"
    last = None
    for attempt in range(attempts):
        have = os.path.getsize(part) if os.path.isfile(part) else 0
        headers = dict(UA)
        if have:
            headers["Range"] = "bytes=%d-" % have
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                status = getattr(resp, "status", 200)
                if have and status != 206:
                    have = 0  # сервер не умеет Range — качаем заново
                length = resp.headers.get("Content-Length")
                expected = have + int(length) if length else None
                with open(part, "ab" if have else "wb") as f:
                    while True:
                        chunk = resp.read(1 << 20)
                        if not chunk:
                            break
                        f.write(chunk)
            size = os.path.getsize(part)
            if expected is not None and size < expected:
                raise IOError("connection closed early: %d of %d bytes" % (size, expected))
            if not valid(part):
                os.remove(part)
                raise IOError("checksum mismatch, downloading again")
            os.replace(part, path)
            record(path, md5, sha256)
            return
        except Exception as exc:
            if getattr(exc, "code", None) == 416 and os.path.isfile(part) and valid(part):
                os.replace(part, path)
                record(path, md5, sha256)
                return
            last = exc
            print("download attempt %d/%d failed: %s" % (attempt + 1, attempts, exc),
                  file=sys.stderr, flush=True)
            time.sleep(min(30, 2 ** attempt))
    raise RuntimeError("download of %s failed after %d attempts: %s" % (url, attempts, last))


def prefetch_torchvision(cls, root):
    # Заранее кладём архивы туда, где их ищет torchvision, с докачкой и проверкой md5;
    # потом cls(download=True) видит целый файл и только распаковывает.
    url = getattr(cls, "url", None)
    filename = getattr(cls, "filename", None)
    md5 = getattr(cls, "tgz_md5", None)
    if url and filename:  # CIFAR10 / CIFAR100
        download(url, os.path.join(root, filename), md5=md5)
        return
    resources, mirrors = getattr(cls, "resources", None), getattr(cls, "mirrors", None)
    if not resources:
        return
    raw = os.path.join(root, cls.__name__, "raw")  # MNIST.raw_folder
    if not os.path.isdir(raw):
        os.makedirs(raw)
    for name, md5 in resources:
        candidates = [name] if "://" in name else [m + name for m in (mirrors or [])]
        target = os.path.join(raw, os.path.basename(urlsplit(candidates[0]).path))
        errors = []
        for candidate in candidates:
            try:
                download(candidate, target, md5=md5)
                break
            except Exception as exc:
                errors.append(str(exc))
        else:
            raise RuntimeError("; ".join(errors))


def inside(base, name):
    target = os.path.realpath(os.path.join(base, name))
    return target == os.path.realpath(base) or target.startswith(os.path.realpath(base) + os.sep)


def extract(archive, dest, kind):
    if kind == "zip":
        with zipfile.ZipFile(archive) as zf:
            for name in zf.namelist():
                if not inside(dest, name):
                    raise RuntimeError("unsafe path in archive: %r" % name)
            zf.extractall(dest)
    else:
        with tarfile.open(archive, "r:gz") as tf:
            members = tf.getmembers()
            for m in members:
                if not (m.isfile() or m.isdir()) or not inside(dest, m.name):
                    raise RuntimeError("unsafe member in archive: %r" % m.name)
            tf.extractall(dest, members=members)


def url_target(index, item):
    # архив под распаковку лежит рядом (<n>.dl/), чтобы его можно было закэшировать
    name = os.path.basename(urlsplit(item["url"]).path) or "download"
    folder = str(index) + (".dl" if item.get("extract", "none") != "none" else "")
    return os.path.join(OUT, folder, name)


def fetch(index, item, dest):
    path = url_target(index, item)
    if not os.path.isdir(os.path.dirname(path)):
        os.makedirs(os.path.dirname(path))
    download(item["url"], path, sha256=item.get("sha256"))
    if item.get("extract", "none") != "none":
        extract(path, dest, item["extract"])


def main(items):
    for index, item in enumerate(items):
        dest = os.path.join(OUT, str(index))
        if not os.path.isdir(dest):
            os.makedirs(dest)
        if item["kind"] == "torchvision":
            import torchvision.datasets

            cls = getattr(torchvision.datasets, item["name"])
            prefetch_torchvision(cls, dest)
            splits = {"train": [True], "test": [False], "both": [True, False]}[item["split"]]
            for train in splits:
                cls(root=dest, train=train, download=True)
        else:
            fetch(index, item, dest)
        print(json.dumps({"prepared": index, "kind": item["kind"]}), flush=True)
    with open(os.path.join(OUT, "manifest.json"), "w") as f:
        json.dump(RECORDED, f)


if __name__ == "__main__":
    main(json.loads(sys.argv[1]))
"""


class DataPrepError(RuntimeError):
    pass


def data_items(
    state: RunState, benchmark: dict[str, Any] | None
) -> tuple[list[DataItem], list[str]]:
    """User items, else the benchmark entry's `data:` list (invalid entries skipped with a note)."""
    if state.input.data:
        return list(state.input.data), []
    raw = benchmark.get("data") if benchmark else None
    if not isinstance(raw, list):
        return [], []
    items: list[DataItem] = []
    notes: list[str] = []
    for entry in raw:
        try:
            items.append(DataItem.model_validate(entry))
        except ValidationError as exc:
            notes.append(f"benchmark data entry skipped: {exc.errors()[0].get('msg', exc)}")
    return items, notes


def target_dir(item: DataItem) -> str:
    """Where the item ends up inside the repository copy (relative to the repo root)."""
    return item.root if item.kind == "torchvision" else (item.dest or "data")


def copy_in_commands(items: Sequence[DataItem]) -> list[str]:
    """Shell fragments (run from the repo root) that copy prepared data into the repo copy."""
    commands = []
    for index, item in enumerate(items):
        target = shlex.quote(target_dir(item))
        source = shlex.quote(f"{CONTAINER_DATA}/{index}/.")
        commands.append(f"mkdir -p {target} && cp -R {source} {target}/")
    return commands


def prep_command(items: Sequence[DataItem]) -> list[str]:
    spec = json.dumps([item.model_dump() for item in items])
    # cd / и -I: из репозитория авторов ничего не импортируется, пока есть сеть
    return ["sh", "-c", 'cd / && exec python -I -c "$1" "$2"', "sh", PREP_SCRIPT, spec]


def _collapse_progress(text: str) -> str:
    """Keep only the last CR-segment of each line: progress bars would hide the real error."""
    return "\n".join(line.rsplit("\r", 1)[-1] for line in text.split("\n"))


def tree_bytes(root: Path) -> int:
    """Total size of regular files under root, without following symlinks."""
    total = 0
    for dirpath, _dirs, files in os.walk(root, followlinks=False):
        for name in files:
            try:
                st = os.lstat(os.path.join(dirpath, name))
            except OSError:
                continue
            if stat.S_ISREG(st.st_mode):
                total += st.st_size
    return total


def prepare_data(
    sandbox: Sandbox,
    image: str,
    items: Sequence[DataItem],
    cache_dir: Path,
    tracer: Tracer,
    agent: str,
    timeout_s: float = PREP_TIMEOUT_S,
    shared: Path | None = None,
) -> None:
    """Run the prep container; raises DataPrepError (after a `data_prepare_failed` event)."""
    described = [item.model_dump(exclude_none=True) for item in items]
    tracer.emit(agent, "data_prepare_started", items=described)
    (cache_dir / "data").mkdir(parents=True, exist_ok=True)
    for path in (cache_dir, cache_dir / "data"):
        path.chmod(0o777)  # uid контейнера может не совпадать с uid хоста
    started = time.monotonic()
    all_hit = shared is not None and restore_from_shared(items, cache_dir, shared, tracer, agent)
    # всё нашлось в общем кэше — распаковка torchvision идёт без сети
    result = sandbox.exec(
        image, prep_command(items), timeout=timeout_s, network=not all_hit, out_dir=cache_dir
    )
    duration = round(time.monotonic() - started, 2)
    if result.exit_code != 0 or result.timed_out:
        reason = "timed out" if result.timed_out else f"exit code {result.exit_code}"
        tracer.emit(
            agent,
            "data_prepare_failed",
            error=f"data preparation failed: {reason}",
            duration_s=duration,
            stderr_tail=tail(_collapse_progress(result.stderr_tail), 2000),
        )
        lines = [ln for ln in _collapse_progress(result.stderr_tail).splitlines() if ln.strip()]
        raise DataPrepError(f"data preparation failed ({reason}): {lines[-1] if lines else ''}")
    if shared is not None and not all_hit:
        store_in_shared(items, cache_dir, shared, tracer, agent)
    tracer.emit(
        agent,
        "data_prepared",
        items=described,
        bytes=tree_bytes(cache_dir / "data"),
        duration_s=duration,
        network=not all_hit,
    )


# --- shared dataset cache (host side) ---------------------------------------------------------
#
# `<workspace>/../data-cache/<checksum>/<filename>`: content-addressed by the EXPECTED checksum
# (torchvision md5, declared sha256 of `url` items). Only the host writes it, after hashing the
# file itself; it is never mounted into any container. `url` items without a declared checksum
# are not shared. `index/torchvision-<Name>.json` lists the files a torchvision dataset needs.
#
# The prep container runs the repository's (attacker-chosen) dependencies with network, so the
# md5 it reports in manifest.json is NOT trusted: torchvision files are cached only if they match
# the constant table below (and the index is re-checked against it on read).

_HEX = {"md5": re.compile(r"^[0-9a-f]{32}$"), "sha256": re.compile(r"^[0-9a-f]{64}$")}

# Доверенные md5 из исходников torchvision (path внутри каталога элемента -> md5):
# https://github.com/pytorch/vision/blob/a095de183d3811d79ed0db2715e7a1c3162fa19d/torchvision/datasets/cifar.py
#   (CIFAR10.tgz_md5, CIFAR100.tgz_md5)
# https://github.com/pytorch/vision/blob/4e0198c36f445ac77e950fb027513bb4bfbc9c15/torchvision/datasets/mnist.py
#   (MNIST.resources, FashionMNIST.resources; файлы лежат в <root>/<Name>/raw/)
TRUSTED_TORCHVISION_MD5: dict[str, dict[str, str]] = {
    "CIFAR10": {"cifar-10-python.tar.gz": "c58f30108f718f92721af3b95e74349a"},
    "CIFAR100": {"cifar-100-python.tar.gz": "eb9058c3a382ffc7106e4002c42a8d85"},
    "MNIST": {
        "MNIST/raw/train-images-idx3-ubyte.gz": "f68b3c2dcbeaaa9fbdd348bbdeb94873",
        "MNIST/raw/train-labels-idx1-ubyte.gz": "d53e105ee54ea40749a09fcbcd1e9432",
        "MNIST/raw/t10k-images-idx3-ubyte.gz": "9fb629c4189551a2d022fa330f9573f3",
        "MNIST/raw/t10k-labels-idx1-ubyte.gz": "ec29112dd5afa0611ce80d1b7f02629c",
    },
    "FashionMNIST": {
        "FashionMNIST/raw/train-images-idx3-ubyte.gz": "8d4fb7e6c68d591d4c3dfef9ec88bf0d",
        "FashionMNIST/raw/train-labels-idx1-ubyte.gz": "25c81989df183df01b3e8a0aad5dffbe",
        "FashionMNIST/raw/t10k-images-idx3-ubyte.gz": "bef4ecab320f06d8554ea6380940ec79",
        "FashionMNIST/raw/t10k-labels-idx1-ubyte.gz": "bb300cfdad3c16e7a12a480ee83cd310",
    },
}
_MANIFEST_MAX_BYTES = 1_000_000


def shared_cache_dir(workspace: Path) -> Path:
    return workspace.resolve().parent / "data-cache"


def _hash_stream(f: BinaryIO, algo: str, sink: BinaryIO | None = None) -> str:
    h = hashlib.new(algo)
    for chunk in iter(lambda: f.read(1 << 20), b""):
        h.update(chunk)
        if sink is not None:
            sink.write(chunk)
    return h.hexdigest()


def _hash_path(path: Path, algo: str) -> str | None:
    if path.is_symlink() or not path.is_file():
        return None
    with path.open("rb") as f:
        return _hash_stream(f, algo)


def _safe_rel(rel: Any) -> PurePosixPath | None:
    if not isinstance(rel, str) or not rel or "\\" in rel or "\x00" in rel:
        return None
    path = PurePosixPath(rel)
    if path.is_absolute() or any(part in ("", ".", "..") for part in path.parts):
        return None
    return path


def trusted_md5(item: DataItem, inner: PurePosixPath) -> str | None:
    """Trusted md5 of a torchvision file (path inside the item folder); None if not in the table."""
    return TRUSTED_TORCHVISION_MD5.get(item.name or "", {}).get(str(inner))


def _index_path(shared: Path, item: DataItem) -> Path:
    return shared / "index" / f"torchvision-{item.name}.json"


def _url_rel(index: int, item: DataItem) -> PurePosixPath:
    """Where the prep script downloads a `url` item (same rule as `url_target` in the script)."""
    name = PurePosixPath(urlsplit(item.url or "").path).name or "download"
    folder = f"{index}.dl" if item.extract != "none" else str(index)
    return PurePosixPath(folder) / name


def _wanted(
    index: int, item: DataItem, shared: Path
) -> list[tuple[PurePosixPath, str, str]] | None:
    """Files (rel to data/, algo, digest) that satisfy this item from the cache; None if unknown."""
    if item.kind == "url":
        return [(_url_rel(index, item), "sha256", item.sha256)] if item.sha256 else None
    try:
        entries = json.loads(_index_path(shared, item).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    wanted = []
    for entry in entries if isinstance(entries, list) else []:
        rel = _safe_rel(entry.get("rel")) if isinstance(entry, dict) else None
        md5 = entry.get("md5") if isinstance(entry, dict) else None
        if rel is None or not isinstance(md5, str) or trusted_md5(item, rel) != md5:
            return None  # индекс не совпадает с доверенной таблицей — не используем
        wanted.append((PurePosixPath(str(index)) / rel, "md5", md5))
    return wanted or None


def restore_from_shared(
    items: Sequence[DataItem], cache_dir: Path, shared: Path, tracer: Tracer, agent: str
) -> bool:
    """Copy verified cached files into the per-run cache; True if every item was satisfied."""
    data = cache_dir / "data"
    all_hit = True
    for index, item in enumerate(items):
        wanted = _wanted(index, item, shared)
        if wanted is None:
            all_hit = False
            continue
        sources = []
        for rel, algo, digest in wanted:
            source = shared / digest / rel.name
            if _hash_path(source, algo) != digest:
                break
            sources.append((rel, source))
        else:
            total = 0
            for rel, source in sources:
                target = data.joinpath(*rel.parts)
                for parent in reversed(target.relative_to(data).parents):
                    folder = data / parent
                    folder.mkdir(exist_ok=True)
                    folder.chmod(0o777)
                shutil.copyfile(source, target)
                total += target.stat().st_size
            tracer.emit(
                agent,
                "data_cache_hit",
                name=item.name or PurePosixPath(urlsplit(item.url or "").path).name,
                bytes=total,
                item=index,
            )
            continue
        all_hit = False
    return all_hit


def store_in_shared(
    items: Sequence[DataItem], cache_dir: Path, shared: Path, tracer: Tracer, agent: str
) -> None:
    """Move files the prep script verified into the shared cache, re-hashing them on the host."""
    from reprolab.agents.experiment_runner import open_container_file  # без цикла импортов

    data = cache_dir / "data"
    manifest_file = open_container_file(data / "manifest.json")
    if manifest_file is None:
        return
    with manifest_file:
        raw = manifest_file.read(_MANIFEST_MAX_BYTES + 1)
    try:
        entries = json.loads(raw) if len(raw) <= _MANIFEST_MAX_BYTES else []
    except ValueError:
        return
    data_root = data.resolve()
    stored, stored_bytes = 0, 0
    per_item: dict[int, list[dict[str, str]]] = {}
    for entry in entries if isinstance(entries, list) else []:
        if not isinstance(entry, dict):
            continue
        rel = _safe_rel(entry.get("rel"))
        if rel is None or len(rel.parts) < 2:
            continue
        head = rel.parts[0].removesuffix(".dl")
        if not head.isdigit() or int(head) >= len(items):
            continue
        index = int(head)
        item = items[index]
        if item.kind == "torchvision":
            # md5 из manifest.json пишет недоверенный контейнер: берём только из таблицы
            algo, digest = "md5", trusted_md5(item, PurePosixPath(*rel.parts[1:]))
            if digest is None or entry.get("md5") != digest:
                continue
        elif item.sha256 and entry.get("sha256") == item.sha256:
            algo, digest = "sha256", item.sha256  # только заявленная пользователем сумма
        else:
            continue
        if not isinstance(digest, str) or not _HEX[algo].match(digest):
            continue
        source = data.joinpath(*rel.parts)
        try:
            if not source.resolve().is_relative_to(data_root):
                continue
        except OSError:
            continue
        f = open_container_file(source)
        if f is None:
            continue
        folder = shared / digest
        folder.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(dir=folder, prefix=".tmp-")
        tmp = Path(tmp_name)
        try:
            with f, os.fdopen(fd, "wb") as sink:
                actual = _hash_stream(f, algo, sink)
            if actual != digest:
                continue
            os.replace(tmp, folder / rel.name)
            stored += 1
            stored_bytes += (folder / rel.name).stat().st_size
            if item.kind == "torchvision":
                inner = PurePosixPath(*rel.parts[1:])
                per_item.setdefault(index, []).append({"rel": str(inner), "md5": digest})
        finally:
            tmp.unlink(missing_ok=True)
    for index, files in per_item.items():
        index_path = _index_path(shared, items[index])
        index_path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(dir=index_path.parent, prefix=".tmp-")
        with os.fdopen(fd, "w", encoding="utf-8") as out:
            json.dump(files, out)
        os.replace(tmp_name, index_path)
    if stored:
        tracer.emit(agent, "data_cache_stored", files=stored, bytes=stored_bytes)
