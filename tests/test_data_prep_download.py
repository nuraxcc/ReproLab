"""Regression for run-3d6dcbb7: CIFAR-10 download cut at ~96% -> "File not found or corrupted".

The prep script now downloads archives itself (Range resume, length + checksum check) before
torchvision sees them. Tests exec the script source (as the container would) against a local
HTTP server that drops the connection halfway through the first response.
"""

import hashlib
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from reprolab.agents.data_prep import PREP_SCRIPT


def flaky_server(payload: bytes, *, support_range: bool = True) -> tuple[Any, dict[str, int]]:
    """First response promises the full length but closes halfway."""
    state = {"requests": 0}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args: object) -> None:
            pass

        def do_GET(self) -> None:
            state["requests"] += 1
            start = 0
            header = self.headers.get("Range")
            if header and support_range:
                start = int(header.split("=")[1].rstrip("-"))
                self.send_response(206)
            else:
                self.send_response(200)
            body = payload[start:]
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            if state["requests"] == 1:
                self.wfile.write(body[: len(body) // 2])  # обрыв, как в run-3d6dcbb7
                self.close_connection = True
                return
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, state


def prep_namespace(out: Path | None = None) -> dict[str, Any]:
    namespace: dict[str, Any] = {"__name__": "reprolab_prep_test"}
    exec(compile(PREP_SCRIPT, "prep", "exec"), namespace)
    if out is not None:
        # скрипт рассчитан на контейнер (/workspace/out/data); на хосте relpath между дисками
        # Windows (C: / D:) падает, поэтому корень — каталог теста
        namespace["OUT"] = str(out)

    class NoSleep:
        @staticmethod
        def sleep(_seconds: float) -> None:
            pass

    namespace["time"] = NoSleep
    return namespace


@pytest.mark.parametrize("support_range", [True, False])
def test_download_survives_truncated_transfer(tmp_path: Path, support_range: bool) -> None:
    payload = bytes(range(256)) * 800
    server, state = flaky_server(payload, support_range=support_range)
    try:
        target = tmp_path / "cifar-10-python.tar.gz"
        url = f"http://127.0.0.1:{server.server_port}/cifar-10-python.tar.gz"
        md5 = hashlib.md5(payload).hexdigest()
        prep_namespace(tmp_path)["download"](url, str(target), md5=md5, timeout=5)
    finally:
        server.shutdown()
    assert target.read_bytes() == payload
    assert state["requests"] == 2
    assert not (tmp_path / "cifar-10-python.tar.gz.part").exists()


def test_download_gives_up_with_clear_error(tmp_path: Path) -> None:
    server, _ = flaky_server(b"x" * 1000)
    try:
        url = f"http://127.0.0.1:{server.server_port}/f"
        with pytest.raises(RuntimeError, match="failed after 2 attempts"):
            prep_namespace()["download"](url, str(tmp_path / "f"), md5="0" * 32, attempts=2)
    finally:
        server.shutdown()


def test_prefetch_puts_archives_where_torchvision_looks(tmp_path: Path) -> None:
    namespace = prep_namespace()
    calls: list[tuple[str, str, str | None]] = []
    namespace["download"] = lambda url, path, md5=None, **_k: calls.append((url, path, md5))

    class CIFAR10:
        url = "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"
        filename = "cifar-10-python.tar.gz"
        tgz_md5 = "c58f30108f718f92721af3b95e74349a"

    class MNIST:
        mirrors = ["https://a.example/", "https://b.example/"]
        resources = [("train-images-idx3-ubyte.gz", "f68b3c2dcbeaaa9fbdd348bbdeb94873")]

    namespace["prefetch_torchvision"](CIFAR10, str(tmp_path))
    namespace["prefetch_torchvision"](MNIST, str(tmp_path))
    assert calls[0] == (CIFAR10.url, str(tmp_path / CIFAR10.filename), CIFAR10.tgz_md5)
    assert calls[1][0] == "https://a.example/train-images-idx3-ubyte.gz"
    assert calls[1][1] == str(tmp_path / "MNIST" / "raw" / "train-images-idx3-ubyte.gz")


def test_script_stays_python37_compatible() -> None:
    # без walrus/match и f-строк с `=`: образ может быть на Python 3.7
    assert ":=" not in PREP_SCRIPT and "match " not in PREP_SCRIPT
    assert 'f"' not in PREP_SCRIPT and "f'" not in PREP_SCRIPT
