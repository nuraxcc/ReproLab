"""Host-side wheel downloads driven by a pip resolution report (untrusted data).

The container resolves (`pip install --dry-run --report`, correct Linux markers, nothing is
built or installed); the host downloads — it is several times faster than downloads inside
Docker Desktop containers. Every report entry is validated before any request is made:
https only, allowlisted host (redirects included), wheel filename without path parts,
sha256 present. Downloads resume with HTTP Range and retry on stalls; the file must match
the report's sha256 (the caller additionally checks the index hash).
"""

import contextlib
import hashlib
import os
import re
import shutil
import stat
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO, Protocol

ALLOWED_HOSTS = frozenset(
    {"files.pythonhosted.org", "download.pytorch.org", "download-r2.pytorch.org"}
)
WHEEL_NAME_RE = re.compile(
    r"^[A-Za-z0-9_.]+-[A-Za-z0-9_.+!]+(?:-[0-9][A-Za-z0-9_.]*)?"
    r"-[A-Za-z0-9_.]+-[A-Za-z0-9_.]+-[A-Za-z0-9_.]+\.whl$"
)
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
SOCKET_TIMEOUT_S = 120.0
MAX_TRIES = 30
CHUNK = 1 << 20
PROGRESS_EVERY_S = 30.0
MAX_WHEEL_BYTES = 4 * 1024**3  # крупнейшие CUDA-колёса ~2.5 ГБ
_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0)


@dataclass(frozen=True)
class PlannedWheel:
    url: str
    filename: str
    sha256: str
    name: str


def parse_report(report: Any) -> tuple[list[PlannedWheel], list[str]]:
    """Wheels to fetch from a pip `--report` JSON; (accepted, rejection notes)."""
    accepted: list[PlannedWheel] = []
    rejected: list[str] = []
    items = report.get("install") if isinstance(report, dict) else None
    for item in items if isinstance(items, list) else []:
        info = item.get("download_info") if isinstance(item, dict) else None
        url = info.get("url") if isinstance(info, dict) else None
        archive = info.get("archive_info") if isinstance(info, dict) else None
        meta = item.get("metadata") if isinstance(item, dict) else None
        name = meta.get("name") if isinstance(meta, dict) else None
        if not isinstance(url, str):
            rejected.append("report entry without url")
            continue
        sha = _report_sha256(archive)
        reason = check_url(url)
        filename = urllib.parse.unquote(urllib.parse.urlsplit(url).path.rsplit("/", 1)[-1])
        if reason is None and not WHEEL_NAME_RE.fullmatch(filename):
            reason = "not a wheel filename"
        if reason is None and sha is None:
            reason = "no sha256 in report"
        if reason is not None:
            rejected.append(f"{url[:120]}: {reason}")
            continue
        assert sha is not None
        accepted.append(PlannedWheel(url, filename, sha, str(name or filename.split("-")[0])))
    return accepted, rejected


_PIN_NAME_RE = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?$")
_PIN_VERSION_RE = re.compile(r"^[0-9][A-Za-z0-9.+!_]*$")


def pin_line(name: str, version: str) -> str | None:
    """`name==version` for a constraints file, or None if either part is not plain."""
    if _PIN_NAME_RE.fullmatch(name) and _PIN_VERSION_RE.fullmatch(version):
        return f"{name}=={version}"
    return None


def lock_pins(text: str) -> list[str]:
    """Plain `name==version` lines of an untrusted `pip freeze` output; anything else dropped.

    Options (`--index-url`), URLs (`pkg @ git+...`), editables and comments never pass.
    """
    pins: list[str] = []
    for raw in text.splitlines():
        name, sep, version = raw.strip().partition("==")
        line = pin_line(name, version) if sep else None
        if line is not None:
            pins.append(line)
    return pins


def report_pins(report: Any) -> list[str]:
    """`name==version` of every package pip chose (wheels and sdists) from a `--report` JSON.

    The report is untrusted: only plain names and versions become lines (no options, no URLs).
    """
    pins: list[str] = []
    items = report.get("install") if isinstance(report, dict) else None
    for item in items if isinstance(items, list) else []:
        meta = item.get("metadata") if isinstance(item, dict) else None
        name = meta.get("name") if isinstance(meta, dict) else None
        version = meta.get("version") if isinstance(meta, dict) else None
        if isinstance(name, str) and isinstance(version, str):
            line = pin_line(name, version)
            if line is not None:
                pins.append(line)
    return sorted(set(pins))


def _report_sha256(archive: Any) -> str | None:
    if not isinstance(archive, dict):
        return None
    hashes = archive.get("hashes")
    sha = hashes.get("sha256") if isinstance(hashes, dict) else None
    if sha is None and isinstance(archive.get("hash"), str):
        algo, _, value = archive["hash"].partition("=")
        sha = value if algo == "sha256" else None
    return sha if isinstance(sha, str) and _SHA256_RE.fullmatch(sha) else None


def check_url(url: str) -> str | None:
    """None if the URL may be fetched; otherwise the reason it may not."""
    try:
        parts = urllib.parse.urlsplit(url)
        port = parts.port  # ValueError на мусорном порте
    except ValueError:
        return "malformed url"
    if parts.scheme != "https":
        return "not https"
    if parts.hostname not in ALLOWED_HOSTS or parts.username or parts.password or port:
        return f"host not allowed: {parts.hostname}"
    if ".." in urllib.parse.unquote(parts.path).split("/"):
        return "path traversal"
    return None


class Response(Protocol):
    status: int
    headers: Any

    def read(self, amt: int = ..., /) -> bytes: ...

    def close(self) -> None: ...


Opener = Callable[[urllib.request.Request, float], Response]


class _AllowlistRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(
        self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str
    ) -> urllib.request.Request | None:
        reason = check_url(newurl)
        if reason is not None:
            raise urllib.error.URLError(f"redirect refused ({reason}): {newurl[:120]}")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


_OPENER = urllib.request.build_opener(_AllowlistRedirect)


def default_opener(request: urllib.request.Request, timeout: float) -> Response:
    response: Response = _OPENER.open(request, timeout=timeout)
    return response


def download(
    wheel: PlannedWheel,
    dest_dir: Path,
    *,
    opener: Opener = default_opener,
    on_bytes: Callable[[int], None] | None = None,
    max_tries: int = MAX_TRIES,
    sleep: Callable[[float], None] = time.sleep,
) -> Path:
    """Download with resume; returns the verified file in `dest_dir`. Raises on failure."""
    final = dest_dir / wheel.filename
    part = dest_dir / f"{wheel.filename}.part"
    last_error: Exception | None = None
    for attempt in range(1, max_tries + 1):
        have = _part_size(part)
        headers = {"User-Agent": "reprolab"}
        if have:
            headers["Range"] = f"bytes={have}-"
        request = urllib.request.Request(wheel.url, headers=headers)
        try:
            response = opener(request, SOCKET_TIMEOUT_S)
            try:
                resumed = bool(have) and response.status == 206
                length = response.headers.get("Content-Length") if response.headers else None
                start = have if resumed else 0
                total = start + int(length) if length and length.isdigit() else None
                if total is not None and total > MAX_WHEEL_BYTES:
                    raise _TooLarge(f"{wheel.filename}: {total} bytes > size cap")
                with _open_part(part, append=resumed) as out:
                    _copy(response, out, on_bytes, limit=MAX_WHEEL_BYTES - start)
            finally:
                response.close()
            if total is None or part.stat().st_size >= total:
                break
            last_error = OSError("connection closed early")  # докачаем со следующей попытки
        except _TooLarge as exc:
            with contextlib.suppress(OSError):
                part.unlink()
            raise RuntimeError(str(exc)) from None
        except urllib.error.HTTPError as exc:
            last_error = exc
            if exc.code == 416:  # Range за концом файла: начинаем заново
                with contextlib.suppress(OSError):
                    part.unlink()
            elif exc.code < 500 and exc.code != 429:
                raise
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_error = exc
        sleep(min(60.0, 2.0 * attempt))
    else:
        raise RuntimeError(f"download failed after {max_tries} tries: {last_error}")
    if _sha256(part) != wheel.sha256:
        with contextlib.suppress(OSError):
            part.unlink()
        raise RuntimeError(f"sha256 mismatch for {wheel.filename}")
    os.replace(part, final)
    return final


class _TooLarge(Exception):
    pass


def _part_size(part: Path) -> int:
    """Size of a partial download; a symlink or non-file in its place is removed (not followed)."""
    try:
        info = os.lstat(part)
    except FileNotFoundError:
        return 0
    if stat.S_ISREG(info.st_mode):
        return info.st_size
    # симлинк/каталог на месте .part: не идём по нему, удаляем и начинаем заново
    if stat.S_ISDIR(info.st_mode):
        shutil.rmtree(part)  # lstat: настоящий каталог, не ссылка
    else:
        part.unlink()
    return 0


def _open_part(part: Path, *, append: bool) -> BinaryIO:
    # O_NOFOLLOW: подложенный симлинк не даёт дописать в чужой файл хоста
    flags = os.O_WRONLY | os.O_CREAT | _NOFOLLOW | (os.O_APPEND if append else os.O_TRUNC)
    fd = os.open(part, flags, 0o600)
    if not stat.S_ISREG(os.fstat(fd).st_mode):
        os.close(fd)
        raise OSError(f"not a regular file: {part.name}")
    return os.fdopen(fd, "ab" if append else "wb")


def _copy(
    response: Response,
    out: BinaryIO,
    on_bytes: Callable[[int], None] | None,
    *,
    limit: int = MAX_WHEEL_BYTES,
) -> None:
    written = 0
    while True:
        chunk = response.read(CHUNK)
        if not chunk:
            return
        written += len(chunk)
        if written > limit:
            raise _TooLarge(f"download exceeds the size cap ({MAX_WHEEL_BYTES} bytes)")
        out.write(chunk)
        if on_bytes is not None:
            on_bytes(len(chunk))


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(CHUNK), b""):
            h.update(chunk)
    return h.hexdigest()
