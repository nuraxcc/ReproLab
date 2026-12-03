"""Local live server: start pipeline runs from a browser UI and watch their traces in real time.

Stdlib only (`http.server.ThreadingHTTPServer`). Intended for 127.0.0.1. Defences:
- every request's `Host` must be in the allowed-host list (loopback + `--allowed-host`), also
  with `allow_remote` — DNS rebinding;
- POSTs with a foreign `Origin` are refused; allowed Origins are derived from the allowed-host
  list only, never from the request — drive-by CSRF;
- POSTs need the per-launch token in the `X-ReproLab-Token` header (unless disabled);
- HTML is served with a strict CSP and `X-Frame-Options: DENY`.

API (consumed by `demo/live.html`):
  GET  /                          -> demo/live.html
  GET  /static/<file>             -> files from demo/ (.html/.js/.css/.json/.svg/.png)
  GET  /api/health                -> {"ok", "docker", "busy", "queue_length", "version"}
  GET  /api/benchmarks            -> [{"id", "repo", "paper_title", "arxiv", "role"}]
  GET  /api/runs                  -> [{"run_id", "repo_url", "started_at", "finished",
                                       "level", "score", "failed_stage", "mode", "attempts",
                                       "author_fixes", "claims_passed", "claims_total"
                                       [, "compare_with"]}], newest first
  GET  /api/queue                 -> [{"run_id", "repo_url", "mode", "position", "status"}]
  GET  /api/runs/<run_id>/trace   -> [trace record, ...]
  GET  /api/runs/<run_id>/events  -> SSE: `event: trace` per record, `event: end` after finish
  GET  /api/runs/<run_id>/report  -> self-contained HTML report (strict CSP)
  POST /api/runs                  -> 202 {"run_id", "position"} | 400 | 403 | 429 queue full
  POST /api/compare               -> 202 {"naive_run_id", "repair_run_id"} | 400 | 403 | 429

Runs execute one at a time (FIFO, one worker thread). `position` = number of runs ahead
(0 = running or starting now).
"""

import contextlib
import hmac
import inspect
import ipaddress
import json
import re
import socket
import sys
import threading
import time
from collections import deque
from collections.abc import Callable, Sequence
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Literal
from urllib.parse import unquote, urlsplit

from pydantic import ValidationError

from reprolab import __version__
from reprolab.report import AUTHOR_FIX_MARK, REPORT_HTML, render_run_dir, write_report
from reprolab.resources import REPO_ROOT, data_path
from reprolab.state import RunInput, RunState
from reprolab.tracing import Tracer, dumps_strict

PipelineRunner = Callable[[RunState, Tracer], RunState]
DockerCheck = Callable[[], bool]

# корень исходников (для тестов и запуска из checkout); данные ищем через data_path()
PROJECT_ROOT = REPO_ROOT
RUN_ID_RE = re.compile(r"^run-[0-9a-f]{8}$")
ARXIV_RE = re.compile(r"^(\d{4}\.\d{4,5}|[a-z][a-z.-]*/\d{7})(v\d+)?$", re.IGNORECASE)
ALLOWED_REPO_HOSTS = frozenset({"github.com", "gitlab.com", "huggingface.co"})
MAX_URL_LEN = 300
# 20 claims с паттернами и описаниями не влезают в 10 КБ
MAX_BODY_BYTES = 64_000
MAX_QUEUED = 10
DOCKER_CACHE_S = 10.0
COMPARE_FILE = "compare.json"
REPORT_CSP = "default-src 'none'; style-src 'unsafe-inline'"
Mode = Literal["repair", "naive"]
STATIC_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
}
_STATIC_SEGMENT_RE = re.compile(r"^[A-Za-z0-9_-][A-Za-z0-9_.-]*$")
_CLIENT_GONE = (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, TimeoutError)
TOKEN_HEADER = "X-ReproLab-Token"
_TOKEN_QS_RE = re.compile(r"token=[^&\s\"]+")
DEFAULT_ALLOWED_HOSTS = ("localhost", "127.0.0.1", "[::1]")
MAX_SSE_CLIENTS = 32
REQUEST_TIMEOUT_S = 30
HTML_CSP = (
    "default-src 'none'; script-src 'self' 'unsafe-inline'; "
    "style-src 'self' 'unsafe-inline'; "
    "connect-src 'self'; img-src 'self' data:; "
    "frame-ancestors 'none'; base-uri 'none'; form-action 'none'"
)
HTML_HEADERS = {"Content-Security-Policy": HTML_CSP, "X-Frame-Options": "DENY"}


class BadRequest(ValueError):
    """Client input rejected; the message is safe to return to the client."""


# --- pure helpers -------------------------------------------------------------------------


def parse_host(value: str) -> tuple[str, int | None]:
    """`name`, `name:port`, `[v6]:port` -> (lowercase hostname without brackets, port)."""
    value = value.strip()
    if not value or any(ch in value for ch in "/?#@\\ ") or any(ord(c) < 33 for c in value):
        raise ValueError(f"invalid host: {value!r}")
    parts = urlsplit(f"//{value}")
    hostname = parts.hostname or ""
    port = parts.port  # ValueError для нечислового/вне диапазона
    if not hostname:
        raise ValueError(f"invalid host: {value!r}")
    return hostname.lower(), port


def is_loopback_host(host: str) -> bool:
    name = host.strip("[]").lower()
    if name == "localhost":
        return True
    try:
        return ipaddress.ip_address(name).is_loopback
    except ValueError:
        return False


def validate_repo_url(value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise BadRequest("repo_url is required")
    url = value.strip()
    if len(url) > MAX_URL_LEN:
        raise BadRequest(f"repo_url is longer than {MAX_URL_LEN} characters")
    if any(ch.isspace() or ord(ch) < 32 for ch in url):
        raise BadRequest("repo_url must not contain whitespace or control characters")
    try:
        parts = urlsplit(url)
        port = parts.port
    except ValueError as exc:
        raise BadRequest("repo_url is not a valid URL") from exc
    if parts.scheme != "https":
        raise BadRequest("repo_url must use https")
    if "@" in parts.netloc or parts.username or parts.password:
        raise BadRequest("repo_url must not contain credentials")
    if port is not None:
        raise BadRequest("repo_url must not specify a port")
    if (parts.hostname or "") not in ALLOWED_REPO_HOSTS:
        raise BadRequest("repo_url host must be one of: " + ", ".join(sorted(ALLOWED_REPO_HOSTS)))
    if len([seg for seg in parts.path.split("/") if seg]) < 2:
        raise BadRequest("repo_url must point to a repository (https://<host>/<owner>/<repo>)")
    if parts.query or parts.fragment:
        raise BadRequest("repo_url must not contain a query or fragment")
    return url


def validate_arxiv_id(value: object) -> str | None:
    if value is None or value == "":
        return None
    if not isinstance(value, str) or len(value) > 40 or not ARXIV_RE.match(value.strip()):
        raise BadRequest("arxiv_id must look like 1512.03385 (optionally with vN)")
    return value.strip()


def _inline_field(text: str, key: str) -> str | None:
    match = re.search(rf'\b{key}:\s*"((?:[^"\\]|\\.)*)"', text)
    if match:
        return match.group(1).replace('\\"', '"')
    match = re.search(rf"\b{key}:\s*([^,}}]+)", text)
    return match.group(1).strip() if match else None


def _scalar(value: str) -> str:
    value = value.split(" #", 1)[0].strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
        value = value[1:-1]
    return value


def parse_benchmarks(text: str) -> list[dict[str, str | None]]:
    """Line-based parser for the known `selected:` structure of benchmarks/*.yaml (no pyyaml)."""
    entries: list[dict[str, str | None]] = []
    current: dict[str, str | None] | None = None
    in_selected = False
    for raw in text.splitlines():
        line = raw.rstrip()
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        if not line.startswith(" "):  # ключ верхнего уровня
            in_selected = line.startswith("selected:")
            current = None
            continue
        if not in_selected:
            continue
        stripped = line.strip()
        indent = len(line) - len(line.lstrip())
        if stripped.startswith("- id:") and indent <= 2:
            current = {
                "id": _scalar(stripped[len("- id:") :]),
                "repo": None,
                "paper_title": None,
                "arxiv": None,
                "role": None,
            }
            entries.append(current)
            continue
        if current is None or indent != 4:
            continue  # вложенные списки (claims и т.п.) не нужны
        key, _, value = stripped.partition(":")
        if key == "repo":
            current["repo"] = _scalar(value)
        elif key == "role":
            current["role"] = _scalar(value)
        elif key == "paper":
            current["paper_title"] = _inline_field(value, "title")
            current["arxiv"] = _inline_field(value, "arxiv")
    return entries


def parse_trace_lines(text: str) -> list[dict[str, Any]]:
    """Parse JSONL, skipping empty/corrupt lines and non-object values."""
    records: list[dict[str, Any]] = []
    for line in text.splitlines():
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(record, dict):
            records.append(record)
    return records


def read_trace(path: Path) -> list[dict[str, Any]]:
    try:
        return parse_trace_lines(path.read_text(encoding="utf-8", errors="replace"))
    except OSError:
        return []


def validate_run_body(body: dict[str, Any], *, mode: Mode | None = None) -> RunInput:
    """Build a RunInput from a POST body; raises BadRequest with a client-safe message."""
    repo_url = validate_repo_url(body.get("repo_url"))
    arxiv_id = validate_arxiv_id(body.get("arxiv_id"))
    if body.get("paper_path") not in (None, ""):
        # локальный путь на машине сервера — клиенту его задавать нельзя
        raise BadRequest("paper_path is not accepted over HTTP")
    fields = {k: v for k, v in body.items() if k in RunInput.model_fields}
    fields.update(repo_url=repo_url, arxiv_id=arxiv_id, paper_path=None)
    if mode is not None:
        if body.get("mode") is not None:
            raise BadRequest("mode must not be set for /api/compare")
        fields["mode"] = mode
    try:
        return RunInput.model_validate(fields)
    except ValidationError as exc:
        raise BadRequest(_validation_message(exc)) from None


def _validation_message(exc: ValidationError) -> str:
    # только путь и текст ошибки, без input_value (там может быть что угодно)
    parts = []
    for err in exc.errors(include_url=False, include_input=False)[:3]:
        loc = ".".join(str(p) for p in err.get("loc", ()))
        msg = str(err.get("msg", "invalid value")).removeprefix("Value error, ")
        parts.append(f"{loc}: {msg}" if loc else msg)
    return "; ".join(parts) or "invalid request"


def summarize_run(run_id: str, records: list[dict[str, Any]]) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "run_id": run_id,
        "repo_url": None,
        "started_at": None,
        "finished": False,
        "level": None,
        "score": None,
        "failed_stage": None,
        "mode": None,
        "attempts": 0,
        "author_fixes": 0,
        "claims_passed": 0,
        "claims_total": 0,
        "claims_scaled": False,
    }
    loaded_claims = 0
    checked = 0
    scored_partial = False
    for rec in records:
        raw = rec.get("data")
        data: dict[str, Any] = raw if isinstance(raw, dict) else {}
        event = rec.get("event")
        if event == "run_started":
            summary["started_at"] = rec.get("ts")
            summary["repo_url"] = data.get("repo_url")
            mode = data.get("mode")
            # трейсы до контракта v2 не пишут mode — тогда работал полный ремонт
            summary["mode"] = mode if mode in ("repair", "naive") else "repair"
        elif event == "attempt_started":
            summary["attempts"] += 1
        elif event == "fix_applied":
            changes = data.get("changes")
            if isinstance(changes, list):
                summary["author_fixes"] += sum(
                    1 for c in changes if isinstance(c, str) and AUTHOR_FIX_MARK in c
                )
        elif event == "claims_loaded":
            claims = data.get("claims")
            loaded_claims = len(claims) if isinstance(claims, list) else 0
        elif event == "claim_checked":
            checked += 1
            summary["claims_passed"] += data.get("status") == "pass"
            if data.get("budget_scaled") is True:
                summary["claims_scaled"] = True
        elif event == "scored":
            level = data.get("level")
            total = data.get("total")
            summary["level"] = level if isinstance(level, int) else None
            scored_partial = data.get("level5_partial") is True
            summary["score"] = float(total) if isinstance(total, int | float) else None
        elif event == "run_finished":
            summary["finished"] = True
            summary["failed_stage"] = data.get("failed_stage")
    # прогон мог остановиться до Validator: тогда знаменатель — загруженные claims
    summary["claims_total"] = checked or loaded_claims
    # одно правило пирамиды для сервера, HTML-отчёта и bench (старые trace пересчитываются)
    from reprolab.taxonomy import effective_level

    summary["level"], partial = effective_level(summary["level"], records)
    summary["level5_partial"] = partial or (scored_partial and summary["level"] == 4)
    return summary


def read_compare(run_dir: Path) -> dict[str, str] | None:
    try:
        raw = json.loads((run_dir / COMPARE_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(raw, dict):
        return None
    naive, repair = raw.get("naive"), raw.get("repair")
    if not all(isinstance(v, str) and RUN_ID_RE.match(v) for v in (naive, repair)):
        return None
    return {"naive": str(naive), "repair": str(repair)}


def default_docker_check() -> bool:
    from reprolab.sandbox import DockerSandbox

    return DockerSandbox().available()


def build_agents(
    workspace: Path,
    mode: Mode = "repair",
    *,
    memory: str | None = None,
    cpus: float | None = None,
    benchmarks_path: Path | None = None,
) -> list[Any]:
    """`default_pipeline(workspace, mode, memory=, cpus=, benchmarks_path=)`; tolerates older
    signatures."""
    from reprolab.agents import default_pipeline

    params = inspect.signature(default_pipeline).parameters
    limits: dict[str, Any] = {}
    for name, value in (
        ("memory", memory),
        ("cpus", cpus),
        ("benchmarks_path", benchmarks_path),
    ):
        if value is None:
            continue
        if name not in params:
            # без лимитов контейнер может съесть всю память хоста — лучше явная ошибка
            raise RuntimeError(f"default_pipeline() does not support {name}= yet")
        limits[name] = value
    if "mode" in params:
        factory: Callable[..., list[Any]] = default_pipeline
        return factory(workspace, mode=mode, **limits)
    if mode != "repair":
        # молча гонять repair под меткой naive нельзя — сравнение было бы ложным
        raise RuntimeError(f"default_pipeline() does not support mode={mode!r} yet")
    return default_pipeline(workspace)


def default_pipeline_runner(
    workspace: Path,
    memory: str | None = None,
    cpus: float | None = None,
    benchmarks_path: Path | None = None,
) -> PipelineRunner:
    def run(state: RunState, tracer: Tracer) -> RunState:
        from reprolab.orchestrator import Orchestrator
        from reprolab.sandbox.docker import remove_run_images

        agents = build_agents(
            workspace, state.input.mode, memory=memory, cpus=cpus, benchmarks_path=benchmarks_path
        )
        try:
            return Orchestrator(agents).run(state, tracer)
        finally:
            # образ прогона (CUDA ~9 ГБ) отчёту не нужен — иначе диск заполняется за пару прогонов
            remove_run_images(state.run_id)

    return run


# --- server -------------------------------------------------------------------------------


class ReproLabServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(
        self,
        address: tuple[str, int],
        *,
        runs_dir: Path,
        workspace: Path,
        demo_dir: Path,
        benchmarks_path: Path,
        pipeline: PipelineRunner | None,
        docker_check: DockerCheck,
        allow_remote: bool,
        heartbeat_s: float,
        poll_s: float,
        quiet: bool,
        allowed_hosts: tuple[tuple[str, int | None], ...] = (),
        token: str | None = None,
    ) -> None:
        if ":" in address[0]:
            self.address_family = socket.AF_INET6
        super().__init__(address, ReproLabHandler)
        self.runs_dir = runs_dir
        self.workspace = workspace
        self.demo_dir = demo_dir.resolve()
        self.benchmarks_path = benchmarks_path
        self.pipeline = pipeline or default_pipeline_runner(workspace)
        self.docker_check = docker_check
        self.allow_remote = allow_remote
        self.allowed_hosts = allowed_hosts or tuple(parse_host(h) for h in DEFAULT_ALLOWED_HOSTS)
        self.token = token
        self.sse_slots = threading.BoundedSemaphore(MAX_SSE_CLIENTS)
        self.heartbeat_s = heartbeat_s
        self.poll_s = poll_s
        self.quiet = quiet
        self.stopping = threading.Event()
        self._run_lock = threading.Lock()
        self._queue_cv = threading.Condition(self._run_lock)
        self._queue: deque[RunState] = deque()
        self._current_run: str | None = None
        self._current_state: RunState | None = None
        self._worker: threading.Thread | None = None
        self._docker_lock = threading.Lock()
        self._docker_cached: tuple[float, bool] | None = None

    @property
    def port(self) -> int:
        return int(self.server_address[1])

    def host_allowed(self, host_header: str | None) -> bool:
        """`Host` must name an allowed host; an entry without a port means the server's port."""
        if not host_header:
            return False
        try:
            name, port = parse_host(host_header)
        except ValueError:
            return False
        return any(
            name == allowed and (port or 80) == (allowed_port or self.port)
            for allowed, allowed_port in self.allowed_hosts
        )

    def allowed_origins(self) -> set[str]:
        """Built only from the allowed-host list — never from request headers."""
        origins: set[str] = set()
        for name, port in self.allowed_hosts:
            host = f"[{name}]" if ":" in name else name
            effective = port or self.port
            for scheme, default in (("http", 80), ("https", 443)):
                origins.add(f"{scheme}://{host}:{effective}")
                if effective == default:
                    origins.add(f"{scheme}://{host}")
        return origins

    def token_ok(self, value: str | None) -> bool:
        if self.token is None:
            return True
        return value is not None and hmac.compare_digest(
            value.encode("utf-8"), self.token.encode("utf-8")
        )

    # --- docker -------------------------------------------------------------------------

    def docker_available(self) -> bool:
        with self._docker_lock:
            now = time.monotonic()
            if self._docker_cached and now - self._docker_cached[0] < DOCKER_CACHE_S:
                return self._docker_cached[1]
            try:
                ok = bool(self.docker_check())
            except Exception:
                ok = False
            self._docker_cached = (time.monotonic(), ok)
            return ok

    # --- runs ---------------------------------------------------------------------------

    @property
    def current_run(self) -> str | None:
        with self._run_lock:
            return self._current_run

    @property
    def queue_length(self) -> int:
        with self._run_lock:
            return len(self._queue)

    @property
    def busy(self) -> bool:
        with self._run_lock:
            return self._current_run is not None or bool(self._queue)

    def is_active(self, run_id: str) -> bool:
        """True while the run is queued or running (its trace may still grow)."""
        with self._run_lock:
            return self._current_run == run_id or any(s.run_id == run_id for s in self._queue)

    def trace_path(self, run_id: str) -> Path:
        return self.runs_dir / run_id / "trace.jsonl"

    def enqueue(self, inputs: list[RunInput]) -> list[tuple[str, int]] | None:
        """Atomically queue runs (FIFO): [(run_id, position)], or None if the queue is full."""
        with self._queue_cv:
            if len(self._queue) + len(inputs) > MAX_QUEUED:
                return None
            ahead = len(self._queue) + (self._current_run is not None)
            states = [RunState(input=run_input) for run_input in inputs]
            if len(states) == 2 and {s.input.mode for s in states} == {"naive", "repair"}:
                self._write_compare(states)
            self._queue.extend(states)
            self._ensure_worker()
            self._queue_cv.notify_all()
            return [(s.run_id, ahead + i) for i, s in enumerate(states)]

    def _write_compare(self, states: list[RunState]) -> None:
        pairing = {s.input.mode: s.run_id for s in states}
        payload = json.dumps(pairing, indent=2)
        for s in states:
            run_dir = self.runs_dir / s.run_id
            run_dir.mkdir(parents=True, exist_ok=True)
            (run_dir / COMPARE_FILE).write_text(payload, encoding="utf-8")

    def _ensure_worker(self) -> None:
        # вызывается под _run_lock
        if self._worker is None or not self._worker.is_alive():
            self._worker = threading.Thread(
                target=self._worker_loop, name="reprolab-run-worker", daemon=True
            )
            self._worker.start()

    def queue_snapshot(self) -> list[dict[str, Any]]:
        with self._run_lock:
            items: list[tuple[RunState, str]] = []
            if self._current_state is not None:
                items.append((self._current_state, "running"))
            items += [(s, "queued") for s in self._queue]
        return [
            {
                "run_id": s.run_id,
                "repo_url": s.input.safe_repo_url,
                "mode": s.input.mode,
                "position": i,
                "status": status,
            }
            for i, (s, status) in enumerate(items)
        ]

    def _worker_loop(self) -> None:
        while True:
            with self._queue_cv:
                while not self._queue and not self.stopping.is_set():
                    self._queue_cv.wait(0.5)
                if self.stopping.is_set():
                    return
                state = self._queue.popleft()
                self._current_run = state.run_id
                self._current_state = state
            try:
                self._run_worker(state)
            finally:
                with self._queue_cv:
                    self._current_run = None
                    self._current_state = None
                    self._queue_cv.notify_all()

    def _run_worker(self, state: RunState) -> None:
        run_dir = self.runs_dir / state.run_id
        tracer = Tracer(state.run_id, run_dir / "trace.jsonl")
        try:
            result = self.pipeline(state, tracer)
            if result.report is not None:
                (run_dir / "report.json").write_text(
                    result.report.model_dump_json(indent=2), encoding="utf-8"
                )
        except Exception as exc:
            # без run_finished SSE-клиенты ждали бы вечно
            if not self.quiet:
                print(
                    f"[reprolab] run {state.run_id} crashed: {type(exc).__name__}", file=sys.stderr
                )
            with contextlib.suppress(Exception):
                if not tracer.events or tracer.events[-1].get("event") != "run_finished":
                    tracer.emit(None, "run_error", error=f"{type(exc).__name__}: {exc}")
                    tracer.emit(None, "run_finished", failed_stage="server")
        try:
            write_report(run_dir)
        except Exception as exc:  # отчёт — побочный артефакт, прогон из-за него не валим
            if not self.quiet:
                print(
                    f"[reprolab] report for {state.run_id} failed: {type(exc).__name__}",
                    file=sys.stderr,
                )

    def wait_idle(self, timeout: float = 10.0) -> bool:
        """Block until the queue is empty and nothing runs."""
        with self._queue_cv:
            return self._queue_cv.wait_for(
                lambda: not self._queue and self._current_run is None, timeout
            )

    def list_runs(self) -> list[dict[str, Any]]:
        runs: list[tuple[str, float, dict[str, Any]]] = []
        if not self.runs_dir.is_dir():
            return []
        for child in self.runs_dir.iterdir():
            if not RUN_ID_RE.match(child.name):
                continue
            trace = child / "trace.jsonl"
            if not trace.is_file():
                continue
            summary = summarize_run(child.name, read_trace(trace))
            pairing = read_compare(child)
            if pairing is not None and child.name in pairing.values():
                other = pairing["repair"] if pairing["naive"] == child.name else pairing["naive"]
                summary["compare_with"] = other
            try:
                mtime = trace.stat().st_mtime
            except OSError:
                mtime = 0.0
            runs.append((summary["started_at"] or "", mtime, summary))
        runs.sort(key=lambda item: (item[0], item[1]), reverse=True)
        return [summary for _, _, summary in runs]

    def server_close(self) -> None:
        self.stopping.set()
        with self._queue_cv:
            self._queue_cv.notify_all()
        super().server_close()


class ReproLabHandler(BaseHTTPRequestHandler):
    server: ReproLabServer
    server_version = "ReproLab"
    sys_version = ""
    # таймаут сокета: медленный клиент не держит поток вечно (SSE шлёт heartbeat чаще)
    timeout = REQUEST_TIMEOUT_S

    # --- plumbing -----------------------------------------------------------------------

    def log_message(self, format: str, *args: Any) -> None:
        if not self.server.quiet:
            # токен из `/?token=...` не должен попадать в access-лог
            safe = tuple(
                _TOKEN_QS_RE.sub("token=***", a) if isinstance(a, str) else a for a in args
            )
            super().log_message(format, *safe)

    def _send_bytes(
        self, status: int, body: bytes, content_type: str, headers: dict[str, str] | None = None
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        for name, value in (headers or {}).items():
            self.send_header(name, value)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _send_json(self, status: int, payload: Any) -> None:
        body = dumps_strict(payload, ensure_ascii=False).encode("utf-8")
        self._send_bytes(status, body, "application/json; charset=utf-8")

    def _error(self, status: int, message: str, **extra: Any) -> None:
        self._send_json(status, {"error": message, **extra})

    def _host_ok(self) -> bool:
        # проверяется всегда, в том числе с allow_remote (DNS rebinding)
        return self.server.host_allowed(self.headers.get("Host"))

    def _path(self) -> str:
        return unquote(urlsplit(self.path).path)

    # --- routing ------------------------------------------------------------------------

    def do_GET(self) -> None:
        with contextlib.suppress(*_CLIENT_GONE):
            self._dispatch_get()

    def do_POST(self) -> None:
        with contextlib.suppress(*_CLIENT_GONE):
            self._dispatch_post()

    def _method_not_allowed(self) -> None:
        self._error(HTTPStatus.METHOD_NOT_ALLOWED, "method not allowed")

    do_PUT = do_DELETE = do_PATCH = _method_not_allowed

    def _dispatch_get(self) -> None:
        if not self._host_ok():
            self._error(HTTPStatus.FORBIDDEN, "host not allowed")
            return
        path = self._path()
        if path in ("/", "/index.html", "/live.html"):
            self._serve_static("live.html")
        elif path.startswith("/static/"):
            self._serve_static(path[len("/static/") :])
        elif path == "/api/health":
            self._send_json(
                HTTPStatus.OK,
                {
                    "ok": True,
                    "docker": self.server.docker_available(),
                    "busy": self.server.busy,
                    "queue_length": self.server.queue_length,
                    "token_required": self.server.token is not None,
                    "version": __version__,
                },
            )
        elif path == "/api/benchmarks":
            self._benchmarks()
        elif path == "/api/runs":
            self._send_json(HTTPStatus.OK, self.server.list_runs())
        elif path == "/api/queue":
            self._send_json(HTTPStatus.OK, self.server.queue_snapshot())
        elif match := re.fullmatch(r"/api/runs/([^/]+)/(trace|events|report)", path):
            run_id, kind = match.group(1), match.group(2)
            if not RUN_ID_RE.match(run_id):
                self._error(HTTPStatus.BAD_REQUEST, "invalid run_id")
            elif not self._run_exists(run_id):
                self._error(HTTPStatus.NOT_FOUND, "run not found")
            elif kind == "trace":
                self._send_json(HTTPStatus.OK, read_trace(self.server.trace_path(run_id)))
            elif kind == "report":
                self._report(run_id)
            else:
                self._stream_events(run_id)
        else:
            self._error(HTTPStatus.NOT_FOUND, "not found")

    def _dispatch_post(self) -> None:
        if not self._host_ok():
            self._error(HTTPStatus.FORBIDDEN, "host not allowed")
            return
        path = self._path()
        if path not in ("/api/runs", "/api/compare"):
            self._error(HTTPStatus.NOT_FOUND, "not found")
            return
        origin = self.headers.get("Origin")
        if origin is not None and origin not in self.server.allowed_origins():
            self._error(HTTPStatus.FORBIDDEN, "cross-origin request rejected")
            return
        if not self.server.token_ok(self.headers.get(TOKEN_HEADER)):
            self._error(HTTPStatus.FORBIDDEN, "invalid or missing token")
            return
        content_type = (self.headers.get("Content-Type") or "").split(";")[0].strip().lower()
        if content_type != "application/json":
            self._error(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, "Content-Type must be application/json")
            return
        try:
            length = int(self.headers.get("Content-Length") or "0")
        except ValueError:
            self._error(HTTPStatus.BAD_REQUEST, "invalid Content-Length")
            return
        if length <= 0:
            self._error(HTTPStatus.BAD_REQUEST, "request body is required")
            return
        if length > MAX_BODY_BYTES:
            self._error(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, "request body too large")
            return
        try:
            body = json.loads(self.rfile.read(length).decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            self._error(HTTPStatus.BAD_REQUEST, "body must be valid JSON")
            return
        if not isinstance(body, dict):
            self._error(HTTPStatus.BAD_REQUEST, "body must be a JSON object")
            return
        compare = path == "/api/compare"
        try:
            if compare:
                naive = validate_run_body(body, mode="naive")
                inputs = [naive, naive.model_copy(update={"mode": "repair"})]
            else:
                inputs = [validate_run_body(body)]
        except BadRequest as exc:
            self._error(HTTPStatus.BAD_REQUEST, str(exc))
            return
        queued = self.server.enqueue(inputs)
        if queued is None:
            self._error(HTTPStatus.TOO_MANY_REQUESTS, "queue full")
            return
        payload: dict[str, Any]
        if compare:
            payload = {"naive_run_id": queued[0][0], "repair_run_id": queued[1][0]}
        else:
            payload = {"run_id": queued[0][0], "position": queued[0][1]}
        self._send_json(HTTPStatus.ACCEPTED, payload)

    # --- handlers -----------------------------------------------------------------------

    def _run_exists(self, run_id: str) -> bool:
        return self.server.is_active(run_id) or self.server.trace_path(run_id).is_file()

    def _report(self, run_id: str) -> None:
        run_dir = self.server.runs_dir / run_id
        try:
            # готовый файл пишется в конце прогона; для идущих/старых прогонов рендерим на лету
            body = (run_dir / REPORT_HTML).read_bytes()
        except OSError:
            body = render_run_dir(run_dir).encode("utf-8")
        self._send_bytes(
            HTTPStatus.OK,
            body,
            "text/html; charset=utf-8",
            {"Content-Security-Policy": REPORT_CSP, "Referrer-Policy": "no-referrer"},
        )

    def _serve_static(self, rel: str) -> None:
        segments = rel.split("/")
        if not rel or not all(_STATIC_SEGMENT_RE.match(seg) for seg in segments):
            self._error(HTTPStatus.NOT_FOUND, "not found")
            return
        suffix = Path(segments[-1]).suffix.lower()
        content_type = STATIC_TYPES.get(suffix)
        if content_type is None:
            self._error(HTTPStatus.NOT_FOUND, "not found")
            return
        root = self.server.demo_dir
        target = root.joinpath(*segments).resolve()
        if not target.is_relative_to(root) or not target.is_file():
            self._error(HTTPStatus.NOT_FOUND, "not found")
            return
        try:
            data = target.read_bytes()
        except OSError:
            self._error(HTTPStatus.NOT_FOUND, "not found")
            return
        headers = HTML_HEADERS if content_type.startswith("text/html") else None
        self._send_bytes(HTTPStatus.OK, data, content_type, headers)

    def _benchmarks(self) -> None:
        try:
            text = self.server.benchmarks_path.read_text(encoding="utf-8")
        except OSError:
            self._error(HTTPStatus.NOT_FOUND, "benchmarks file not found")
            return
        self._send_json(HTTPStatus.OK, parse_benchmarks(text))

    def _stream_events(self, run_id: str) -> None:
        if not self.server.sse_slots.acquire(blocking=False):
            self._error(HTTPStatus.SERVICE_UNAVAILABLE, "too many event streams")
            return
        try:
            self._stream_events_locked(run_id)
        finally:
            self.server.sse_slots.release()

    def _stream_events_locked(self, run_id: str) -> None:
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Accel-Buffering", "no")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.close_connection = True

        path = self.server.trace_path(run_id)
        offset = 0
        last_write = time.monotonic()
        while not self.server.stopping.is_set():
            # проверяем активность ДО чтения: если прогон уже не активен, файл дописан целиком
            active = self.server.is_active(run_id)
            records, offset = _read_new_records(path, offset, final=not active)
            finished = False
            for record in records:
                self._write_event("trace", record)
                finished = finished or record.get("event") == "run_finished"
            if records:
                last_write = time.monotonic()
            if finished or not active:
                self._write_event("end", {})
                return
            if time.monotonic() - last_write >= self.server.heartbeat_s:
                self.wfile.write(b": ping\n\n")
                self.wfile.flush()
                last_write = time.monotonic()
            time.sleep(self.server.poll_s)

    def _write_event(self, event: str, payload: dict[str, Any]) -> None:
        data = dumps_strict(payload, ensure_ascii=False)
        self.wfile.write(f"event: {event}\ndata: {data}\n\n".encode())
        self.wfile.flush()


def _read_new_records(path: Path, offset: int, *, final: bool) -> tuple[list[dict[str, Any]], int]:
    """Read complete lines after `offset`; with `final` also the trailing line without `\\n`."""
    try:
        with path.open("rb") as f:
            f.seek(offset)
            chunk = f.read()
    except OSError:
        return [], offset
    if not chunk:
        return [], offset
    end = len(chunk) if final else chunk.rfind(b"\n") + 1
    if end <= 0:
        return [], offset
    text = chunk[:end].decode("utf-8", errors="replace")
    return parse_trace_lines(text), offset + end


def make_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    *,
    runs_dir: Path = Path("runs"),
    workspace: Path = Path("workspace"),
    demo_dir: Path | None = None,
    benchmarks_path: Path | None = None,
    pipeline: PipelineRunner | None = None,
    docker_check: DockerCheck | None = None,
    allow_remote: bool = False,
    heartbeat_s: float = 10.0,
    poll_s: float = 0.25,
    quiet: bool = False,
    allowed_hosts: Sequence[str] = (),
    token: str | None = None,
    memory: str | None = None,
    cpus: float | None = None,
) -> ReproLabServer:
    """Build (and bind) the server. `pipeline` and `docker_check` are injectable for tests.

    `allowed_hosts` are added to the loopback defaults (`name` or `name:port`). `token=None`
    disables the POST token check — the CLI always generates one unless `--no-token`.
    """
    if not allow_remote and not is_loopback_host(host):
        raise ValueError(f"refusing to bind non-loopback host {host!r} without allow_remote")
    hosts = tuple(dict.fromkeys(parse_host(h) for h in (*DEFAULT_ALLOWED_HOSTS, *allowed_hosts)))
    if token is not None and len(token) < 16:
        raise ValueError("token must be at least 16 characters")
    return ReproLabServer(
        (host, port),
        runs_dir=runs_dir,
        workspace=workspace,
        demo_dir=demo_dir or data_path("demo"),
        benchmarks_path=benchmarks_path or data_path("benchmarks", "reprolab-mini.yaml"),
        # UI показывает записи этого списка — прогоны должны читать тот же список
        pipeline=pipeline or default_pipeline_runner(workspace, memory, cpus, benchmarks_path),
        docker_check=docker_check or default_docker_check,
        allow_remote=allow_remote,
        heartbeat_s=heartbeat_s,
        poll_s=poll_s,
        quiet=quiet,
        allowed_hosts=hosts,
        token=token,
    )
