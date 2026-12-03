"""Regression tests for the security audit: DNS rebinding (H1), token, CSP (M3), limits (M1, L1)."""

import http.client
import json
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

import reprolab.server as server_mod
from reprolab.agents import default_pipeline
from reprolab.cli import app
from reprolab.server import (
    _TOKEN_QS_RE,
    HTML_CSP,
    REQUEST_TIMEOUT_S,
    TOKEN_HEADER,
    ReproLabHandler,
    ReproLabServer,
    make_server,
    parse_host,
)
from reprolab.state import RunState
from reprolab.tracing import Tracer

REPO = "https://github.com/tkipf/gcn"
TOKEN = "t" * 32


def fake_pipeline(state: RunState, tracer: Tracer) -> RunState:
    tracer.emit(None, "run_started", **state.input.safe_dump())
    tracer.emit(None, "run_finished", failed_stage=None)
    return state


@pytest.fixture
def make(tmp_path: Path) -> Iterator[Any]:
    servers: list[ReproLabServer] = []

    def factory(**kwargs: Any) -> ReproLabServer:
        demo = tmp_path / "demo"
        demo.mkdir(exist_ok=True)
        (demo / "live.html").write_text("<!doctype html><title>live</title>", "utf-8")
        (demo / "app.js").write_text("1", "utf-8")
        srv = make_server(
            "127.0.0.1",
            0,
            runs_dir=tmp_path / "runs",
            demo_dir=demo,
            pipeline=fake_pipeline,
            docker_check=lambda: False,
            quiet=True,
            poll_s=0.02,
            **kwargs,
        )
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        servers.append(srv)
        return srv

    yield factory
    for srv in servers:
        srv.wait_idle()
        srv.shutdown()
        srv.server_close()


def call(
    srv: ReproLabServer,
    method: str,
    path: str,
    *,
    body: Any = None,
    headers: dict[str, str] | None = None,
    host: str | None = None,
) -> tuple[int, Any, http.client.HTTPResponse]:
    conn = http.client.HTTPConnection("127.0.0.1", srv.port, timeout=5)
    conn.putrequest(method, path, skip_host=True, skip_accept_encoding=True)
    if host is not None:
        conn.putheader("Host", host)
    payload = json.dumps(body).encode() if body is not None else b""
    for name, value in (headers or {}).items():
        conn.putheader(name, value)
    if body is not None:
        conn.putheader("Content-Type", "application/json")
        conn.putheader("Content-Length", str(len(payload)))
    conn.endheaders(payload or None)
    resp = conn.getresponse()
    raw = resp.read()
    conn.close()
    ctype = resp.getheader("Content-Type") or ""
    return resp.status, json.loads(raw) if ctype.startswith("application/json") else raw, resp


def local(srv: ReproLabServer) -> str:
    return f"127.0.0.1:{srv.port}"


# --- H1: Host / Origin -----------------------------------------------------------------------


@pytest.mark.parametrize("allow_remote", [False, True])
@pytest.mark.parametrize(
    "host", ["evil.example", "evil.example:{port}", "127.0.0.1:1", "localhost", "", "a b"]
)
def test_host_checked_even_with_allow_remote(make: Any, allow_remote: bool, host: str) -> None:
    srv = make(allow_remote=allow_remote)
    status, data, _ = call(srv, "GET", "/api/health", host=host.format(port=srv.port))
    assert status == 403 and data == {"error": "host not allowed"}


def test_missing_host_rejected(make: Any) -> None:
    srv = make()
    assert call(srv, "GET", "/api/health")[0] == 403


@pytest.mark.parametrize("host", ["127.0.0.1:{port}", "localhost:{port}", "[::1]:{port}"])
def test_loopback_hosts_allowed_on_server_port(make: Any, host: str) -> None:
    srv = make(allow_remote=True)
    assert call(srv, "GET", "/api/health", host=host.format(port=srv.port))[0] == 200


def test_allowed_host_extends_list(make: Any) -> None:
    srv = make(allow_remote=True, allowed_hosts=["repro.lan:9000", "box.lan"])
    assert call(srv, "GET", "/api/health", host="repro.lan:9000")[0] == 200
    assert call(srv, "GET", "/api/health", host="REPRO.lan:9000")[0] == 200
    assert call(srv, "GET", "/api/health", host="repro.lan:9001")[0] == 403
    assert call(srv, "GET", "/api/health", host=f"box.lan:{srv.port}")[0] == 200
    assert call(srv, "GET", "/api/health", host=local(srv))[0] == 200
    origins = srv.allowed_origins()
    assert "http://repro.lan:9000" in origins and "https://repro.lan:9000" in origins
    assert f"http://[::1]:{srv.port}" in origins


def test_origin_never_derived_from_request_host(make: Any) -> None:
    # раньше с allow_remote в Origins добавлялся http://{Host} из самого запроса
    srv = make(allow_remote=True, allowed_hosts=["repro.lan:9000"])
    for origin in ("http://evil.example", f"http://evil.example:{srv.port}", "null"):
        status, data, _ = call(
            srv, "POST", "/api/runs", body={"repo_url": REPO}, host="repro.lan:9000",
            headers={"Origin": origin},
        )  # fmt: skip
        assert (status, data) == (403, {"error": "cross-origin request rejected"})
    status, _, _ = call(
        srv, "POST", "/api/runs", body={"repo_url": REPO}, host="repro.lan:9000",
        headers={"Origin": "http://repro.lan:9000"},
    )  # fmt: skip
    assert status == 202


@pytest.mark.parametrize("bad", ["", "a/b", "a b", "x@y", "h:99999", "h:port", "[::1"])
def test_parse_host_rejects(bad: str) -> None:
    with pytest.raises(ValueError):
        parse_host(bad)


def test_make_server_rejects_bad_allowed_host_and_short_token() -> None:
    with pytest.raises(ValueError):
        make_server("127.0.0.1", 0, allowed_hosts=["evil/x"])
    with pytest.raises(ValueError):
        make_server("127.0.0.1", 0, token="short")


# --- H1: token -------------------------------------------------------------------------------


@pytest.mark.parametrize("path", ["/api/runs", "/api/compare"])
def test_token_required_on_post(make: Any, path: str) -> None:
    srv = make(token=TOKEN)
    for headers in ({}, {TOKEN_HEADER: "wrong"}, {TOKEN_HEADER: TOKEN[:-1]}):
        status, data, _ = call(srv, "POST", path, body={"repo_url": REPO}, host=local(srv),
                               headers=headers)  # fmt: skip
        assert (status, data) == (403, {"error": "invalid or missing token"})
    status, _, _ = call(
        srv, "POST", path, body={"repo_url": REPO}, host=local(srv), headers={TOKEN_HEADER: TOKEN}
    )
    assert status == 202


def test_health_reports_token_requirement_and_gets_need_no_token(make: Any) -> None:
    srv = make(token=TOKEN)
    status, data, _ = call(srv, "GET", "/api/health", host=local(srv))
    assert status == 200 and data["token_required"] is True


# --- M3: CSP on HTML --------------------------------------------------------------------------


@pytest.mark.parametrize("path", ["/", "/live.html", "/static/live.html"])
def test_html_served_with_csp(make: Any, path: str) -> None:
    srv = make()
    status, _, resp = call(srv, "GET", path, host=local(srv))
    assert status == 200
    assert resp.getheader("Content-Security-Policy") == HTML_CSP
    assert resp.getheader("X-Frame-Options") == "DENY"
    assert "frame-ancestors 'none'" in HTML_CSP and "connect-src 'self'" in HTML_CSP


def test_non_html_static_has_no_page_csp(make: Any) -> None:
    srv = make()
    status, _, resp = call(srv, "GET", "/static/app.js", host=local(srv))
    assert status == 200 and resp.getheader("X-Frame-Options") is None


# --- L1: SSE slots and timeout ----------------------------------------------------------------


def test_sse_connection_limit_returns_503(make: Any) -> None:
    srv = make()
    run_dir = srv.runs_dir / "run-0000beef"
    run_dir.mkdir(parents=True)
    (run_dir / "trace.jsonl").write_text('{"event": "run_finished", "data": {}}\n', "utf-8")
    srv.sse_slots = threading.BoundedSemaphore(1)
    assert srv.sse_slots.acquire(blocking=False)  # единственный слот занят
    status, data, _ = call(srv, "GET", "/api/runs/run-0000beef/events", host=local(srv))
    assert (status, data) == (503, {"error": "too many event streams"})
    srv.sse_slots.release()
    status, body, _ = call(srv, "GET", "/api/runs/run-0000beef/events", host=local(srv))
    assert status == 200 and b"event: end" in body
    assert srv.sse_slots.acquire(blocking=False)  # слот освобождён после стрима


def test_handler_has_socket_timeout() -> None:
    assert ReproLabHandler.timeout == REQUEST_TIMEOUT_S == 30


# --- M1: container limits ---------------------------------------------------------------------


def test_default_pipeline_passes_limits_to_sandboxes(tmp_path: Path) -> None:
    agents = default_pipeline(tmp_path, "repair", memory="4g", cpus=2.0)
    sandboxes = [
        getattr(a, attr)
        for a in agents
        for attr in ("sandbox", "gpu_sandbox")
        if getattr(a, attr, None) is not None
    ]
    assert sandboxes, "expected DockerSandbox instances on env_builder/experiment_runner"
    assert all((s.memory, s.cpus) == ("4g", 2.0) for s in sandboxes)


def test_cli_run_passes_default_limits(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from reprolab.cli import DEFAULT_CPUS, DEFAULT_MEMORY

    seen: list[tuple[Any, Any]] = []

    def fake(workspace: Path, mode: str = "repair", *, memory: Any = None, cpus: Any = None) -> Any:
        seen.append((memory, cpus))
        return []

    monkeypatch.setattr(server_mod, "build_agents", fake)
    runner = CliRunner()
    out = str(tmp_path / "runs")
    assert runner.invoke(app, ["run", "--repo", REPO, "--out", out]).exit_code == 0
    args = ["run", "--repo", REPO, "--out", out, "--memory", "512M", "--cpus", "1.5"]
    assert runner.invoke(app, args).exit_code == 0
    assert seen == [(DEFAULT_MEMORY, DEFAULT_CPUS), ("512m", 1.5)]
    assert DEFAULT_MEMORY == "8g" and DEFAULT_CPUS >= 1
    for bad in (["--memory", "lots"], ["--memory", "0g"], ["--cpus", "0"]):
        assert runner.invoke(app, ["run", "--repo", REPO, *bad]).exit_code == 2


class _FakeServer:
    port = 8765

    def serve_forever(self) -> None:
        raise KeyboardInterrupt

    def server_close(self) -> None:
        pass


def test_cli_serve_generates_token_and_passes_options(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict[str, Any]] = []

    def fake_make_server(host: str, port: int, **kwargs: Any) -> _FakeServer:
        calls.append({"host": host, **kwargs})
        return _FakeServer()

    monkeypatch.setattr(server_mod, "make_server", fake_make_server)
    runner = CliRunner()
    args = ["serve", "--allowed-host", "repro.lan:9000", "--memory", "2g", "--cpus", "2"]
    result = runner.invoke(app, args)
    assert result.exit_code == 0, result.output
    token = calls[0]["token"]
    assert isinstance(token, str) and len(token) >= 32
    assert f"http://127.0.0.1:8765/?token={token}" in result.output
    assert calls[0]["allowed_hosts"] == ["repro.lan:9000"]
    assert (calls[0]["memory"], calls[0]["cpus"]) == ("2g", 2.0)

    result = runner.invoke(app, ["serve"])
    assert calls[1]["token"] != token  # новый токен на каждый запуск

    result = runner.invoke(app, ["serve", "--no-token"])
    assert calls[2]["token"] is None and "?token=" not in result.output


def test_token_redacted_from_access_log() -> None:
    line = _TOKEN_QS_RE.sub("token=***", '"GET /?token=' + TOKEN + '&x=1 HTTP/1.1"')
    assert TOKEN not in line and "token=***&x=1" in line
