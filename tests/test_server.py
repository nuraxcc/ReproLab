import http.client
import json
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from reprolab.server import (
    PROJECT_ROOT,
    BadRequest,
    ReproLabServer,
    build_agents,
    make_server,
    parse_benchmarks,
    parse_trace_lines,
    summarize_run,
    validate_repo_url,
)
from reprolab.state import RunState
from reprolab.tracing import Tracer

REPO = "https://github.com/tkipf/gcn"


class FakePipeline:
    """Emits a few events with small sleeps; `release` lets tests hold the run open."""

    def __init__(self) -> None:
        self.release = threading.Event()
        self.release.set()
        self.calls: list[RunState] = []

    def __call__(self, state: RunState, tracer: Tracer) -> RunState:
        self.calls.append(state)
        tracer.emit(None, "run_started", **state.input.safe_dump())
        for stage in ("repo_analyzer", "env_builder"):
            time.sleep(0.05)
            tracer.emit(stage, "stage_started")
            tracer.emit(stage, "stage_completed")
        self.release.wait(5)
        tracer.emit("scorer", "scored", level=1, total=0.25)
        tracer.emit(None, "run_finished", failed_stage=None)
        return state


@pytest.fixture
def demo_dir(tmp_path: Path) -> Path:
    demo = tmp_path / "demo"
    demo.mkdir()
    (demo / "live.html").write_text("<!doctype html><title>live</title>", encoding="utf-8")
    (demo / "app.js").write_text("console.log(1)", encoding="utf-8")
    (demo / "notes.txt").write_text("nope", encoding="utf-8")
    (tmp_path / "secret.json").write_text('{"secret": 1}', encoding="utf-8")
    return demo


@pytest.fixture
def pipeline() -> FakePipeline:
    return FakePipeline()


@pytest.fixture
def server(tmp_path: Path, demo_dir: Path, pipeline: FakePipeline) -> Iterator[ReproLabServer]:
    docker_calls: list[int] = []

    def docker_check() -> bool:
        docker_calls.append(1)
        return False

    srv = make_server(
        "127.0.0.1",
        0,
        runs_dir=tmp_path / "runs",
        workspace=tmp_path / "ws",
        demo_dir=demo_dir,
        pipeline=pipeline,
        docker_check=docker_check,
        heartbeat_s=0.2,
        poll_s=0.02,
        quiet=True,
    )
    srv.docker_calls = docker_calls  # type: ignore[attr-defined]
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    yield srv
    pipeline.release.set()
    srv.wait_idle()
    srv.shutdown()
    srv.server_close()


def request(
    srv: ReproLabServer,
    method: str,
    path: str,
    body: Any = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, Any, http.client.HTTPResponse]:
    conn = http.client.HTTPConnection("127.0.0.1", srv.port, timeout=5)
    payload = None if body is None else (body if isinstance(body, bytes) else json.dumps(body))
    conn.request(method, path, body=payload, headers=headers or {})
    resp = conn.getresponse()
    raw = resp.read()
    conn.close()
    ctype = resp.getheader("Content-Type") or ""
    data = json.loads(raw) if ctype.startswith("application/json") else raw
    return resp.status, data, resp


JSON = {"Content-Type": "application/json"}


def start_run(srv: ReproLabServer, **extra: Any) -> tuple[int, Any]:
    status, data, _ = request(srv, "POST", "/api/runs", {"repo_url": REPO, **extra}, JSON)
    return status, data


def wait_finished(srv: ReproLabServer) -> None:
    assert srv.wait_idle(5)


# --- pure helpers -------------------------------------------------------------------------


def test_parse_benchmarks_real_file() -> None:
    text = (PROJECT_ROOT / "benchmarks" / "reprolab-mini.yaml").read_text(encoding="utf-8")
    entries = parse_benchmarks(text)

    assert [e["id"] for e in entries] == ["gcn", "dgi", "sgc", "airbench", "forward_forward"]
    assert entries[0] == {
        "id": "gcn",
        "repo": "https://github.com/tkipf/gcn",
        "paper_title": "Semi-Supervised Classification with Graph Convolutional Networks",
        "arxiv": "1609.02907",
        "role": "repair",
    }
    assert entries[2]["role"] == "repair-light"
    assert entries[3]["paper_title"] == "94% on CIFAR-10 in 3.29 Seconds on a Single GPU"
    assert all(e["repo"] and e["arxiv"] and e["role"] for e in entries)


def test_parse_trace_tolerates_garbage() -> None:
    text = '{"event": "a"}\nnot json\n[1, 2]\n\n{"event": "b"}\n{"event": "trunc'
    assert [r["event"] for r in parse_trace_lines(text)] == ["a", "b"]


@pytest.mark.parametrize(
    "url",
    [
        "http://github.com/a/b",
        "https://user:pass@github.com/a/b",
        "https://token@github.com/a/b",
        "https://evil.com/a/b",
        "https://github.com.evil.com/a/b",
        "https://github.com:8443/a/b",
        "https://github.com/a",
        "https://github.com/a/b?x=1",
        "https://github.com/a/b c",
        "file:///etc/passwd",
        "https://github.com/" + "a" * 300,
        "",
    ],
)
def test_validate_repo_url_rejects(url: str) -> None:
    with pytest.raises(BadRequest):
        validate_repo_url(url)


def test_validate_repo_url_accepts() -> None:
    for url in (REPO, "https://gitlab.com/g/p.git", "https://huggingface.co/org/model"):
        assert validate_repo_url(url) == url


# --- HTTP ---------------------------------------------------------------------------------


def test_health_caches_docker(server: ReproLabServer) -> None:
    status, data, _ = request(server, "GET", "/api/health")
    assert status == 200
    assert data == {
        "ok": True,
        "docker": False,
        "busy": False,
        "queue_length": 0,
        "token_required": False,
        "version": "0.1.0",
    }
    request(server, "GET", "/api/health")
    assert len(server.docker_calls) == 1  # type: ignore[attr-defined]


def test_benchmarks_endpoint(server: ReproLabServer) -> None:
    status, data, _ = request(server, "GET", "/api/benchmarks")
    assert status == 200
    assert data[0]["id"] == "gcn"
    assert set(data[0]) == {"id", "repo", "paper_title", "arxiv", "role"}


def test_static_and_index(server: ReproLabServer) -> None:
    status, body, resp = request(server, "GET", "/")
    assert status == 200 and b"live" in body
    assert resp.getheader("Content-Type", "").startswith("text/html")
    status, body, resp = request(server, "GET", "/static/app.js")
    assert status == 200
    assert resp.getheader("Content-Type", "").startswith("text/javascript")


@pytest.mark.parametrize(
    "path",
    [
        "/static/../secret.json",
        "/static/%2e%2e/secret.json",
        "/static/..%2fsecret.json",
        "/static/%2e%2e%5csecret.json",
        "/static/notes.txt",
        "/static/missing.js",
        "/static/",
        "/static/.hidden.js",
    ],
)
def test_static_path_traversal_blocked(server: ReproLabServer, path: str) -> None:
    status, data, _ = request(server, "GET", path)
    assert status == 404
    assert "secret" not in json.dumps(data)


@pytest.mark.parametrize(
    ("body", "headers", "code"),
    [
        ({"repo_url": "https://evil.com/a/b"}, JSON, 400),
        ({"repo_url": "https://user:pass@github.com/a/b"}, JSON, 400),
        ({"repo_url": REPO, "arxiv_id": "bad id!"}, JSON, 400),
        ({}, JSON, 400),
        (b"not json", JSON, 400),
        ([REPO], JSON, 400),
        ({"repo_url": REPO}, {}, 415),
        ({"repo_url": REPO}, {"Content-Type": "text/plain"}, 415),
        ({"repo_url": REPO}, {**JSON, "Origin": "https://evil.example"}, 403),
        ({"repo_url": REPO}, {**JSON, "Origin": "http://127.0.0.1:1"}, 403),
    ],
)
def test_post_validation(
    server: ReproLabServer, pipeline: FakePipeline, body: Any, headers: dict[str, str], code: int
) -> None:
    status, data, _ = request(server, "POST", "/api/runs", body, headers)
    assert status == code
    assert isinstance(data["error"], str)
    assert "pass" not in data["error"]
    assert pipeline.calls == []


def test_foreign_host_header_rejected(server: ReproLabServer) -> None:
    status, data, _ = request(server, "GET", "/api/runs", headers={"Host": "evil.example"})
    assert status == 403
    assert data == {"error": "host not allowed"}


def test_post_same_origin_ok_and_queued_while_busy(
    server: ReproLabServer, pipeline: FakePipeline
) -> None:
    pipeline.release.clear()
    origin = {**JSON, "Origin": f"http://127.0.0.1:{server.port}"}
    status, data, _ = request(server, "POST", "/api/runs", {"repo_url": REPO}, origin)
    assert status == 202
    run_id = data["run_id"]
    assert run_id.startswith("run-") and len(run_id) == 12
    assert data["position"] == 0

    assert request(server, "GET", "/api/health")[1]["busy"] is True
    status, data = start_run(server)
    assert status == 202
    assert data["position"] == 1 and data["run_id"] != run_id
    assert request(server, "GET", "/api/health")[1]["queue_length"] == 1

    pipeline.release.set()
    wait_finished(server)
    health = request(server, "GET", "/api/health")[1]
    assert health["busy"] is False and health["queue_length"] == 0
    assert [s.input.repo_url for s in pipeline.calls] == [REPO, REPO]


def test_runs_listing_and_trace(server: ReproLabServer, tmp_path: Path) -> None:
    # старый прогон с битой строкой и без run_finished
    old = tmp_path / "runs" / "run-00000000"
    old.mkdir(parents=True)
    (old / "trace.jsonl").write_text(
        '{"ts": "2020-01-01T00:00:00.000+00:00", "event": "run_started", '
        '"data": {"repo_url": "https://github.com/x/y"}}\n{broken\n',
        encoding="utf-8",
    )
    (tmp_path / "runs" / "not-a-run").mkdir()

    status, data = start_run(server, arxiv_id="1609.02907")
    assert status == 202
    run_id = data["run_id"]
    wait_finished(server)

    status, runs, _ = request(server, "GET", "/api/runs")
    assert status == 200
    assert [r["run_id"] for r in runs] == [run_id, "run-00000000"]
    assert runs[0] == {
        "run_id": run_id,
        "repo_url": REPO,
        "started_at": runs[0]["started_at"],
        "finished": True,
        "level": 1,
        "score": 0.25,
        "failed_stage": None,
        "mode": "repair",
        "attempts": 0,
        "author_fixes": 0,
        "claims_passed": 0,
        "claims_total": 0,
        "claims_scaled": False,
        "level5_partial": False,
    }
    assert runs[1]["finished"] is False and runs[1]["level"] is None

    status, trace, _ = request(server, "GET", f"/api/runs/{run_id}/trace")
    assert status == 200
    assert trace[0]["event"] == "run_started"
    assert trace[-1]["event"] == "run_finished"
    assert set(trace[0]) == {"ts", "run_id", "agent", "event", "data"}

    assert request(server, "GET", "/api/runs/run-zzzzzzzz/trace")[0] == 400
    assert request(server, "GET", "/api/runs/..%2f..%2fsecret/trace")[0] == 404
    assert request(server, "GET", "/api/runs/run-12345678/trace")[0] == 404


def read_sse(srv: ReproLabServer, run_id: str) -> list[tuple[str, Any]]:
    conn = http.client.HTTPConnection("127.0.0.1", srv.port, timeout=10)
    conn.request("GET", f"/api/runs/{run_id}/events")
    resp = conn.getresponse()
    assert resp.status == 200
    assert resp.getheader("Content-Type", "").startswith("text/event-stream")
    messages: list[tuple[str, Any]] = []
    event = None
    while True:
        line = resp.readline()
        if not line:
            break
        text = line.decode("utf-8").rstrip("\n")
        if text.startswith(":"):
            messages.append(("ping", None))
        elif text.startswith("event: "):
            event = text[len("event: ") :]
        elif text.startswith("data: "):
            messages.append((event or "", json.loads(text[len("data: ") :])))
    conn.close()
    return messages


def test_sse_streams_live_run_in_order(server: ReproLabServer, pipeline: FakePipeline) -> None:
    pipeline.release.clear()
    status, data = start_run(server)
    run_id = data["run_id"]
    # подключаемся, пока прогон идёт; отпускаем его позже, чтобы проверить tail и heartbeat
    threading.Timer(0.5, pipeline.release.set).start()
    messages = read_sse(server, run_id)

    assert ("ping", None) in messages
    events = [m for m in messages if m[0] != "ping"]
    assert events[-1] == ("end", {})
    trace = [payload["event"] for kind, payload in events if kind == "trace"]
    assert trace == [
        "run_started",
        "stage_started",
        "stage_completed",
        "stage_started",
        "stage_completed",
        "scored",
        "run_finished",
    ]
    assert all(kind in ("trace", "end") for kind, _ in events)


def test_sse_replays_finished_run(server: ReproLabServer) -> None:
    run_id = start_run(server)[1]["run_id"]
    wait_finished(server)
    messages = read_sse(server, run_id)
    assert messages[0][1]["event"] == "run_started"
    assert messages[-2][1]["event"] == "run_finished"
    assert messages[-1] == ("end", {})


def test_sse_ends_for_abandoned_run(server: ReproLabServer, tmp_path: Path) -> None:
    run_dir = tmp_path / "runs" / "run-abcdef01"
    run_dir.mkdir(parents=True)
    (run_dir / "trace.jsonl").write_text('{"event": "run_started", "data": {}}', "utf-8")
    messages = read_sse(server, "run-abcdef01")
    assert messages == [("trace", {"event": "run_started", "data": {}}), ("end", {})]


def test_crashing_pipeline_still_finishes(tmp_path: Path, demo_dir: Path) -> None:
    def boom(state: RunState, tracer: Tracer) -> RunState:
        tracer.emit(None, "run_started")
        raise RuntimeError("kaboom")

    srv = make_server(
        "127.0.0.1",
        0,
        runs_dir=tmp_path / "runs",
        demo_dir=demo_dir,
        pipeline=boom,
        docker_check=lambda: False,
        quiet=True,
        poll_s=0.02,
    )
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        run_id = start_run(srv)[1]["run_id"]
        wait_finished(srv)
        trace = request(srv, "GET", f"/api/runs/{run_id}/trace")[1]
        assert [r["event"] for r in trace] == ["run_started", "run_error", "run_finished"]
        assert trace[-1]["data"] == {"failed_stage": "server"}
    finally:
        srv.shutdown()
        srv.server_close()


def test_make_server_refuses_remote_host() -> None:
    with pytest.raises(ValueError):
        make_server("0.0.0.0", 0)


# --- contract v2: validation, queue, compare, summary, report ------------------------------


def _claim(**extra: Any) -> dict[str, Any]:
    return {"description": "acc", "metric": "acc", "value": 81.5, **extra}


@pytest.mark.parametrize(
    "extra",
    [
        {"claims": [_claim()] * 21},
        {"claims": [_claim(pattern=r"(\d+)(\d+)")]},
        {"claims": [_claim(pattern=r"no group")]},
        {"claims": [_claim(pattern="(" * 3)]},
        {"claims": [_claim(pattern="(" + "a" * 250 + ")")]},
        {"claims": "nope"},
        {"command": ["x"] * 21},
        {"command": ["x" * 201]},
        {"workdir": "../outside"},
        {"workdir": "/abs"},
        {"time_limit_s": 59},
        {"time_limit_s": 7201},
        {"mode": "fast"},
        {"paper_path": "C:/Users/secret.pdf"},
        {"gpu_budget_hours": -1},
    ],
)
def test_post_v2_validation(server: ReproLabServer, pipeline: FakePipeline, extra: Any) -> None:
    status, data = start_run(server, **extra)
    assert status == 400
    assert isinstance(data["error"], str) and data["error"]
    assert "secret" not in data["error"] and "aaaa" not in data["error"]
    assert pipeline.calls == []


def test_post_v2_fields_reach_pipeline(server: ReproLabServer, pipeline: FakePipeline) -> None:
    status, _ = start_run(
        server,
        mode="naive",
        claims=[_claim(pattern=r"acc=(\d+\.\d+)", scale=100)],
        command=["python", "train.py"],
        workdir="./gcn",
        time_limit_s=600,
        unknown_field=1,
    )
    assert status == 202
    wait_finished(server)
    run_input = pipeline.calls[0].input
    assert run_input.mode == "naive"
    assert run_input.claims[0].id == "c1" and run_input.claims[0].scale == 100
    assert run_input.command == ["python", "train.py"] and run_input.workdir == "gcn"
    assert run_input.time_limit_s == 600 and run_input.paper_path is None


def _wait_running(srv: ReproLabServer) -> None:
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        if any(item["status"] == "running" for item in srv.queue_snapshot()):
            return
        time.sleep(0.01)
    raise AssertionError("run did not start")


def test_queue_fifo_order_and_snapshot(server: ReproLabServer, pipeline: FakePipeline) -> None:
    pipeline.release.clear()
    first = start_run(server)[1]
    _wait_running(server)
    second = start_run(server, mode="naive")[1]
    third = start_run(server, arxiv_id="1609.02907")[1]
    assert (first["position"], second["position"], third["position"]) == (0, 1, 2)

    status, queue, _ = request(server, "GET", "/api/queue")
    assert status == 200
    assert queue == [
        {"run_id": first["run_id"], "repo_url": REPO, "mode": "repair", "position": 0,
         "status": "running"},
        {"run_id": second["run_id"], "repo_url": REPO, "mode": "naive", "position": 1,
         "status": "queued"},
        {"run_id": third["run_id"], "repo_url": REPO, "mode": "repair", "position": 2,
         "status": "queued"},
    ]  # fmt: skip
    # поставленный в очередь, но ещё не начатый прогон уже «существует» для trace/SSE
    assert request(server, "GET", f"/api/runs/{third['run_id']}/trace")[:2] == (200, [])

    pipeline.release.set()
    wait_finished(server)
    assert [s.run_id for s in pipeline.calls] == [
        first["run_id"],
        second["run_id"],
        third["run_id"],
    ]
    assert request(server, "GET", "/api/queue")[1] == []


def test_queue_full_returns_429(server: ReproLabServer, pipeline: FakePipeline) -> None:
    pipeline.release.clear()
    assert start_run(server)[0] == 202
    _wait_running(server)
    for _ in range(10):
        assert start_run(server)[0] == 202
    status, data = start_run(server)
    assert (status, data) == (429, {"error": "queue full"})
    status, data, _ = request(server, "POST", "/api/compare", {"repo_url": REPO}, JSON)
    assert (status, data) == (429, {"error": "queue full"})
    assert request(server, "GET", "/api/health")[1]["queue_length"] == 10
    pipeline.release.set()
    wait_finished(server)
    assert len(pipeline.calls) == 11


def test_compare_pairs_naive_then_repair(
    server: ReproLabServer, pipeline: FakePipeline, tmp_path: Path
) -> None:
    body = {"repo_url": REPO, "claims": [_claim()], "time_limit_s": 300}
    status, data, _ = request(server, "POST", "/api/compare", body, JSON)
    assert status == 202
    naive_id, repair_id = data["naive_run_id"], data["repair_run_id"]
    assert set(data) == {"naive_run_id", "repair_run_id"} and naive_id != repair_id
    wait_finished(server)

    assert [(s.run_id, s.input.mode) for s in pipeline.calls] == [
        (naive_id, "naive"),
        (repair_id, "repair"),
    ]
    assert pipeline.calls[0].input.claims == pipeline.calls[1].input.claims
    assert pipeline.calls[1].input.time_limit_s == 300
    for run_id in (naive_id, repair_id):
        pairing = json.loads((tmp_path / "runs" / run_id / "compare.json").read_text("utf-8"))
        assert pairing == {"naive": naive_id, "repair": repair_id}

    runs = {r["run_id"]: r for r in request(server, "GET", "/api/runs")[1]}
    assert runs[naive_id]["compare_with"] == repair_id
    assert runs[repair_id]["compare_with"] == naive_id
    assert runs[naive_id]["mode"] == "naive" and runs[repair_id]["mode"] == "repair"


def test_compare_rejects_mode_and_bad_input(server: ReproLabServer, pipeline: FakePipeline) -> None:
    for body in ({"repo_url": REPO, "mode": "naive"}, {"repo_url": "https://evil.com/a/b"}):
        status, data, _ = request(server, "POST", "/api/compare", body, JSON)
        assert status == 400 and data["error"]
    status, _, _ = request(
        server, "POST", "/api/compare", {"repo_url": REPO}, {**JSON, "Origin": "https://x.y"}
    )
    assert status == 403
    assert pipeline.calls == []


def test_summarize_run_v2_fields() -> None:
    def rec(event: str, **data: Any) -> dict[str, Any]:
        return {"ts": "2026-01-01T00:00:00.000+00:00", "event": event, "data": data}

    records = [
        rec("run_started", repo_url=REPO, mode="naive"),
        rec("attempt_started", number=1),
        rec("fix_applied", number=1, changes=["python 3.11 -> 3.7: wheels"]),
        rec("attempt_started", number=2),
        rec("fix_applied", number=2, changes=["numpy==1 -> numpy>=2 (required by tf==1)", 5]),
        rec("attempt_started", number=3),
        rec("fix_applied", number=3, changes="required by"),  # не список — игнорируется
        rec("claims_loaded", source="user", claims=[{}, {}, {}]),
        rec("claim_checked", claim_id="c1", status="pass"),
        rec("claim_checked", claim_id="c2", status="fail"),
        rec("scored", level=4, total=0.7),
        rec("run_finished", failed_stage=None),
    ]
    summary = summarize_run("run-00000001", records)
    assert summary["mode"] == "naive"
    assert summary["attempts"] == 3
    assert summary["author_fixes"] == 1
    assert (summary["claims_passed"], summary["claims_total"]) == (1, 2)
    assert summary["level"] == 4 and summary["finished"] is True

    # прогон остановился до Validator: знаменатель — загруженные claims
    early = summarize_run("run-00000002", records[:8])
    assert (early["claims_passed"], early["claims_total"]) == (0, 3)
    assert summarize_run("run-00000003", [])["mode"] is None


def test_report_endpoint_csp_and_file(
    server: ReproLabServer, pipeline: FakePipeline, tmp_path: Path
) -> None:
    run_id = start_run(server)[1]["run_id"]
    wait_finished(server)
    report_file = tmp_path / "runs" / run_id / "report.html"
    assert report_file.is_file()

    status, body, resp = request(server, "GET", f"/api/runs/{run_id}/report")
    assert status == 200
    assert resp.getheader("Content-Type") == "text/html; charset=utf-8"
    assert resp.getheader("Content-Security-Policy") == (
        "default-src 'none'; style-src 'unsafe-inline'"
    )
    assert resp.getheader("X-Content-Type-Options") == "nosniff"
    assert body == report_file.read_bytes()
    assert b"Generated by ReproLab" in body
    assert request(server, "GET", "/api/runs/run-zzzzzzzz/report")[0] == 400
    assert request(server, "GET", "/api/runs/run-12345678/report")[0] == 404


def test_report_endpoint_escapes_trace_text(server: ReproLabServer, tmp_path: Path) -> None:
    run_dir = tmp_path / "runs" / "run-0badc0de"
    run_dir.mkdir(parents=True)
    records = [
        {"event": "run_started", "data": {"repo_url": REPO}},
        {"event": "attempt_started", "data": {"number": 1, "python_version": "3.11"}},
        {"event": "attempt_failed", "data": {"number": 1, "error": "ERROR <script>x()</script>"}},
    ]
    (run_dir / "trace.jsonl").write_text("\n".join(json.dumps(r) for r in records), "utf-8")
    status, body, resp = request(server, "GET", "/api/runs/run-0badc0de/report")
    assert status == 200 and resp.getheader("Content-Security-Policy")
    assert b"<script" not in body and b"&lt;script&gt;" in body
    assert not (run_dir / "report.html").exists()  # на лету, файл не пишем


def test_build_agents_is_defensive(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import reprolab.agents as agents

    seen: list[tuple[Path, str]] = []

    def old_style(workspace: Path = Path("workspace")) -> list[Any]:
        seen.append((workspace, "old"))
        return []

    def new_style(workspace: Path = Path("workspace"), mode: str = "repair") -> list[Any]:
        seen.append((workspace, mode))
        return []

    monkeypatch.setattr(agents, "default_pipeline", old_style)
    assert build_agents(tmp_path, "repair") == []
    with pytest.raises(RuntimeError, match="naive"):
        build_agents(tmp_path, "naive")
    with pytest.raises(RuntimeError, match="memory"):
        build_agents(tmp_path, "repair", memory="8g")
    monkeypatch.setattr(agents, "default_pipeline", new_style)
    build_agents(tmp_path, "naive")
    with pytest.raises(RuntimeError, match="cpus"):
        build_agents(tmp_path, "naive", cpus=2.0)
    assert seen == [(tmp_path, "old"), (tmp_path, "naive")]

    def with_limits(
        workspace: Path, mode: str = "repair", *, memory: str | None = None, cpus: Any = None
    ) -> list[Any]:
        seen.append((workspace, f"{mode}:{memory}:{cpus}"))
        return []

    monkeypatch.setattr(agents, "default_pipeline", with_limits)
    build_agents(tmp_path, "naive", memory="8g", cpus=3.0)
    assert seen[-1] == (tmp_path, "naive:8g:3.0")


def test_summary_recomputes_old_l5_with_unchecked_claims() -> None:
    from reprolab.server import summarize_run

    recs = [
        {"event": "run_started", "data": {"repo_url": "https://github.com/a/b"}},
        {"event": "claim_checked", "data": {"status": "pass"}},
        {"event": "claim_checked", "data": {"status": "not_run"}},
        {"event": "scored", "data": {"level": 5, "total": 0.5}},
        {"event": "run_finished", "data": {}},
    ]
    s = summarize_run("run-00000000", recs)
    assert s["level"] == 4 and s["level5_partial"] is True
    assert (s["claims_passed"], s["claims_total"]) == (1, 2)


def test_summary_keeps_scored_level5_partial() -> None:
    from reprolab.server import summarize_run

    recs = [
        {"event": "claim_checked", "data": {"status": "pass"}},
        {"event": "claim_checked", "data": {"status": "fail"}},
        {"event": "scored", "data": {"level": 4, "level5_partial": True, "total": 0.6}},
        {"event": "run_finished", "data": {}},
    ]
    s = summarize_run("run-00000001", recs)
    assert s["level"] == 4 and s["level5_partial"] is True


@pytest.mark.parametrize(
    ("statuses", "expected"),
    [
        (["pass", "pass"], (5, False)),
        (["pass", "not_run"], (4, True)),
        (["fail", "not_run"], (4, False)),
        ([], (4, False)),
    ],
)
def test_one_pyramid_rule_for_report_server_and_bench(
    statuses: list[str], expected: tuple[int, bool]
) -> None:
    from reprolab.report import _level, digest_trace
    from reprolab.taxonomy import effective_level

    # старый trace: scorer записал L5 по прежнему правилу
    records: list[dict[str, Any]] = [
        {
            "agent": "results_validator",
            "event": "claim_checked",
            "data": {"claim_id": f"c{i}", "status": s},
        }
        for i, s in enumerate(statuses)
    ]
    records.append({"agent": "scorer", "event": "scored", "data": {"level": 5, "total": 1.0}})
    from_server = summarize_run("run-x", records)
    assert (from_server["level"], from_server["level5_partial"]) == expected
    assert _level(digest_trace(records), {}) == expected
    assert effective_level(5, records) == expected
