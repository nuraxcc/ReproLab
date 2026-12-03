import json
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

import reprolab.server as server_mod
from reprolab.bench import (
    RUNS_FILE,
    SuiteEntry,
    build_results,
    import_runs,
    latest_records,
    load_suite,
    read_records,
    run_input_for,
    run_suite,
    write_results,
)
from reprolab.cli import app
from reprolab.state import RunInput

TRACES = Path(__file__).parent / "fixtures" / "traces"
SUITE = """\
version: 0
selected:
  - id: aaa
    repo: https://github.com/x/aaa
    paper: {title: "Paper A", arxiv: "1609.02907"}
    command: ["python", "train.py"]
    workdir: sub
    claims:
      - {id: a1, metric: acc, value: 81.5, unit: "%", source: "Table 2", pattern: "acc= ([0-9.]+)", scale: 100}
      - {id: a2, metric: f1, value: 70.0}
  - id: bbb
    repo: https://github.com/x/bbb
    paper: {title: "Paper B"}
reserve:
  - {id: zzz, repo: https://github.com/x/zzz}
"""  # noqa: E501


@pytest.fixture
def suite(tmp_path: Path) -> Path:
    path = tmp_path / "suite.yaml"
    path.write_text(SUITE, encoding="utf-8")
    return path


def write_trace(run_dir: Path, mode: str | None, level: int | None, **extra: Any) -> Path:
    """Synthetic finished trace: run_started, optional events, scored, run_finished."""
    run_dir.mkdir(parents=True, exist_ok=True)
    started: dict[str, Any] = {"repo_url": extra.pop("repo", "https://github.com/x/aaa")}
    if mode is not None:
        started["mode"] = mode
    events = [("run_started", None, started), *extra.pop("events", [])]
    events += [("scored", "scorer", {"level": level}), ("run_finished", None, {})]
    lines = []
    for i, (event, agent, data) in enumerate(events):
        ts = f"2026-11-26T09:00:{i:02d}.000+00:00"
        rec = {"ts": ts, "run_id": run_dir.name, "agent": agent, "event": event, "data": data}
        lines.append(json.dumps(rec))
    (run_dir / "trace.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return run_dir


def test_load_suite_and_run_input(suite: Path) -> None:
    entries = load_suite(suite)
    assert [e.id for e in entries] == ["aaa", "bbb"]
    a = entries[0]
    assert a.arxiv == "1609.02907" and a.title == "Paper A" and a.workdir == "sub"
    explicit = run_input_for(a, "naive", explicit=True)
    assert explicit.mode == "naive" and explicit.command == ["python", "train.py"]
    assert [c.id for c in explicit.claims] == ["a1", "a2"]
    assert explicit.claims[0].scale == 100 and explicit.claims[0].description == "acc (Table 2)"
    implicit = run_input_for(a, "repair", explicit=False)
    assert implicit.claims == [] and implicit.command is None


def test_load_suite_rejects_duplicates(tmp_path: Path) -> None:
    path = tmp_path / "dup.yaml"
    path.write_text("selected:\n  - id: a\n    repo: r\n  - id: a\n    repo: r\n", "utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        load_suite(path)


def test_run_suite_continues_on_failure_and_resumes(tmp_path: Path) -> None:
    entries = [
        SuiteEntry("aaa", "https://github.com/x/aaa"),
        SuiteEntry("bbb", "https://github.com/x/bbb"),
    ]  # noqa: E501
    out = tmp_path / "results" / "t"
    calls: list[tuple[str, str]] = []
    fail = {"bbb"}

    def run_fn(inp: RunInput) -> tuple[str, Path, int | None]:
        name = inp.repo_url.rsplit("/", 1)[-1]
        calls.append((name, inp.mode))
        if name in fail:
            raise RuntimeError("boom")
        return f"run-{len(calls)}", tmp_path / f"run-{len(calls)}", 2

    recs = run_suite(
        entries, ["naive", "repair"], 1, out, run_fn, explicit=False, echo=lambda s: None
    )
    assert [r["status"] for r in recs] == ["finished", "finished", "error", "error"]
    assert recs[2]["error"] == "RuntimeError: boom"
    with pytest.raises(ValueError, match="--resume"):
        run_suite(entries, ["naive"], 1, out, run_fn, explicit=False, echo=lambda s: None)

    fail.clear()
    calls.clear()
    run_suite(entries, ["naive", "repair"], 1, out, run_fn, explicit=False, resume=True,
              echo=lambda s: None)  # fmt: skip
    assert calls == [("bbb", "naive"), ("bbb", "repair")]
    latest = latest_records(read_records(out))
    assert all(r["status"] == "finished" for r in latest.values()) and len(latest) == 4


def test_results_paired_rq1_and_rendering(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    out = tmp_path / "results" / "x"
    fix = ("fix_applied", "env_builder", {"number": 1, "changes": ["a -> b (required by c)"]})
    llm = ("fix_applied", "env_builder", {"number": 2, "changes": ["llm"], "source": "llm"})
    attempt = ("attempt_started", "env_builder", {"number": 1})
    levels = {"r1": (1, 2), "r2": (1, 3), "r3": (0, 2), "r4": (2, 2), "r5": (None, 1)}
    for sid, (naive, repair) in levels.items():
        url = f"https://github.com/x/{sid}"
        for mode, level in (("naive", naive), ("repair", repair)):
            evs = [attempt, fix] if mode == "repair" else [attempt]
            if sid == "r2" and mode == "repair":
                evs = [attempt, fix, llm]
            d = write_trace(runs / f"run-{sid}-{mode}", mode, level, repo=url, events=evs)
            rec = {"id": sid, "repo": url, "mode": mode, "repeat": 1, "run_id": d.name,
                   "run_dir": d.as_posix(), "status": "finished", "paper": f"P {sid}"}  # fmt: skip
            out.mkdir(parents=True, exist_ok=True)
            with (out / RUNS_FILE).open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
    res = build_results(out, n_boot=500)
    assert res["n_repos"] == 5 and res["rq1"]["n_pairs"] == 5
    l2 = res["rq1"]["thresholds"]["L2"]
    assert l2["naive"]["k"] == 1 and l2["repair"]["k"] == 4
    assert (l2["b_naive_only"], l2["c_repair_only"]) == (0, 3)
    assert l2["p_value"] == pytest.approx(0.25)
    assert l2["diff"] == pytest.approx(0.6)
    assert res["level_distribution"]["naive"]["none"] == 1
    assert res["fixes"]["rule_fix_events"] == 5 and res["fixes"]["llm_fix_events"] == 1
    assert res["fixes"]["successful_repairs"] == 4
    assert res["fixes"]["successful_repairs_without_llm"]["k"] == 3
    assert res["fixes"]["author_pin_fixes"] == 5
    write_results(out, n_boot=500)
    md = (out / "summary.md").read_text(encoding="utf-8")
    assert "N = 5 repositories" in md and "below the 30" in md
    assert "<!-- reprolab:results:begin -->" in md and "p = 0.25" in md
    assert "| P r1 | x/r1 | L1 | L2 |" in md
    csv_lines = (out / "summary.csv").read_text(encoding="utf-8").splitlines()
    assert len(csv_lines) == 11 and csv_lines[0].startswith("id,paper,repo,mode")
    assert json.loads((out / "summary.json").read_text(encoding="utf-8"))["n_runs"] == 10


def test_results_without_pairs_and_old_l5_is_partial(tmp_path: Path) -> None:
    out = tmp_path / "res"
    run = tmp_path / "runs" / "run-94b8dfa7"
    run.mkdir(parents=True)
    (run / "trace.jsonl").write_bytes((TRACES / "run-94b8dfa7" / "trace.jsonl").read_bytes())
    imported = import_runs(
        tmp_path / "runs", out, [SuiteEntry("gcn", "https://github.com/tkipf/gcn")]
    )
    assert imported[0]["id"] == "gcn" and imported[0]["mode"] == "repair"
    res = build_results(out)
    assert res["rq1"]["n_pairs"] == 0 and "not computable" in res["rq1"]["note"]
    run_sum = res["repos"][0]["runs"]["repair"]
    # trace записан со старым правилом (scored.level = 5), пересчёт даёт L4 + partial
    assert run_sum["level"] == 4 and run_sum["level5_partial"]
    assert run_sum["level_label"] == "L4 · L5 partial (1/3 claims passed)"
    assert res["level_distribution"]["repair"]["L4"] == 1
    md = write_results(out) and (out / "summary.md").read_text(encoding="utf-8")
    assert "RQ1: not computed" in md and "imported from existing run directories" in md


def test_results_missing_run_dir_is_reported(tmp_path: Path) -> None:
    out = tmp_path / "res"
    out.mkdir()
    rec = {"id": "a", "mode": "repair", "repeat": 1, "status": "finished", "run_dir": "nope/run-1"}
    (out / RUNS_FILE).write_text(json.dumps(rec) + "\n", encoding="utf-8")
    res = build_results(out)
    assert res["n_repos"] == 0 and res["missing"] == ["a/repair: nope/run-1"]


# --- CLI -----------------------------------------------------------------------------------


runner = CliRunner()


def test_cli_bench_and_results(
    tmp_path: Path, suite: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[str] = []
    suites: list[Any] = []

    def fake_build_agents(workspace: Path, mode: str = "repair", **kw: Any) -> list[Any]:
        seen.append(mode)
        suites.append(kw.get("benchmarks_path"))
        return []

    monkeypatch.setattr(server_mod, "build_agents", fake_build_agents)
    out = tmp_path / "results" / "r"
    args = ["bench", "--suite", str(suite), "--out", str(out), "--runs-dir",
            str(tmp_path / "runs"), "--only", "aaa", "--skip-docker-check"]  # fmt: skip
    result = runner.invoke(app, args)
    assert result.exit_code == 0, result.output
    assert seen == ["naive", "repair"]
    recs = read_records(out)
    assert [r["mode"] for r in recs] == ["naive", "repair"]
    assert all(r["status"] == "finished" for r in recs)
    # агенты читают запись репо из этого suite целиком (std, data, repeats, команды claim)
    assert suites == [suite.resolve(), suite.resolve()]
    again = runner.invoke(app, [*args, "--resume"])
    assert again.exit_code == 0 and "done, skipped" in again.output
    assert runner.invoke(app, args).exit_code == 2

    res = runner.invoke(app, ["results", str(out)])
    assert res.exit_code == 0, res.output
    assert (out / "summary.md").exists() and (out / "summary.csv").exists()


def test_cli_bench_validates_input(tmp_path: Path, suite: Path) -> None:
    base = ["bench", "--suite", str(suite), "--out", str(tmp_path / "o")]
    assert runner.invoke(app, [*base, "--modes", "naive,magic"]).exit_code == 2
    assert runner.invoke(app, [*base, "--only", "nope"]).exit_code == 2
    assert runner.invoke(app, ["results", str(tmp_path / "empty")]).exit_code == 2


def test_cli_bench_import(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    write_trace(runs / "run-old", None, 1)
    write_trace(runs / "run-new", "repair", 2)
    (runs / "run-unfinished").mkdir()
    (runs / "run-unfinished" / "trace.jsonl").write_text(
        json.dumps({"ts": "2026-11-26T10:00:00+00:00", "run_id": "u", "agent": None,
                    "event": "run_started", "data": {"repo_url": "https://github.com/x/aaa"}})
        + "\n",
        encoding="utf-8",
    )  # fmt: skip
    out = tmp_path / "results" / "pilot"
    result = runner.invoke(app, ["bench-import", "--out", str(out), "--runs-dir", str(runs)])
    assert result.exit_code == 0, result.output
    (rec,) = read_records(out)
    # обе завершённые — repair (старая без mode); берём самую позднюю, незавершённую пропускаем
    assert rec["run_id"] in ("run-old", "run-new") and rec["mode"] == "repair"
    assert (
        runner.invoke(app, ["bench-import", "--out", str(out), "--runs-dir", str(runs)]).exit_code
        == 2
    )  # noqa: E501


def test_cli_bench_refuses_without_docker(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # регрессия: Docker был выключен, и bench записал 5 ложных L0
    monkeypatch.setattr("reprolab.sandbox.DockerSandbox.available", lambda self: False)
    suite = tmp_path / "s.yaml"
    suite.write_text("selected:\n  - id: aaa\n    repo: https://github.com/a/b\n", encoding="utf-8")
    out = tmp_path / "o"
    result = CliRunner().invoke(app, ["bench", "--suite", str(suite), "--out", str(out)])
    assert result.exit_code == 2
    assert not (out / "runs.jsonl").exists()


def test_cli_bench_docker_lost_mid_run_is_error(
    tmp_path: Path, suite: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Docker доступен на старте, затем пропадает: прогоны пишутся как error, не как L0,
    # чтобы --resume их повторил
    calls = iter([True, False, False, False, False, False])
    monkeypatch.setattr("reprolab.sandbox.DockerSandbox.available", lambda self: next(calls))
    monkeypatch.setattr(server_mod, "build_agents", lambda workspace, mode="repair", **_: [])
    out = tmp_path / "results" / "r"
    args = ["bench", "--suite", str(suite), "--out", str(out), "--runs-dir",
            str(tmp_path / "runs"), "--only", "aaa"]  # fmt: skip
    result = runner.invoke(app, args)
    assert result.exit_code == 0, result.output
    recs = read_records(out)
    assert recs and all(r["status"] == "error" for r in recs)
    assert "Docker" in recs[0]["error"]


def test_bench_stops_without_recording_when_disk_is_low(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import reprolab.cli as cli_mod
    import reprolab.server as server_mod
    from reprolab.cli import app

    monkeypatch.setattr(server_mod, "build_agents", lambda workspace, mode="repair", **_: [])
    monkeypatch.setattr(cli_mod, "free_disk_gb", lambda path: 3.0)
    suite = tmp_path / "suite.yaml"
    suite.write_text(
        "selected:\n  - id: a\n    repo: https://github.com/x/a\n"
        "  - id: b\n    repo: https://github.com/x/b\n",
        encoding="utf-8",
    )
    out = tmp_path / "res"
    res = CliRunner().invoke(
        app,
        [
            "bench", "--suite", str(suite), "--modes", "naive", "--out", str(out),
            "--runs-dir", str(tmp_path / "runs"), "--skip-docker-check", "--min-free-gb", "15",
        ],
    )  # fmt: skip
    assert "bench stopped: only 3.0 GB free" in res.output
    # пара не записана — --resume выполнит её, когда место освободят
    assert not (out / "runs.jsonl").exists() or (out / "runs.jsonl").read_text("utf-8") == ""


def test_execute_run_removes_run_images_unless_kept(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, removed_images: list[str]
) -> None:
    import reprolab.server as server_mod
    from reprolab.cli import execute_run

    monkeypatch.setattr(server_mod, "build_agents", lambda workspace, mode="repair", **_: [])
    inp = RunInput(repo_url="https://github.com/x/a")
    state, _, _ = execute_run(inp, out=tmp_path, workspace=tmp_path, memory="4g", cpus=1.0)
    assert removed_images == [state.run_id]
    execute_run(inp, out=tmp_path, workspace=tmp_path, memory="4g", cpus=1.0, keep_images=True)
    assert removed_images == [state.run_id]


def test_suite_entry_reaches_agents_with_std_command_data_and_repeats() -> None:
    """The 30-repo suite: agents read the full entry, nothing is dropped on the way."""
    from reprolab.agents.experiment_runner import resolve_repeats
    from reprolab.agents.paper_parser import PaperParser, find_benchmark_entry
    from reprolab.state import RunState
    from reprolab.tracing import Tracer

    suite = Path("benchmarks/reprolab-30.yaml").resolve()
    entry = find_benchmark_entry("https://github.com/Tiiiger/SGC", suite)
    assert entry is not None
    state = RunState(input=RunInput(repo_url="https://github.com/Tiiiger/SGC"))
    parsed = PaperParser(benchmarks_path=suite).run(state, Tracer("t"))
    assert parsed.paper is not None
    claims = {c.id: c for c in parsed.paper.claims}
    yaml_claims = {c["id"]: c for c in entry["claims"]}
    assert set(claims) == set(yaml_claims)
    for cid, raw in yaml_claims.items():
        if "std" in raw:
            assert claims[cid].std == float(raw["std"])
        if "command" in raw:
            assert claims[cid].command == raw["command"]
    assert resolve_repeats(state, entry) >= 1


def test_mcnemar_pairs_use_the_same_repeat(tmp_path: Path) -> None:
    out = tmp_path / "res"
    runs = tmp_path / "runs"
    recs = [
        # naive #1 упал внутри стенда, naive #2 и оба repair завершились
        {"id": "aaa", "mode": "naive", "repeat": 1, "status": "error", "error": "x"},
        {"id": "aaa", "mode": "naive", "repeat": 2, "status": "finished",
         "run_dir": str(write_trace(runs / "n2", "naive", 1))},
        {"id": "aaa", "mode": "repair", "repeat": 1, "status": "finished",
         "run_dir": str(write_trace(runs / "r1", "repair", 4))},
        {"id": "aaa", "mode": "repair", "repeat": 2, "status": "finished",
         "run_dir": str(write_trace(runs / "r2", "repair", 2))},
    ]  # fmt: skip
    out.mkdir()
    (out / RUNS_FILE).write_text("".join(json.dumps(r) + "\n" for r in recs), encoding="utf-8")
    res = build_results(out, n_boot=50)
    (repo,) = res["repos"]
    # пара — повтор 2 обоих режимов, а не naive #2 + repair #1
    assert repo["runs"]["repair"]["run_id"] == "r2"
    assert res["rq1"]["n_pairs"] == 1
