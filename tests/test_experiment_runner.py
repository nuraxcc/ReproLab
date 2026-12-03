import shlex
import subprocess
import sys
from pathlib import Path

import pytest

from reprolab.agents.experiment_runner import (
    ExperimentError,
    ExperimentRunner,
    extract_metrics,
    select_command,
    wrap_command,
)
from reprolab.agents.results_validator import ResultsValidator
from reprolab.sandbox import BuildRequest, BuildResult, ExecResult
from reprolab.schemas import (
    Claim,
    ClaimStatus,
    EnvAttempt,
    EnvSpec,
    PaperSpec,
    PyramidLevel,
    RepoSpec,
    RunCommand,
)
from reprolab.scoring import level_reached
from reprolab.state import RunInput, RunState
from reprolab.tracing import Tracer


class FakeSandbox:
    """Writes scripted output into the redirected log file, like the real container would."""

    def __init__(self, outputs: list[tuple[str, ExecResult]]) -> None:
        self.outputs = outputs
        self.calls: list[tuple[list[str], float, bool, Path | None]] = []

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
        self.calls.append((cmd, timeout, network, out_dir))
        text, result = self.outputs.pop(0)
        if out_dir is not None and cmd[:2] == ["sh", "-c"]:
            log_name = cmd[2].split(">", 1)[1].split()[0].rsplit("/", 1)[-1]
            (out_dir / log_name).write_text(text, encoding="utf-8")
        return result


CLAIMS = [
    Claim(
        id="cora",
        description="Cora",
        metric="test_accuracy",
        value=81.0,
        tolerance=0.5,
        pattern=r"Test Accuracy: ([0-9.]+)",
        scale=100,
    ),
    Claim(id="pubmed", description="Pubmed", metric="test_accuracy", value=78.9, tolerance=0.5),
]


def make_state(**inp: object) -> RunState:
    inp.setdefault("repeats", 1)
    return RunState(
        run_id="run-x",
        input=RunInput(repo_url="https://github.com/Tiiiger/SGC", **inp),
        paper=PaperSpec(title="SGC", claims=CLAIMS),
        repo=RepoSpec(
            url="https://github.com/Tiiiger/SGC",
            entrypoints=["citation.py"],
            commands=[RunCommand(command=["python", "citation.py"])],
        ),
        env=EnvSpec(
            image="img",
            imports_ok=True,
            attempts=[EnvAttempt(number=1, python_version="3.11", succeeded=True)],
        ),
    )


OUTPUT = (
    "epoch 1\nValidation Accuracy: 0.8000 Test Accuracy: 0.7000\n"
    "Validation Accuracy: 0.8100 Test Accuracy: 0.8100\ndone\n"
)


def test_wrap_command_quotes_workdir_and_keeps_argv() -> None:
    wrapped = wrap_command(["python", "a b.py", "$(rm -rf /)"], "my dir; rm", "/out/x.log")
    assert wrapped[:2] == ["sh", "-c"]
    assert wrapped[2] == f'cd {shlex.quote("my dir; rm")} && exec "$@" > /out/x.log 2>&1'
    assert wrapped[3:] == ["sh", "python", "a b.py", "$(rm -rf /)"]
    assert wrap_command(["python"], None, None) == ["sh", "-c", 'exec "$@"', "sh", "python"]


@pytest.mark.skipif(sys.platform == "win32", reason="needs a POSIX sh")
def test_wrap_command_runs_in_real_sh(tmp_path: Path) -> None:
    sub = tmp_path / "d ir"
    sub.mkdir()
    out = subprocess.run(
        wrap_command(["sh", "-c", 'pwd; echo "$1"', "x", "a;b"], str(sub), None),
        capture_output=True,
        text=True,
        check=True,
    ).stdout.splitlines()
    assert out == [str(sub), "a;b"]


def test_extract_metrics_last_match_with_scale() -> None:
    tracer = Tracer("t")
    metrics = extract_metrics(OUTPUT, CLAIMS, tracer, "experiment_runner")
    assert metrics == {"test_accuracy": 81.0}
    (found,) = [e["data"] for e in tracer.events if e["event"] == "metric_found"]
    assert found["raw"] == "0.8100" and found["claim_id"] == "cora"
    assert "Test Accuracy: 0.8100" in found["line"]


def test_smoke_timeout_counts_as_ok_and_full_run_completes(tmp_path: Path) -> None:
    sandbox = FakeSandbox(
        [
            ("epoch 1\n", ExecResult(exit_code=-1, duration_s=60, timed_out=True)),
            (OUTPUT, ExecResult(exit_code=0, duration_s=12.5)),
        ]
    )
    tracer = Tracer("run-x", tmp_path / "run-x" / "trace.jsonl")
    state = ExperimentRunner(sandbox, smoke_timeout_s=60).run(make_state(time_limit_s=600), tracer)

    (run,) = state.runs
    assert run.smoke_ok and run.completed and not run.budget_scaled
    assert run.metrics == {"test_accuracy": 81.0}
    assert run.claim_ids == ["cora"]  # pubmed без pattern прогоном не покрыт
    assert Path(run.log_path or "").read_text(encoding="utf-8") == OUTPUT
    smoke_call, full_call = sandbox.calls
    assert smoke_call[1] == 60 and full_call[1] == pytest.approx(600, abs=5)
    assert not smoke_call[2] and not full_call[2]  # сеть выключена
    assert full_call[3] == tmp_path / "run-x" / "out"

    names = [e["event"] for e in tracer.events]
    assert names[:2] == ["smoke_started", "smoke_finished"]
    assert "experiment_log" in names and names[-2:] == ["experiment_finished", "metric_summary"]
    for e in tracer.events:
        if e["event"] == "experiment_log":
            assert 0 < len(e["data"]["lines"]) <= 20

    validated = ResultsValidator().run(state, tracer)
    assert [c.status for c in validated.claim_checks] == [ClaimStatus.PASS, ClaimStatus.NOT_RUN]
    # один claim не проверялся → не полный L5, а L4 + partial (правило pyramid.py)
    assert level_reached(validated) == (PyramidLevel.EXPERIMENT_COMPLETES, True)


def test_smoke_failure_keeps_partial_state(tmp_path: Path) -> None:
    sandbox = FakeSandbox([("Traceback\nImportError: boom\n", ExecResult(exit_code=1))])
    with pytest.raises(ExperimentError, match="boom") as info:
        ExperimentRunner(sandbox, runs_dir=tmp_path).run(make_state(), Tracer("t"))
    (run,) = info.value.state.runs
    assert not run.smoke_ok and run.exit_code == 1
    assert len(sandbox.calls) == 1


def test_full_run_timeout_is_budget_scaled(tmp_path: Path) -> None:
    sandbox = FakeSandbox(
        [
            ("", ExecResult(exit_code=0)),
            ("Test Accuracy: 0.5\n", ExecResult(exit_code=-1, timed_out=True, duration_s=600)),
        ]
    )
    tracer = Tracer("t")
    state = ExperimentRunner(sandbox, runs_dir=tmp_path).run(make_state(), tracer)
    (run,) = state.runs
    assert run.smoke_ok and not run.completed and run.budget_scaled
    finished = next(e["data"] for e in tracer.events if e["event"] == "experiment_finished")
    assert finished["timed_out"] and finished["exit_code"] is None
    # то, что урезанный прогон успел напечатать, сохраняется и судится как partial
    assert run.claim_values and not run.repeats_reduced


def test_gpu_sandbox_used_when_probe_succeeds(tmp_path: Path) -> None:
    # smoke тоже идёт на GPU: CUDA-only код (airbench) иначе падал на smoke в CPU-песочнице
    cpu = FakeSandbox([])
    gpu = FakeSandbox(
        [
            ("", ExecResult(exit_code=0)),
            ("", ExecResult(exit_code=0)),
            (OUTPUT, ExecResult(exit_code=0, duration_s=36)),
        ]
    )
    tracer = Tracer("t")
    state = ExperimentRunner(cpu, gpu_sandbox=gpu, runs_dir=tmp_path).run(make_state(), tracer)
    assert gpu.calls[0][0] == ["true"]
    assert cpu.calls == []
    assert state.runs[0].smoke_ok
    assert state.runs[0].gpu_hours == pytest.approx(0.01)
    smoke = next(e["data"] for e in tracer.events if e["event"] == "smoke_started")
    assert smoke["gpu"] is True


def test_requires_working_imports(tmp_path: Path) -> None:
    state = make_state()
    assert state.env is not None
    state = state.model_copy(update={"env": state.env.model_copy(update={"imports_ok": False})})
    with pytest.raises(RuntimeError, match="L2"):
        ExperimentRunner(FakeSandbox([]), runs_dir=tmp_path).run(state, Tracer("t"))


def test_select_command_priority() -> None:
    bench = {"command": ["python", "citation.py", "--tuned"], "workdir": "src"}
    state = make_state()
    assert select_command(state, None).command == ["python", "citation.py"]  # type: ignore[union-attr]
    picked = select_command(state, bench)
    assert picked is not None and (picked.command, picked.workdir, picked.source) == (
        ["python", "citation.py", "--tuned"],
        "src",
        "benchmark",
    )
    user = select_command(make_state(command=["python", "x.py"], workdir="sub"), bench)
    assert user is not None and (user.command, user.workdir, user.source) == (
        ["python", "x.py"],
        "sub",
        "user",
    )


def test_catastrophic_pattern_is_cut_off_by_timeout() -> None:
    import time

    from reprolab.agents.experiment_runner import find_last_match

    started = time.monotonic()
    found = find_last_match(r"(a+)+$", ["a" * 1999 + "b"], timeout_s=1.0)
    assert time.monotonic() - started < 10
    assert found.raw is None and "timed out" in (found.error or "")

    tracer = Tracer("t")
    claim = Claim(id="evil", description="x", metric="m", value=1.0, pattern=r"(a+)+$")
    assert extract_metrics("a" * 1999 + "b\n", [claim], tracer, "r", timeout_s=1.0) == {}
    (missing,) = [e["data"] for e in tracer.events if e["event"] == "metric_not_found"]
    assert "timed out" in missing["note"]


def test_long_lines_and_old_lines_are_skipped() -> None:
    from reprolab.agents.experiment_runner import MATCH_MAX_LINES, candidate_lines

    text = "Test Accuracy: 0.9\n" + "x" * 3000 + " Test Accuracy: 0.1\n"
    assert candidate_lines(text) == ["Test Accuracy: 0.9"]
    many = "\n".join(str(i) for i in range(MATCH_MAX_LINES + 10))
    assert candidate_lines(many)[0] == "10"


def _symlink_or_skip(link: Path, target: Path) -> None:
    try:
        link.symlink_to(target)
    except OSError:
        pytest.skip("symlinks are not permitted on this system")


def test_symlinked_log_is_not_read(tmp_path: Path) -> None:
    from reprolab.agents.experiment_runner import copy_log, open_container_file

    secret = tmp_path / "secret.txt"
    secret.write_text("PRIVATE KEY", encoding="utf-8")
    out = tmp_path / "out"
    out.mkdir()
    _symlink_or_skip(out / "experiment.log", secret)
    assert open_container_file(out / "experiment.log") is None
    assert not copy_log(out / "experiment.log", tmp_path / "copy.log")


def test_runner_ignores_log_replaced_by_symlink(tmp_path: Path) -> None:
    secret = tmp_path / "secret.txt"
    secret.write_text("Test Accuracy: 0.9999 PRIVATE KEY\n", encoding="utf-8")

    class EvilSandbox(FakeSandbox):
        def exec(
            self,
            env_id: str,
            cmd: list[str],
            timeout: float,
            network: bool = False,
            out_dir: Path | None = None,
        ) -> ExecResult:
            self.calls.append((cmd, timeout, network, out_dir))
            if out_dir is not None and cmd[:2] == ["sh", "-c"]:
                name = cmd[2].split(">", 1)[1].split()[0].rsplit("/", 1)[-1]
                (out_dir / name).unlink(missing_ok=True)
                _symlink_or_skip(out_dir / name, secret)
            return ExecResult(exit_code=0)

    tracer = Tracer("run-x", tmp_path / "runs" / "run-x" / "trace.jsonl")
    state = ExperimentRunner(EvilSandbox([])).run(make_state(), tracer)
    assert "PRIVATE KEY" not in (tmp_path / "runs" / "run-x" / "trace.jsonl").read_text("utf-8")
    assert "PRIVATE KEY" not in Path(state.runs[0].log_path or "").read_text("utf-8")
    assert state.runs[0].metrics == {}


def test_copy_log_truncates(tmp_path: Path) -> None:
    from reprolab.agents.experiment_runner import copy_log

    src = tmp_path / "big.log"
    src.write_bytes(b"x" * 100)
    assert copy_log(src, tmp_path / "copy.log", limit=10)
    data = (tmp_path / "copy.log").read_bytes()
    assert data.startswith(b"x" * 10 + b"\n[reprolab: log truncated")


def test_non_regular_log_is_not_read(tmp_path: Path) -> None:
    from reprolab.agents.experiment_runner import open_container_file

    (tmp_path / "experiment.log").mkdir()
    assert open_container_file(tmp_path / "experiment.log") is None
    assert open_container_file(tmp_path / "missing.log") is None


def test_pythonpath_exported_for_author_packages(tmp_path: Path) -> None:
    from reprolab.agents.experiment_runner import container_pythonpath

    assert container_pythonpath("gcn") == [
        "/workspace/repo",
        "/workspace/repo/src",
        "/workspace/repo/gcn",
    ]
    assert container_pythonpath("../../etc") == ["/workspace/repo", "/workspace/repo/src"]
    wrapped = wrap_command(["python", "train.py"], "gcn", None, pythonpath=["/a b", "/c"])
    assert wrapped[2] == (
        'export PYTHONPATH=\'/a b:/c\'"${PYTHONPATH:+:$PYTHONPATH}" && cd gcn && exec "$@"'
    )

    sandbox = FakeSandbox([("", ExecResult(exit_code=0)), (OUTPUT, ExecResult(exit_code=0))])
    tracer = Tracer("t")
    ExperimentRunner(sandbox, runs_dir=tmp_path).run(
        make_state(workdir="gcn", command=["python", "train.py"]), tracer
    )
    for cmd, *_ in sandbox.calls:
        assert cmd[2].startswith(
            "export PYTHONPATH=/workspace/repo:/workspace/repo/src:/workspace/repo/gcn"
        )
    (started,) = [e["data"] for e in tracer.events if e["event"] == "experiment_started"]
    assert started["pythonpath"] == "/workspace/repo:/workspace/repo/src:/workspace/repo/gcn"


def test_silent_smoke_timeout_is_not_success(tmp_path: Path) -> None:
    # smoke упёрся в таймаут, не напечатав ни строки: entrypoint не доказал, что стартует
    sandbox = FakeSandbox([("", ExecResult(exit_code=-1, duration_s=60, timed_out=True))])
    with pytest.raises(ExperimentError):
        ExperimentRunner(sandbox, runs_dir=tmp_path).run(make_state(), Tracer("t"))


def test_non_finite_metric_is_not_found() -> None:
    import json

    from reprolab.agents.experiment_runner import extract_claim_values
    from reprolab.schemas import Claim
    from reprolab.tracing import dumps_strict

    claim = Claim(id="a", description="acc", metric="acc", value=1.0, pattern=r"acc (\S+)")
    tracer = Tracer("t")
    assert extract_claim_values("acc nan\nacc 1e400\n", [claim], tracer, "experiment_runner") == {}
    assert tracer.events[-1]["event"] == "metric_not_found"
    # даже если NaN попадёт в данные, trace остаётся строгим JSON
    assert json.loads(dumps_strict({"v": float("nan"), "w": [float("inf"), 1.5]})) == {
        "v": None,
        "w": [None, 1.5],
    }


def test_log_streamer_breaks_endless_line_and_clips_it(tmp_path: Path) -> None:
    from reprolab.agents import experiment_runner as er

    log = tmp_path / "experiment.log"
    log.write_bytes(b"x" * (er.LOG_PARTIAL_MAX_BYTES + 10))  # без перевода строки
    tracer = Tracer("t")
    streamer = er._LogStreamer(log, tracer, "experiment_runner")
    streamer._flush(final=False)

    assert streamer._partial == b""  # буфер не копится без границ
    (event,) = tracer.events
    (line,) = event["data"]["lines"]
    assert line == "x" * er.LOG_LINE_MAX_CHARS + er.LOG_LINE_TRUNCATED


def test_log_streamer_event_cap_is_shared_and_ends_with_marker(tmp_path: Path) -> None:
    from reprolab.agents import experiment_runner as er

    log = tmp_path / "experiment.log"
    tracer = Tracer("t")
    budget = er._LogBudget(events_left=2)
    for n in range(4):
        with log.open("a", encoding="utf-8") as f:
            f.write(f"epoch {n}\n")
        # новый стример на каждый прогон, бюджет событий — общий на запуск
        er._LogStreamer(log, tracer, "experiment_runner", budget)._flush(final=True)

    names = [e["event"] for e in tracer.events]
    assert names == ["experiment_log", "experiment_log", "log_truncated"]
    assert budget.truncated
