"""Research Protocol: repeated runs, mean vs paper, effective tolerance."""

from pathlib import Path

import pytest

from reprolab.agents.experiment_runner import ExperimentRunner, resolve_repeats, summarize
from reprolab.agents.paper_parser import PaperParser
from reprolab.agents.results_validator import ResultsValidator
from reprolab.sandbox import BuildRequest, BuildResult, ExecResult
from reprolab.schemas import (
    Claim,
    ClaimStatus,
    EnvAttempt,
    EnvSpec,
    PaperSpec,
    RepoSpec,
    RunCommand,
    RunResult,
)
from reprolab.scoring import compare_claim
from reprolab.state import RunInput, RunState
from reprolab.tracing import Tracer


class SeqSandbox:
    """Each full run prints the next accuracy from `values`; durations are scripted."""

    def __init__(self, values: list[str], duration_s: float = 1.0) -> None:
        self.values = list(values)
        self.duration_s = duration_s
        self.full_runs = 0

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
        name = cmd[2].split(">", 1)[1].split()[0].rsplit("/", 1)[-1]
        if name.startswith("experiment"):
            assert out_dir is not None
            (out_dir / name).write_text(f"accuracy= {self.values[self.full_runs]}\n", "utf-8")
            self.full_runs += 1
        return ExecResult(exit_code=0, duration_s=self.duration_s)


CLAIM = Claim(
    id="cs",
    description="citeseer",
    metric="acc",
    value=70.3,
    tolerance=0.5,
    pattern=r"accuracy= ([0-9.]+)",
    scale=100,
)


def make_state(claim: Claim = CLAIM, **inp: object) -> RunState:
    return RunState(
        run_id="run-r",
        input=RunInput(repo_url="https://github.com/a/b", **inp),
        paper=PaperSpec(title="t", claims=[claim]),
        repo=RepoSpec(
            url="https://github.com/a/b",
            entrypoints=["t.py"],
            commands=[RunCommand(command=["python", "t.py"])],
        ),
        env=EnvSpec(
            image="img",
            imports_ok=True,
            attempts=[EnvAttempt(number=1, python_version="3.7", succeeded=True)],
        ),
    )


def test_summarize() -> None:
    stats = summarize([70.0, 71.0, 72.0])
    assert stats["n"] == 3 and stats["mean"] == 71.0 and stats["std"] == 1.0
    assert stats["se"] == pytest.approx(1 / 3**0.5, abs=1e-6)
    assert summarize([5.0]) == {"n": 1, "mean": 5.0, "std": None, "se": None}


def test_compare_mean_and_effective_tolerance() -> None:
    # mean 71.3, SE ~0.58 -> допуск 1.16 >= |71.3-70.3| -> pass
    check = compare_claim(CLAIM, None, values=[70.3, 71.3, 72.3])
    assert check.status == ClaimStatus.PASS
    assert check.n_runs == 3 and check.mean == 71.3 and check.std == 1.0
    assert check.effective_tolerance == pytest.approx(2 / 3**0.5, abs=1e-6)
    # тот же сдвиг при малом разбросе -> fail
    tight = compare_claim(CLAIM, None, values=[71.3, 71.3, 71.4])
    assert tight.status == ClaimStatus.FAIL and "mean" in (tight.reason or "")
    # std из статьи расширяет допуск
    wide = CLAIM.model_copy(update={"std": 1.2})
    assert compare_claim(wide, 71.3).status == ClaimStatus.PASS
    # старое API с одним значением работает как раньше
    single = compare_claim(CLAIM, 71.3)
    assert single.status == ClaimStatus.FAIL and single.n_runs == 1
    assert single.effective_tolerance == 0.5


def test_runner_repeats_and_validator_uses_mean(tmp_path: Path) -> None:
    sandbox = SeqSandbox(["0.703", "0.713", "0.708"])
    tracer = Tracer("t")
    state = ExperimentRunner(sandbox, runs_dir=tmp_path).run(make_state(repeats=3), tracer)
    (run,) = state.runs
    assert run.claim_values == {"cs": [70.3, 71.3, 70.8]}
    assert run.repeats_done == 3 and not run.budget_scaled
    assert run.metrics == {"acc": pytest.approx(70.8)}
    repeats = [e["data"]["repeat"] for e in tracer.events if e["event"] == "metric_found"]
    assert repeats == [0, 1, 2]
    summary = next(e["data"] for e in tracer.events if e["event"] == "metric_summary")
    assert summary["n"] == 3 and summary["values"] == [70.3, 71.3, 70.8]

    (check,) = ResultsValidator().run(state, tracer).claim_checks
    assert check.status == ClaimStatus.PASS and check.mean == pytest.approx(70.8)
    checked = next(e["data"] for e in tracer.events if e["event"] == "claim_checked")
    assert checked["n_runs"] == 3 and checked["values"] == [70.3, 71.3, 70.8]


def test_repeats_reduced_by_budget_keep_fail(tmp_path: Path) -> None:
    # первый прогон «длится» 700 с, в остатке ~600 с -> повторов больше не влезает (1 из 5).
    # Обучение при этом полное: меньше повторов — не повод превращать fail в partial
    sandbox = SeqSandbox(["0.75"] * 5, duration_s=700.0)
    tracer = Tracer("t")
    state = make_state(repeats=5, time_limit_s=600)
    state = ExperimentRunner(sandbox, runs_dir=tmp_path).run(state, tracer)
    (run,) = state.runs
    assert run.repeats_done == 1 and run.repeats_requested == 5
    assert run.repeats_reduced and not run.budget_scaled
    reduced = next(e["data"] for e in tracer.events if e["event"] == "repeats_reduced")
    assert reduced["planned"] == 1
    (check,) = ResultsValidator().run(state, tracer).claim_checks
    assert check.status == ClaimStatus.FAIL  # 75 далеко от 70.3, расписание полное


def test_resolve_repeats_and_benchmark_std(tmp_path: Path) -> None:
    assert resolve_repeats(make_state(), None) == 5
    assert resolve_repeats(make_state(), {"repeats": 3}) == 3
    assert resolve_repeats(make_state(repeats=2), {"repeats": 3}) == 2
    bench = tmp_path / "b.yaml"
    bench.write_text(
        "selected:\n  - id: x\n    repo: https://github.com/a/b\n    claims:\n"
        "      - {id: c, metric: acc, value: 82.3, std: 0.6}\n",
        encoding="utf-8",
    )
    parser = PaperParser(benchmarks_path=bench)
    paper = parser.run(RunState(input=RunInput(repo_url="https://github.com/a/b")), Tracer("t"))
    assert paper.paper is not None and paper.paper.claims[0].std == 0.6


def test_identical_values_stop_after_two_runs_without_budget_scaling(tmp_path: Path) -> None:
    sandbox = SeqSandbox(["0.713"] * 5)
    tracer = Tracer("t")
    state = ExperimentRunner(sandbox, runs_dir=tmp_path).run(make_state(repeats=5), tracer)
    (run,) = state.runs
    assert sandbox.full_runs == 2 and run.repeats_done == 2
    assert run.deterministic and not run.budget_scaled
    reduced = next(e["data"] for e in tracer.events if e["event"] == "repeats_reduced")
    assert reduced == {"job": 0, "requested": 5, "planned": 2, "reason": "deterministic"}
    summary = next(e["data"] for e in tracer.events if e["event"] == "metric_summary")
    assert summary["deterministic"] is True and summary["n"] == 2
    (check,) = ResultsValidator().run(state, tracer).claim_checks
    # вердикт не смягчается: FAIL, допуск базовый
    assert check.status == ClaimStatus.FAIL and check.effective_tolerance == 0.5
    assert check.deterministic is True


def test_varying_values_keep_repeating(tmp_path: Path) -> None:
    sandbox = SeqSandbox(["0.70", "0.71", "0.70"])
    tracer = Tracer("t")
    state = ExperimentRunner(sandbox, runs_dir=tmp_path).run(make_state(repeats=3), tracer)
    assert sandbox.full_runs == 3 and not state.runs[0].deterministic
    assert not any(e["event"] == "repeats_reduced" for e in tracer.events)


def test_claim_without_value_does_not_borrow_same_metric() -> None:
    # две claim с одинаковым metric в одной команде: у A pattern не сработал, у B — сработал.
    # A не должна получить число B через run.metrics
    claims = [
        Claim(id="a", description="acc on X", metric="acc", value=90.0, tolerance=0.5),
        Claim(id="b", description="acc on Y", metric="acc", value=80.0, tolerance=0.5),
    ]
    state = RunState(
        input=RunInput(repo_url="https://example.com/r.git"),
        paper=PaperSpec(title="t", claims=claims),
        runs=[
            RunResult(
                command=["python", "train.py"],
                claim_ids=["a", "b"],
                completed=True,
                metrics={"acc": 90.0},
                claim_values={"b": [90.0]},
            )
        ],
    )
    checks = {c.claim_id: c for c in ResultsValidator().run(state, Tracer("t")).claim_checks}
    assert checks["a"].status == ClaimStatus.NOT_RUN
    assert checks["b"].status == ClaimStatus.FAIL


def test_values_from_different_runs_are_not_deterministic() -> None:
    from reprolab.agents.experiment_runner import is_deterministic

    # прогон 1 нашёл только A, прогон 2 только B: «двух одинаковых прогонов» нет
    assert not is_deterministic({"a": [80.0], "b": [70.0]})
    assert not is_deterministic({"a": [80.0, 80.0], "b": [70.0]})
    assert is_deterministic({"a": [80.0, 80.0], "b": [70.0, 70.0], "never_found": []})
    assert not is_deterministic({"a": [80.0, 80.1]})
    assert not is_deterministic({"a": []})


class FailingRepeatSandbox(SeqSandbox):
    """First full run succeeds, the second exits with an error."""

    def exec(
        self,
        env_id: str,
        cmd: list[str],
        timeout: float,
        network: bool = False,
        out_dir: Path | None = None,
    ) -> ExecResult:
        result = super().exec(env_id, cmd, timeout, network, out_dir)
        return ExecResult(exit_code=1 if self.full_runs == 2 else 0, duration_s=1.0) or result


def test_failed_repeat_marks_repeats_reduced(tmp_path: Path) -> None:
    sandbox = FailingRepeatSandbox(["0.71", "0.72", "0.73"])
    tracer = Tracer("t")
    state = ExperimentRunner(sandbox, runs_dir=tmp_path).run(make_state(repeats=3), tracer)
    (run,) = state.runs
    assert run.completed and run.repeats_done == 1 and run.repeats_reduced
    reduced = [e["data"] for e in tracer.events if e["event"] == "repeats_reduced"]
    assert reduced and "exited with code 1" in reduced[-1]["reason"]


def test_repeats_leave_budget_for_later_commands(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = [0.0]
    monkeypatch.setattr("reprolab.agents.experiment_runner.time.monotonic", lambda: clock[0])

    class Clocked(SeqSandbox):
        def exec(
            self,
            env_id: str,
            cmd: list[str],
            timeout: float,
            network: bool = False,
            out_dir: Path | None = None,
        ) -> ExecResult:
            name = cmd[2].split(">", 1)[1].split()[0].rsplit("/", 1)[-1]
            if name.startswith("experiment"):
                clock[0] += 300.0  # полный прогон = 300 c
            return super().exec(env_id, cmd, timeout, network, out_dir)

    claims = [
        CLAIM.model_copy(update={"id": f"c{i}", "command": ["python", f"t{i}.py"]})
        for i in range(3)
    ]
    state = make_state(repeats=5, time_limit_s=1800)
    assert state.paper is not None
    state = state.model_copy(update={"paper": state.paper.model_copy(update={"claims": claims})})
    values = [f"0.7{i}" for i in range(20)]  # разные значения: не детерминированно
    tracer = Tracer("t")
    result = ExperimentRunner(Clocked(values, duration_s=300.0), runs_dir=tmp_path).run(
        state, tracer
    )
    # все три команды получили хотя бы один полный прогон
    assert not any(e["event"] == "experiment_skipped" for e in tracer.events)
    assert len(result.runs) == 3 and all(r.repeats_done >= 1 for r in result.runs)


def test_failed_repeat_keeps_complete_exit_code_and_is_not_blocking(tmp_path: Path) -> None:
    from reprolab.taxonomy import classify

    sandbox = FailingRepeatSandbox(["0.71", "0.72", "0.73"])
    tracer = Tracer("t")
    state = ExperimentRunner(sandbox, runs_dir=tmp_path).run(make_state(repeats=3), tracer)
    (run,) = state.runs
    assert run.exit_code == 0  # код полного прогона, а не упавшего повтора
    assert classify(tracer.events).first_blocking is None


class ScriptedTimeouts(SeqSandbox):
    """Full runs listed in `timeouts` (1-based) hit their time limit; records full-run limits."""

    def __init__(self, values: list[str], timeouts: set[int], clock: list[float]) -> None:
        super().__init__(values)
        self.timeouts = timeouts
        self.clock = clock
        self.limits: list[float] = []

    def exec(
        self,
        env_id: str,
        cmd: list[str],
        timeout: float,
        network: bool = False,
        out_dir: Path | None = None,
    ) -> ExecResult:
        name = cmd[2].split(">", 1)[1].split()[0].rsplit("/", 1)[-1]
        super().exec(env_id, cmd, timeout, network, out_dir)
        if not name.startswith("experiment"):
            return ExecResult(exit_code=0, duration_s=0.0)
        self.limits.append(timeout)
        if self.full_runs in self.timeouts:
            self.clock[0] += timeout
            return ExecResult(exit_code=-1, duration_s=timeout, timed_out=True)
        self.clock[0] += 10.0
        return ExecResult(exit_code=0, duration_s=10.0)


def test_first_run_gets_only_its_share_of_the_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = [0.0]
    monkeypatch.setattr("reprolab.agents.experiment_runner.time.monotonic", lambda: clock[0])
    claims = [
        CLAIM.model_copy(update={"id": f"c{i}", "command": ["python", f"t{i}.py"]})
        for i in range(2)
    ]
    state = make_state(repeats=1, time_limit_s=600)
    assert state.paper is not None
    state = state.model_copy(update={"paper": state.paper.model_copy(update={"claims": claims})})
    # первая команда упирается в лимит: раньше она съедала весь бюджет, вторая пропускалась
    sandbox = ScriptedTimeouts(["0.70", "0.71"], timeouts={1}, clock=clock)
    tracer = Tracer("t")
    result = ExperimentRunner(sandbox, runs_dir=tmp_path).run(state, tracer)

    assert sandbox.limits[0] == pytest.approx(300.0)
    assert not any(e["event"] == "experiment_skipped" for e in tracer.events)
    first, second = result.runs
    assert first.budget_scaled and second.completed and not second.budget_scaled


def test_timed_out_repeat_is_not_budget_scaled_in_event(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = [0.0]
    monkeypatch.setattr("reprolab.agents.experiment_runner.time.monotonic", lambda: clock[0])
    sandbox = ScriptedTimeouts(["0.70", "0.71", "0.72"], timeouts={2}, clock=clock)
    tracer = Tracer("t")
    state = make_state(repeats=3, time_limit_s=600)
    result = ExperimentRunner(sandbox, runs_dir=tmp_path).run(state, tracer)

    (run,) = result.runs
    assert run.repeats_reduced and not run.budget_scaled
    finished = [e["data"] for e in tracer.events if e["event"] == "experiment_finished"]
    assert [(f["repeat"], f["timed_out"], f["budget_scaled"]) for f in finished] == [
        (0, False, False),
        (1, True, False),
    ]
