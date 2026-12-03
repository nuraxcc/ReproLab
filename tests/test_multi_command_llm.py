"""Per-claim commands (one run per distinct command) and the optional LLM wiring (v2.2)."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

from reprolab.agents.experiment_runner import ExperimentRunner, Selected, plan_jobs
from reprolab.agents.paper_parser import PaperParser
from reprolab.agents.results_validator import ResultsValidator
from reprolab.llm import MappingProposal, MappingResult
from reprolab.llm.claims import ClaimExtraction
from reprolab.sandbox import BuildRequest, BuildResult, ExecResult
from reprolab.schemas import (
    Claim,
    ClaimStatus,
    EnvAttempt,
    EnvSpec,
    PaperSpec,
    RepoSpec,
    RunCommand,
)
from reprolab.state import ClaimInput, RunInput, RunState
from reprolab.tracing import Tracer

PATTERN = r"accuracy= ([0-9.]+)"


def claim(
    cid: str, value: float, dataset: str | None = None, pattern: str | None = PATTERN
) -> Claim:
    command = ["python", "train.py", "--dataset", dataset] if dataset else None
    return Claim(
        id=cid,
        description=cid,
        metric="test_accuracy",
        value=value,
        tolerance=0.5,
        pattern=pattern,
        scale=100,
        command=command,
        workdir="gcn" if dataset else None,
    )


def gcn_claims() -> list[Claim]:
    return [
        claim("cora", 81.5),
        claim("citeseer", 70.3, "citeseer"),
        claim("pubmed", 79.0, "pubmed"),
    ]


class DatasetSandbox:
    """Prints a different accuracy depending on `--dataset` in argv."""

    def __init__(self, accuracy: dict[str, str], fail: str | None = None) -> None:
        self.accuracy = accuracy
        self.fail = fail
        self.calls: list[tuple[list[str], float]] = []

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
        self.calls.append((cmd, timeout))
        dataset = cmd[cmd.index("--dataset") + 1] if "--dataset" in cmd else "cora"
        if dataset == self.fail:
            return ExecResult(exit_code=1, stderr_tail="MemoryError")
        if out_dir is not None and cmd[:2] == ["sh", "-c"]:
            name = cmd[2].split(">", 1)[1].split()[0].rsplit("/", 1)[-1]
            text = f"Test set results: cost= 1.0 accuracy= {self.accuracy[dataset]} time= 0.01\n"
            (out_dir / name).write_text(text, encoding="utf-8")
        return ExecResult(exit_code=0, duration_s=1.0)


def make_state(claims: list[Claim], **inp: Any) -> RunState:
    inp.setdefault("repeats", 1)
    return RunState(
        run_id="run-m",
        input=RunInput(repo_url="https://github.com/someone/gcn", **inp),
        paper=PaperSpec(title="GCN", claims=claims),
        repo=RepoSpec(
            url="https://github.com/someone/gcn",
            entrypoints=["gcn/train.py"],
            commands=[RunCommand(command=["python", "train.py"], workdir="gcn")],
        ),
        env=EnvSpec(
            image="img",
            imports_ok=True,
            attempts=[EnvAttempt(number=1, python_version="3.7", succeeded=True)],
        ),
    )


def test_plan_jobs_groups_by_command() -> None:
    default = Selected(["python", "train.py", "--dataset", "cora"], "gcn", "benchmark")
    claims = gcn_claims()
    jobs, skipped = plan_jobs(default, claims)
    assert skipped == []
    assert [(j.command[-1], [c.id for c in j.claims]) for j in jobs] == [
        ("cora", ["cora"]),
        ("citeseer", ["citeseer"]),
        ("pubmed", ["pubmed"]),
    ]
    # общая команда без claims не запускается, если есть другие команды
    jobs, _ = plan_jobs(default, claims[1:])
    assert [j.command[-1] for j in jobs] == ["citeseer", "pubmed"]
    # без claims — всё равно один прогон (L3/L4)
    assert len(plan_jobs(default, [])[0]) == 1


def test_every_distinct_command_runs_once_and_all_claims_are_checked(tmp_path: Path) -> None:
    sandbox = DatasetSandbox({"cora": "0.81600", "citeseer": "0.70500", "pubmed": "0.79300"})
    tracer = Tracer("t")
    state = make_state(gcn_claims(), time_limit_s=900)
    state = ExperimentRunner(sandbox, runs_dir=tmp_path).run(state, tracer)

    assert [r.claim_ids for r in state.runs] == [["cora"], ["citeseer"], ["pubmed"]]
    assert [r.metrics["test_accuracy"] for r in state.runs] == [81.6, 70.5, 79.3]
    assert len(sandbox.calls) == 6  # smoke + полный прогон на каждую команду
    assert all(timeout <= 900 for _, timeout in sandbox.calls)  # общий бюджет
    logs = sorted(p.name for p in (tmp_path / "run-m").glob("experiment*.log"))
    assert logs == ["experiment-2.log", "experiment-3.log", "experiment.log"]

    checks = ResultsValidator().run(state, tracer).claim_checks
    assert [c.status for c in checks] == [ClaimStatus.PASS] * 3


def test_failed_command_does_not_hide_others(tmp_path: Path) -> None:
    sandbox = DatasetSandbox({"cora": "0.81600", "citeseer": "0.70500"}, fail="pubmed")
    state = ExperimentRunner(sandbox, runs_dir=tmp_path).run(make_state(gcn_claims()), Tracer("t"))
    assert [r.smoke_ok for r in state.runs] == [True, True, False]
    assert [r.completed for r in state.runs] == [True, True, False]


@dataclass
class FakeMapper:
    proposals: list[MappingProposal]
    calls: list[list[str]] = field(default_factory=list)

    def propose(self, repo: RepoSpec, claims: list[Claim], **_: Any) -> MappingResult:
        self.calls.append([c.id for c in claims])
        return MappingResult(proposals=self.proposals)


@dataclass
class FakeExtractor:
    claims: list[dict[str, Any]]

    def extract(self, arxiv_id: str, tracer: Tracer | None = None) -> ClaimExtraction:
        return ClaimExtraction(claims=self.claims, kept=len(self.claims))


@dataclass
class FakeLLM:
    mapper: Any = None
    claims: Any = None
    bound: list[Tracer | None] = field(default_factory=list)

    def bind(self, tracer: Tracer | None) -> None:
        self.bound.append(tracer)


def test_llm_fills_only_missing_patterns(tmp_path: Path) -> None:
    proposals = [
        MappingProposal("cora", ["python", "train.py"], "gcn", r"NOPE ([0-9.]+)", 1.0, "r"),
        MappingProposal("citeseer", ["python", "x.py"], None, PATTERN, 100.0, "r"),
    ]
    llm = FakeLLM(mapper=FakeMapper(proposals))
    claims = [claim("cora", 81.5, "cora"), claim("citeseer", 70.3, "citeseer", pattern=None)]
    sandbox = DatasetSandbox({"cora": "0.81600", "citeseer": "0.70500"})
    tracer = Tracer("t")
    runner = ExperimentRunner(sandbox, runs_dir=tmp_path, llm=llm)  # type: ignore[arg-type]
    state = runner.run(make_state(claims), tracer)
    assert llm.bound == [tracer]
    assert state.paper is not None
    cora, citeseer = state.paper.claims
    assert cora.pattern == PATTERN  # свой pattern не переписан
    assert citeseer.pattern == PATTERN and citeseer.scale == 100.0
    # своя команда claim важнее предложения LLM
    assert citeseer.command == ["python", "train.py", "--dataset", "citeseer"]
    assert {r.metrics["test_accuracy"] for r in state.runs} == {81.6, 70.5}


def test_llm_not_called_when_user_gave_command(tmp_path: Path) -> None:
    mapper = FakeMapper([])
    llm = FakeLLM(mapper=mapper)
    sandbox = DatasetSandbox({"cora": "0.8"})
    runner = ExperimentRunner(sandbox, runs_dir=tmp_path, llm=llm)  # type: ignore[arg-type]
    state = make_state([claim("cora", 80, pattern=None)], command=["python", "train.py"])
    runner.run(state, Tracer("t"))
    assert mapper.calls == []


def test_paper_parser_llm_source_after_benchmark(tmp_path: Path) -> None:
    extracted = [
        {
            "id": "x1",
            "description": "Cora acc",
            "metric": "test_accuracy",
            "value": 81.5,
            "tolerance": 0.5,
            "unit": "%",
            "pattern": None,
            "scale": 1.0,
            "source": "Table 2",
        }
    ]
    llm = FakeLLM(claims=FakeExtractor(extracted))
    bench = tmp_path / "b.yaml"
    bench.write_text("selected:\n", encoding="utf-8")
    parser = PaperParser(benchmarks_path=bench, fetch_title=lambda _i: "T", llm=llm)  # type: ignore[arg-type]
    tracer = Tracer("t")
    inp = RunInput(repo_url="https://github.com/a/b", arxiv_id="1609.02907")
    paper = parser.run(RunState(input=inp), tracer).paper
    assert paper is not None and [c.id for c in paper.claims] == ["x1"]
    loaded = next(e["data"] for e in tracer.events if e["event"] == "claims_loaded")
    assert loaded["source"] == "llm"

    # user claims важнее LLM; своя команда claim доходит до Claim
    inp = RunInput(
        repo_url="https://github.com/a/b",
        arxiv_id="1609.02907",
        claims=[ClaimInput(description="d", metric="m", value=1.0, command=["python", "t.py"])],
    )
    paper = parser.run(RunState(input=inp), Tracer("t")).paper
    assert paper is not None and paper.claims[0].command == ["python", "t.py"]


def test_claim_input_command_is_validated() -> None:
    with pytest.raises(ValueError):
        ClaimInput(description="d", metric="m", value=1.0, workdir="../x")


def test_naive_pipeline_never_builds_llm(monkeypatch: pytest.MonkeyPatch) -> None:
    import reprolab.llm
    from reprolab.agents import default_pipeline

    def boom(*_a: Any, **_k: Any) -> None:
        raise AssertionError("naive mode must not build the LLM layer")

    monkeypatch.setattr(reprolab.llm, "build_llm_components", boom)
    agents = default_pipeline(mode="naive")
    assert all(getattr(a, "llm", None) is None for a in agents)
