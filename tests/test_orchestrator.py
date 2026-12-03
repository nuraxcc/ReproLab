import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from reprolab.agents import NotImplementedAgent, ResultsValidator
from reprolab.cli import app
from reprolab.orchestrator import Orchestrator
from reprolab.schemas import EnvAttempt, EnvSpec
from reprolab.state import RunInput, RunState
from reprolab.tracing import Tracer


class PassThrough:
    def __init__(self, name: str) -> None:
        self.name = name
        self.calls = 0

    def run(self, state: RunState, tracer: Tracer) -> RunState:
        self.calls += 1
        return state


def test_stops_at_failed_stage_and_still_scores() -> None:
    first, after = PassThrough("first"), PassThrough("after")
    orch = Orchestrator(agents=[first, NotImplementedAgent("broken", "M9"), after])
    tracer = Tracer("t")

    state = orch.run(RunState(input=RunInput(repo_url="x")), tracer)

    assert first.calls == 1
    assert after.calls == 0
    assert state.failed_stage == "broken"
    assert state.report is not None
    assert state.report.failed_stage == "broken"
    events = [e["event"] for e in tracer.events]
    assert events[0] == "run_started"
    assert "stage_failed" in events
    assert events[-1] == "run_finished"


def test_full_pipeline_on_prepared_state(resnet_state: RunState) -> None:
    state = Orchestrator(agents=[ResultsValidator()]).run(resnet_state, Tracer("t"))
    assert state.report is not None
    assert state.report.score.total == 0.825


def test_trace_written_as_jsonl(tmp_path: Path) -> None:
    path = tmp_path / "run" / "trace.jsonl"
    tracer = Tracer("t", path)
    tracer.emit("a", "x", value=1)
    tracer.emit(None, "y")
    lines = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert [line["event"] for line in lines] == ["x", "y"]
    assert lines[0]["data"] == {"value": 1}


def test_cli_run_writes_report(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # без сети и Docker: подменяем пайплайн одной заглушкой
    # CLI собирает агентов через reprolab.server.build_agents(workspace, mode)
    monkeypatch.setattr(
        "reprolab.server.build_agents",
        lambda workspace, mode="repair", **kw: [NotImplementedAgent("paper_parser", "M2")],
    )
    result = CliRunner().invoke(
        app, ["run", "--repo", "https://example.com/r.git", "--out", str(tmp_path)]
    )
    assert result.exit_code == 0, result.output
    assert "failed: paper_parser" in result.output
    reports = list(tmp_path.glob("*/report.json"))
    assert len(reports) == 1
    assert (reports[0].parent / "report.html").is_file()
    assert json.loads(reports[0].read_text(encoding="utf-8"))["level_reached"] is None


def test_secret_url_redacted_in_trace_and_report() -> None:
    tracer = Tracer("t")
    state = Orchestrator(agents=[]).run(
        RunState(input=RunInput(repo_url="https://u:p@h/r")), tracer
    )
    started = tracer.events[0]
    assert started["event"] == "run_started"
    assert started["data"]["repo_url"] == "https://***@h/r"
    assert state.report is not None and state.report.repo_url == "https://***@h/r"
    assert "u:p" not in json.dumps(tracer.events) + state.report.model_dump_json()
    assert RunInput(repo_url="https://u:p@h/r").safe_dump()["repo_url"] == "https://***@h/r"


class PartialFailure(Exception):
    def __init__(self, state: RunState) -> None:
        super().__init__("build failed after 2 attempt(s)")
        self.state = state


class FailsWithState:
    name = "env_builder"

    def run(self, state: RunState, tracer: Tracer) -> RunState:
        env = EnvSpec(
            attempts=[
                EnvAttempt(number=1, python_version="3.11", succeeded=False, error="e1"),
                EnvAttempt(number=2, python_version="3.8", succeeded=False, error="e2"),
            ]
        )
        raise PartialFailure(state.model_copy(update={"env": env}))


def test_agent_exception_with_partial_state_is_kept() -> None:
    after = PassThrough("after")
    state = Orchestrator(agents=[FailsWithState(), after]).run(
        RunState(input=RunInput(repo_url="x")), Tracer("t")
    )
    assert after.calls == 0
    assert state.env is not None and [a.number for a in state.env.attempts] == [1, 2]
    assert state.failed_stage == "env_builder"
    assert state.failure_reason == "PartialFailure: build failed after 2 attempt(s)"
    assert state.report is not None and state.report.failed_stage == "env_builder"
