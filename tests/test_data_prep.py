import json
import shlex
from pathlib import Path

import pytest
from pydantic import ValidationError

from reprolab.agents.data_prep import (
    PREP_SCRIPT,
    copy_in_commands,
    data_items,
    prep_command,
    target_dir,
)
from reprolab.agents.experiment_runner import ExperimentError, ExperimentRunner
from reprolab.sandbox import BuildRequest, BuildResult, ExecResult
from reprolab.schemas import Claim, EnvAttempt, EnvSpec, PaperSpec, RepoSpec, RunCommand
from reprolab.state import DataItem, RunInput, RunState
from reprolab.tracing import Tracer

CIFAR = DataItem(kind="torchvision", name="CIFAR10", root="cifar10")


class RecordingSandbox:
    def __init__(self, results: list[ExecResult]) -> None:
        self.results = results
        self.calls: list[tuple[list[str], bool, Path | None]] = []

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
        self.calls.append((cmd, network, out_dir))
        if out_dir is not None and cmd[:3] == ["sh", "-c", 'cd / && exec python -I -c "$1" "$2"']:
            (out_dir / "data" / "0").mkdir(parents=True, exist_ok=True)
            (out_dir / "data" / "0" / "batch.bin").write_bytes(b"x" * 123)
        return self.results.pop(0)


def make_state(**inp: object) -> RunState:
    inp.setdefault("repeats", 1)
    return RunState(
        run_id="run-d",
        input=RunInput(repo_url="https://github.com/someone/thing", **inp),
        paper=PaperSpec(
            title="t",
            claims=[Claim(id="a", description="a", metric="acc", value=1.0, pattern=r"acc=(\S+)")],
        ),
        repo=RepoSpec(
            url="https://github.com/someone/thing",
            entrypoints=["train.py"],
            commands=[RunCommand(command=["python", "train.py"])],
        ),
        env=EnvSpec(
            image="img",
            imports_ok=True,
            attempts=[EnvAttempt(number=1, python_version="3.11", succeeded=True)],
        ),
    )


def test_data_item_validation() -> None:
    assert DataItem(kind="url", url="https://example.com/a.zip").dest == "data"
    for bad in (
        {"kind": "torchvision", "name": "os"},
        {"kind": "torchvision", "name": "MNIST", "root": "../up"},
        {"kind": "torchvision", "name": "MNIST", "root": "/abs"},
        {"kind": "url", "url": "http://example.com/a"},
        {"kind": "url", "url": "https://10.0.0.1/a"},
        {"kind": "url", "url": "https://intranet/a"},
        {"kind": "url", "url": "https://u:p@example.com/a"},
        {"kind": "url", "url": "https://example.com/a", "sha256": "abc"},
    ):
        with pytest.raises(ValidationError):
            DataItem.model_validate(bad)


def test_items_from_user_then_benchmark() -> None:
    bench = {"data": [{"kind": "torchvision", "name": "MNIST", "root": "datasets"}, {"kind": "x"}]}
    items, notes = data_items(make_state(), bench)
    assert [target_dir(i) for i in items] == ["datasets"] and len(notes) == 1
    items, notes = data_items(make_state(data=[CIFAR]), bench)
    assert items == [CIFAR] and notes == []


def test_prep_command_is_isolated_and_spec_is_an_argument() -> None:
    cmd = prep_command([CIFAR])
    assert cmd[:4] == ["sh", "-c", 'cd / && exec python -I -c "$1" "$2"', "sh"]
    assert cmd[4] == PREP_SCRIPT
    assert json.loads(cmd[5])[0]["name"] == "CIFAR10"
    compile(PREP_SCRIPT, "prep", "exec")


def test_copy_in_commands_are_quoted() -> None:
    item = DataItem(kind="url", url="https://example.com/a.zip", dest="my data")
    (cmd,) = copy_in_commands([item])
    quoted = shlex.quote("my data")
    assert cmd == f"mkdir -p {quoted} && cp -R /workspace/out/data/0/. {quoted}/"


def test_runner_prepares_data_with_network_then_runs_without(tmp_path: Path) -> None:
    sandbox = RecordingSandbox(
        [ExecResult(exit_code=0), ExecResult(exit_code=0), ExecResult(exit_code=0)]
    )
    tracer = Tracer("t")
    runner = ExperimentRunner(sandbox, runs_dir=tmp_path / "runs", workspace=tmp_path / "ws")
    runner.run(make_state(data=[CIFAR]), tracer)

    (prep, prep_net, prep_out), (smoke, smoke_net, smoke_out), (full, full_net, _) = sandbox.calls
    assert prep_net is True and smoke_net is False and full_net is False
    assert prep_out == smoke_out == tmp_path / "ws" / "run-d" / "data-cache"
    copy = "mkdir -p cifar10 && cp -R /workspace/out/data/0/. cifar10/ && "
    assert copy in smoke[2] and copy in full[2]
    events = {e["event"]: e["data"] for e in tracer.events}
    assert events["data_prepared"]["bytes"] == 123
    assert events["experiment_started"]["network"] is False
    assert events["experiment_started"]["data"] == ["cifar10"]
    assert "network_enabled" not in events


def test_data_prep_failure_stops_before_smoke(tmp_path: Path) -> None:
    sandbox = RecordingSandbox([ExecResult(exit_code=1, stderr_tail="URLError: no route")])
    tracer = Tracer("t")
    runner = ExperimentRunner(sandbox, runs_dir=tmp_path, workspace=tmp_path)
    with pytest.raises(ExperimentError, match="no route"):
        runner.run(make_state(data=[CIFAR]), tracer)
    assert len(sandbox.calls) == 1
    assert tracer.events[-1]["event"] == "data_prepare_failed"


def test_allow_network_is_explicit_and_traced(tmp_path: Path) -> None:
    sandbox = RecordingSandbox([ExecResult(exit_code=0), ExecResult(exit_code=0)])
    tracer = Tracer("t")
    ExperimentRunner(sandbox, runs_dir=tmp_path).run(
        make_state(allow_network_during_run=True), tracer
    )
    assert [net for _, net, _ in sandbox.calls] == [True, True]
    names = [e["event"] for e in tracer.events]
    assert "network_enabled" in names
    started = next(e["data"] for e in tracer.events if e["event"] == "experiment_started")
    assert started["network"] is True
