import pytest

from reprolab.schemas import Claim, EnvAttempt, EnvSpec, PaperSpec, RepoSpec, RunResult
from reprolab.state import RunInput, RunState


@pytest.fixture
def resnet_state() -> RunState:
    """Scenario from the concept demo: 1 env retry, all runs complete, ResNet-110 off by >tol."""
    claims = [
        Claim(
            id="r20",
            description="ResNet-20 test error",
            metric="err_r20",
            value=8.75,
            tolerance=0.5,
        ),
        Claim(
            id="r56",
            description="ResNet-56 test error",
            metric="err_r56",
            value=6.97,
            tolerance=0.5,
        ),
        Claim(
            id="r110",
            description="ResNet-110 test error",
            metric="err_r110",
            value=6.43,
            tolerance=0.5,
        ),
        Claim(
            id="r32",
            description="ResNet-32 test error",
            metric="err_r32",
            value=7.51,
            tolerance=0.5,
        ),
    ]
    return RunState(
        run_id="run-test",
        input=RunInput(repo_url="https://example.com/resnet-cifar10.git", arxiv_id="1512.03385"),
        paper=PaperSpec(title="Deep Residual Learning for Image Recognition", claims=claims),
        repo=RepoSpec(url="https://example.com/resnet-cifar10.git", entrypoints=["trainer.py"]),
        env=EnvSpec(
            attempts=[
                EnvAttempt(number=1, python_version="3.11", succeeded=False, error="no wheel"),
                EnvAttempt(number=2, python_version="3.11", succeeded=True),
            ],
            imports_ok=True,
        ),
        runs=[
            RunResult(
                command=["python", "trainer.py"],
                claim_ids=["r20", "r56", "r110", "r32"],
                exit_code=0,
                smoke_ok=True,
                completed=True,
                metrics={"err_r20": 8.91, "err_r56": 7.29, "err_r110": 7.52, "err_r32": 7.60},
            )
        ],
    )


@pytest.fixture(autouse=True)
def offline_pypi(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, str]]:
    """Unit tests never reach PyPI: the default release lookup behaves as if offline."""
    from reprolab.agents import env_fixers

    calls: list[tuple[str, str]] = []

    def offline(name: str, version: str) -> None:
        calls.append((name, version))
        return None

    monkeypatch.setattr(env_fixers, "pypi_fetch", offline)
    monkeypatch.setattr(env_fixers, "pypi_project_fetch", lambda name: None)
    return calls


@pytest.fixture(autouse=True)
def offline_package_index(monkeypatch: pytest.MonkeyPatch) -> None:
    """Unit tests never reach the PyTorch index (newest CPU torch lookup returns nothing)."""
    from reprolab.sandbox import wheel_cache

    monkeypatch.setattr(wheel_cache, "index_fetch", lambda url, headers: None)


@pytest.fixture(autouse=True)
def removed_images(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Unit tests never call the real `docker rmi`; records the run ids cleaned up instead."""
    from reprolab.sandbox import docker

    calls: list[str] = []

    def record(run_id: str, **_: object) -> list[str]:
        calls.append(run_id)
        return []

    monkeypatch.setattr(docker, "remove_run_images", record)
    return calls
