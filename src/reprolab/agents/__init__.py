"""Pipeline agents. LLM-based ones are placeholders until their milestone."""

from pathlib import Path
from typing import Literal

from reprolab.agents.base import Agent, NotImplementedAgent
from reprolab.agents.env_builder import EnvBuilder
from reprolab.agents.env_fixers import DEFAULT_FIXERS, IMPORT_FIXERS
from reprolab.agents.experiment_runner import ExperimentRunner
from reprolab.agents.paper_parser import PaperParser
from reprolab.agents.repo_analyzer import RepoAnalyzer
from reprolab.agents.results_validator import ResultsValidator
from reprolab.agents.scorer import ReproducibilityScorer
from reprolab.sandbox import DockerSandbox

Mode = Literal["repair", "naive"]


def default_pipeline(
    workspace: Path = Path("workspace"),
    mode: Mode = "repair",
    *,
    memory: str | None = None,
    cpus: float | None = None,
    use_llm: bool = True,
    benchmarks_path: Path | None = None,
) -> list[Agent]:
    """Contract v2 order. `naive` = README baseline: one build attempt, no fixers/import repair.

    `memory` / `cpus` are container limits (`docker run --memory/--cpus`) for both sandboxes.
    The optional LLM layer (v2.2) is used only in `repair` mode and only if the `anthropic`
    package and an API key are available; otherwise everything stays deterministic.
    `benchmarks_path` is the suite yaml whose entry (commit, claims, command, data, repeats) applies
    to a repo URL; None = the bundled ReproLab-Mini list.
    """
    llm = None
    if mode == "repair" and use_llm:
        # ленивый импорт: reprolab.llm сам импортирует reprolab.agents
        from reprolab.llm import build_llm_components

        llm = build_llm_components()
    sandbox = DockerSandbox(workspace=workspace, memory=memory, cpus=cpus)
    if mode == "naive":
        env_builder = EnvBuilder(sandbox, max_attempts=1, fixers=[], repair_imports=False)
    elif mode == "repair":
        env_builder = (
            EnvBuilder(
                sandbox,
                fixers=[*DEFAULT_FIXERS, llm.fixer],
                import_fixers=[*IMPORT_FIXERS, llm.fixer],
            )
            if llm is not None
            else EnvBuilder(sandbox)
        )
    else:
        raise ValueError(f"unknown mode: {mode!r}")
    return [
        RepoAnalyzer(workspace=workspace, benchmarks_path=benchmarks_path),
        PaperParser(llm=llm, benchmarks_path=benchmarks_path),
        env_builder,
        ExperimentRunner(
            sandbox,
            gpu_sandbox=DockerSandbox(workspace=workspace, gpus=True, memory=memory, cpus=cpus),
            workspace=workspace,
            llm=llm,
            benchmarks_path=benchmarks_path,
        ),
        ResultsValidator(),
    ]


__all__ = [
    "Agent",
    "EnvBuilder",
    "ExperimentRunner",
    "NotImplementedAgent",
    "PaperParser",
    "RepoAnalyzer",
    "ReproducibilityScorer",
    "ResultsValidator",
    "default_pipeline",
]
