"""Linear state machine over agents (ADR-0001). Stops at the first failed stage, always scores."""

from reprolab.agents import Agent, ReproducibilityScorer, default_pipeline
from reprolab.state import RunState
from reprolab.tracing import Tracer


class Orchestrator:
    def __init__(
        self,
        agents: list[Agent] | None = None,
        scorer: ReproducibilityScorer | None = None,
    ) -> None:
        self.agents = agents if agents is not None else default_pipeline()
        self.scorer = scorer or ReproducibilityScorer()

    def run(self, state: RunState, tracer: Tracer) -> RunState:
        tracer.emit(None, "run_started", **state.input.safe_dump())
        for agent in self.agents:
            tracer.emit(agent.name, "stage_started")
            try:
                state = agent.run(state, tracer)
            except Exception as exc:  # агент упал — фиксируем стадию, но отчёт всё равно строим
                # агент может приложить частичный результат (например, неудачные попытки сборки)
                partial = getattr(exc, "state", None)
                if isinstance(partial, RunState):
                    state = partial
                state = state.model_copy(
                    update={
                        "failed_stage": agent.name,
                        "failure_reason": f"{type(exc).__name__}: {exc}",
                    }
                )
                tracer.emit(agent.name, "stage_failed", error=state.failure_reason)
                break
            tracer.emit(agent.name, "stage_completed")

        state = self.scorer.run(state, tracer)
        tracer.emit(None, "run_finished", failed_stage=state.failed_stage)
        return state
