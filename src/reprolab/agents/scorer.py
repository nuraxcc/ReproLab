"""Reproducibility Scorer: pure formula, runs even when an earlier stage failed."""

from reprolab.schemas import ReproReport
from reprolab.scoring import ScoreWeights, compute_score, level_reached
from reprolab.state import RunState
from reprolab.tracing import Tracer


class ReproducibilityScorer:
    name = "scorer"

    def __init__(self, weights: ScoreWeights | None = None) -> None:
        self.weights = weights or ScoreWeights()

    def run(self, state: RunState, tracer: Tracer) -> RunState:
        level, l5_partial = level_reached(state)
        score = compute_score(state, level, self.weights)
        report = ReproReport(
            run_id=state.run_id,
            paper_title=state.paper.title if state.paper else None,
            repo_url=state.input.safe_repo_url,
            level_reached=level,
            level5_partial=l5_partial,
            claim_checks=state.claim_checks,
            score=score,
            failed_stage=state.failed_stage,
            failure_reason=state.failure_reason,
        )
        tracer.emit(
            self.name,
            "scored",
            level=None if level is None else int(level),
            level5_partial=l5_partial,
            **score.model_dump(),
        )
        return state.model_copy(update={"report": report})
