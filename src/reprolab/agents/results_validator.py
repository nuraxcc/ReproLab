"""Results Validator: maps claims to run metrics and compares them deterministically."""

from reprolab.schemas import Claim, ClaimStatus, RunResult
from reprolab.scoring import compare_claim
from reprolab.state import RunState
from reprolab.tracing import Tracer


class ResultsValidator:
    name = "results_validator"

    def __init__(self, default_tolerance: float | None = None) -> None:
        self.default_tolerance = default_tolerance

    def run(self, state: RunState, tracer: Tracer) -> RunState:
        if state.paper is None:
            raise ValueError("PaperSpec is missing")

        checks = []
        for claim in state.paper.claims:
            run = _run_for_claim(state.runs, claim.id)
            value = None
            values: list[float] = []
            if run is not None:
                values = list(run.claim_values.get(claim.id, []))
                # metrics (по имени метрики) — только для старых RunResult без claim_values:
                # иначе claim без своего значения получила бы число соседней claim с тем же metric
                if not run.claim_values and claim.metric is not None:
                    value = run.metrics.get(claim.metric)
            tol = claim.tolerance if claim.tolerance is not None else self.default_tolerance
            # урезанное обучение (прогон упёрся в лимит) -> вне допуска partial, не fail;
            # меньше повторов (repeats_reduced) на вердикт не влияет
            scaled = run.budget_scaled if run else False
            check = compare_claim(
                claim,
                value,
                tolerance=tol,
                budget_scaled=scaled,
                values=values or None,
            )
            if run is not None and run.deterministic and check.n_runs:
                check = check.model_copy(update={"deterministic": True})
            if scaled and check.n_runs:
                check = check.model_copy(update={"budget_scaled": True})
            if check.status == ClaimStatus.NOT_RUN and claim.is_quantitative:
                check = check.model_copy(update={"reason": _not_run_reason(state.runs, claim, run)})
            tracer.emit(self.name, "claim_checked", **check.model_dump(mode="json"))
            checks.append(check)

        return state.model_copy(update={"claim_checks": checks})


def _not_run_reason(runs: list[RunResult], claim: Claim, run: RunResult | None) -> str:
    """Why a quantitative claim got no value: the report must not blame the output wrongly."""
    if run is not None:
        return "metric not found in run output"
    if not any(claim.id in r.claim_ids for r in runs):
        if claim.pattern is None and claim.metric is None:
            return "no pattern or metric to read the value from the output"
        return "no command was run for this claim (time budget or command limit)"
    return "its command did not complete"


def _run_for_claim(runs: list[RunResult], claim_id: str) -> RunResult | None:
    # последний завершённый (или урезанный по времени) прогон, заявленный для этого claim
    for run in reversed(runs):
        if (run.completed or run.budget_scaled) and claim_id in run.claim_ids:
            return run
    return None
