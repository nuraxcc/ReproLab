"""Reproducibility score = w_env*env + w_exec*exec + w_claims*claims (ADR-0003)."""

import math

from pydantic import BaseModel, Field, model_validator

from reprolab.schemas import ClaimStatus, PyramidLevel, ScoreBreakdown
from reprolab.state import RunState

CLAIM_VALUE: dict[ClaimStatus, float] = {
    ClaimStatus.PASS: 1.0,
    ClaimStatus.PARTIAL: 0.5,
    ClaimStatus.FAIL: 0.0,
    ClaimStatus.NOT_RUN: 0.0,
}


class ScoreWeights(BaseModel):
    env: float = Field(default=0.25, ge=0)
    exec: float = Field(default=0.25, ge=0)
    claims: float = Field(default=0.5, ge=0)
    # штраф за каждую неудачную попытку сборки среды
    env_retry_penalty: float = Field(default=0.2, ge=0, le=1)

    @model_validator(mode="after")
    def _weights_sum_to_one(self) -> "ScoreWeights":
        if not math.isclose(self.env + self.exec + self.claims, 1.0, abs_tol=1e-9):
            raise ValueError("env + exec + claims weights must sum to 1")
        return self


def compute_score(
    state: RunState, level: PyramidLevel | None, weights: ScoreWeights | None = None
) -> ScoreBreakdown:
    w = weights or ScoreWeights()

    # среда засчитывается, только когда импорты работают (L2): образ, в котором код не
    # импортируется, не лучше несобранного. Штраф — за каждую попытку до рабочей, включая
    # попытки «собралось, но импорт падает»; иначе L1 получал бы env выше, чем L2
    env = 0.0
    if state.env is not None and state.env.imports_ok:
        failed = max(0, len(state.env.attempts) - 1)
        env = max(0.0, 1.0 - w.env_retry_penalty * failed)

    if level is not None and level >= PyramidLevel.EXPERIMENT_COMPLETES:
        exec_ = 1.0
    elif level is not None and level >= PyramidLevel.ENTRYPOINT_RUNS:
        exec_ = 0.5
    else:
        exec_ = 0.0

    checks = state.claim_checks
    claims = sum(CLAIM_VALUE[c.status] for c in checks) / len(checks) if checks else 0.0

    total = w.env * env + w.exec * exec_ + w.claims * claims
    return ScoreBreakdown(env=env, exec=exec_, claims=claims, total=round(total, 6))
