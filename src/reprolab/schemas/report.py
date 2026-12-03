"""Outputs of the Results Validator and the Reproducibility Scorer."""

from enum import IntEnum, StrEnum

from pydantic import BaseModel, Field


class ClaimStatus(StrEnum):
    PASS = "pass"
    # не хватило бюджета на полное воспроизведение — это не то же самое, что fail
    PARTIAL = "partial"
    FAIL = "fail"
    NOT_RUN = "not_run"


class ClaimCheck(BaseModel):
    claim_id: str
    paper_value: float | None = None
    reproduced_value: float | None = None
    tolerance: float | None = None
    status: ClaimStatus
    reason: str | None = None
    # повторы: reproduced_value = mean; допуск = max(tolerance, std статьи, 2*SE)
    n_runs: int | None = None
    values: list[float] = Field(default_factory=list)
    mean: float | None = None
    std: float | None = None
    paper_std: float | None = None
    effective_tolerance: float | None = None
    # прогоны дали одинаковые значения: расхождение систематическое, а не шум seed
    deterministic: bool | None = None
    # значение получено из урезанного по бюджету прогона: даже pass не даёт L5
    budget_scaled: bool | None = None

    @property
    def delta(self) -> float | None:
        if self.paper_value is None or self.reproduced_value is None:
            return None
        return self.reproduced_value - self.paper_value


class PyramidLevel(IntEnum):
    """Reproducibility pyramid, see ADR-0003."""

    REPO_ANALYZED = 0
    DEPS_RESOLVED = 1
    IMPORTS_OK = 2
    ENTRYPOINT_RUNS = 3
    EXPERIMENT_COMPLETES = 4
    METRICS_WITHIN_TOLERANCE = 5


class ScoreBreakdown(BaseModel):
    env: float = Field(ge=0, le=1)
    exec: float = Field(ge=0, le=1)
    claims: float = Field(ge=0, le=1)
    total: float = Field(ge=0, le=1)


class ReproReport(BaseModel):
    run_id: str
    paper_title: str | None = None
    repo_url: str | None = None
    # None — не пройден даже L0
    level_reached: PyramidLevel | None = None
    level5_partial: bool = False
    claim_checks: list[ClaimCheck] = Field(default_factory=list)
    score: ScoreBreakdown
    failed_stage: str | None = None
    failure_reason: str | None = None
