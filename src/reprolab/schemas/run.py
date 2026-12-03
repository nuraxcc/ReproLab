"""Output of the Experiment Runner agent."""

from pydantic import BaseModel, Field


class RunResult(BaseModel):
    command: list[str]
    claim_ids: list[str] = Field(default_factory=list)
    exit_code: int | None = None
    smoke_ok: bool = False
    completed: bool = False
    # True, если само обучение урезано: полный прогон упёрся в лимит времени
    # (claim вне допуска -> partial, а не fail)
    budget_scaled: bool = False
    # повторов меньше запрошенного (бюджет или детерминизм); обучение полное, fail остаётся fail
    repeats_reduced: bool = False
    gpu_hours: float = Field(default=0.0, ge=0)
    metrics: dict[str, float] = Field(default_factory=dict)
    log_path: str | None = None
    # повторы одной команды: значения по claim id (metrics — их среднее)
    claim_values: dict[str, list[float]] = Field(default_factory=dict)
    repeats_requested: int = Field(default=1, ge=1)
    repeats_done: int = Field(default=0, ge=0)
    # повторы дали одинаковые значения (фиксированный seed) — повторять дальше бессмысленно
    deterministic: bool = False
