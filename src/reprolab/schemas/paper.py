"""Output of the Paper Parser agent."""

from enum import StrEnum

from pydantic import BaseModel, Field


class MetricDirection(StrEnum):
    LOWER_IS_BETTER = "lower_is_better"
    HIGHER_IS_BETTER = "higher_is_better"


class Claim(BaseModel):
    """A single quantitative or qualitative statement from the paper."""

    id: str
    description: str
    metric: str | None = None
    value: float | None = None
    unit: str | None = None
    direction: MetricDirection | None = None
    # где в статье найдено (например "Table 6"), нужно для отчёта
    source: str | None = None
    # допуск по умолчанию; Validator может переопределить по разбросу сидов
    tolerance: float | None = Field(default=None, ge=0)
    # как Experiment Runner достаёт значение из stdout: regex с одной группой и множитель
    pattern: str | None = None
    scale: float = 1.0
    # разброс из статьи (std по seed), расширяет допуск при сравнении среднего
    std: float | None = Field(default=None, ge=0)
    # своя команда для этого claim (например, другой --dataset); None — общая команда
    command: list[str] | None = None
    workdir: str | None = None

    @property
    def is_quantitative(self) -> bool:
        return self.value is not None


class PaperSpec(BaseModel):
    title: str
    arxiv_id: str | None = None
    datasets: list[str] = Field(default_factory=list)
    hyperparams: dict[str, str | float | int] = Field(default_factory=dict)
    claims: list[Claim] = Field(default_factory=list)
