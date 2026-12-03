"""Output of the Repository Analyzer agent."""

from pydantic import BaseModel, Field


class RunCommand(BaseModel):
    """Command that should reproduce one or more claims."""

    command: list[str]
    # каталог запуска относительно корня репо (README часто делает `cd subdir` перед python)
    workdir: str | None = None
    claim_ids: list[str] = Field(default_factory=list)
    # оценка времени, чтобы Runner мог уложиться в бюджет
    est_gpu_hours: float | None = Field(default=None, ge=0)


class RepoSpec(BaseModel):
    url: str
    commit: str | None = None
    framework: str | None = None
    entrypoints: list[str] = Field(default_factory=list)
    dependency_files: list[str] = Field(default_factory=list)
    python_version: str | None = None
    commands: list[RunCommand] = Field(default_factory=list)
    # локальный клон репозитория на хосте; Env Builder читает отсюда зависимости
    local_path: str | None = None
