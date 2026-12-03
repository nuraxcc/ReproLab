"""Output of the Environment Builder agent."""

from pydantic import BaseModel, Field, computed_field


class EnvAttempt(BaseModel):
    number: int = Field(ge=1)
    python_version: str
    succeeded: bool
    error: str | None = None
    # что агент поменял перед этой попыткой (версии пакетов, базовый образ)
    changes: list[str] = Field(default_factory=list)


class EnvSpec(BaseModel):
    image: str | None = None
    lockfile: str | None = None
    attempts: list[EnvAttempt] = Field(default_factory=list)
    imports_ok: bool = False

    @computed_field  # type: ignore[prop-decorator]
    @property
    def succeeded(self) -> bool:
        return any(a.succeeded for a in self.attempts)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def retries(self) -> int:
        """Number of failed attempts before the first success (or all, if none succeeded)."""
        for i, attempt in enumerate(self.attempts):
            if attempt.succeeded:
                return i
        return len(self.attempts)
