"""Shared state passed through the pipeline. Every agent is `RunState -> RunState`."""

import re
import uuid
from pathlib import PurePosixPath, PureWindowsPath
from typing import Any, Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, Field, field_validator, model_validator

from reprolab.schemas import ClaimCheck, EnvSpec, PaperSpec, RepoSpec, ReproReport, RunResult
from reprolab.security import redact_url

MAX_CLAIMS = 20
MAX_PATTERN_LEN = 200
MAX_COMMAND_ARGS = 20
MAX_ARG_LEN = 200
MAX_WORKDIR_LEN = 200
MIN_TIME_LIMIT_S = 60
MAX_TIME_LIMIT_S = 7200


def _no_control_chars(value: str, field: str) -> str:
    if any(ord(ch) < 32 and ch != "\t" for ch in value):
        raise ValueError(f"{field} must not contain control characters")
    return value


def check_command(value: list[str] | None) -> list[str] | None:
    # argv-список, оболочка никогда не используется, поэтому метасимволы не запрещаем
    if value is None:
        return None
    for arg in value:
        if len(arg) > MAX_ARG_LEN:
            raise ValueError(f"each command argument must be at most {MAX_ARG_LEN} characters")
        if "\x00" in arg:
            raise ValueError("command arguments must not contain NUL characters")
    if not value[0].strip():
        raise ValueError("command[0] must not be empty")
    return value


def check_workdir(value: str | None) -> str | None:
    if value is None:
        return None
    value = _no_control_chars(value.strip(), "workdir").replace("\\", "/")
    if value in ("", "."):
        return None
    if PurePosixPath(value).is_absolute() or PureWindowsPath(value).drive:
        raise ValueError("workdir must be relative to the repository root")
    parts = [p for p in value.split("/") if p not in ("", ".")]
    if ".." in parts:
        raise ValueError("workdir must not contain '..'")
    return "/".join(parts) or None


class ClaimInput(BaseModel):
    """User-supplied claim (contract v2). Numbers are compared by code, never by an LLM."""

    id: str | None = Field(default=None, max_length=40)
    description: str = Field(min_length=1, max_length=300)
    metric: str = Field(min_length=1, max_length=100)
    value: float = Field(allow_inf_nan=False)
    tolerance: float = Field(default=0.5, ge=0, allow_inf_nan=False)
    unit: str | None = Field(default=None, max_length=20)
    # regex с ОДНОЙ группой захвата, применяется к stdout прогона
    pattern: str | None = Field(default=None, max_length=MAX_PATTERN_LEN)
    scale: float = Field(default=1.0, allow_inf_nan=False)
    # разброс из статьи (std по seed): расширяет допуск при сравнении среднего
    std: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    # v2.2: своя команда для этого claim (другой датасет и т.п.); None — общая команда прогона
    command: list[str] | None = Field(default=None, min_length=1, max_length=MAX_COMMAND_ARGS)
    workdir: str | None = Field(default=None, max_length=MAX_WORKDIR_LEN)

    @field_validator("command")
    @classmethod
    def _claim_command(cls, value: list[str] | None) -> list[str] | None:
        return check_command(value)

    @field_validator("workdir")
    @classmethod
    def _claim_workdir(cls, value: str | None) -> str | None:
        return check_workdir(value)

    @field_validator("id", "description", "metric", "unit")
    @classmethod
    def _text(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return _no_control_chars(value.strip(), "text fields") or None

    @field_validator("description", "metric")
    @classmethod
    def _required(cls, value: str | None) -> str:
        if not value:
            raise ValueError("must not be empty")
        return value

    @field_validator("pattern")
    @classmethod
    def _pattern(cls, value: str | None) -> str | None:
        if value is None or value == "":
            return None
        try:
            compiled = re.compile(value)
        except re.error as exc:
            raise ValueError(f"pattern is not a valid regex: {exc.msg}") from None
        if compiled.groups != 1:
            raise ValueError(f"pattern must have exactly 1 capture group, got {compiled.groups}")
        return value


MAX_DATA_ITEMS = 10
MAX_URL_LEN = 500
TORCHVISION_DATASETS = ("CIFAR10", "CIFAR100", "MNIST", "FashionMNIST")
_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")


def relative_repo_path(value: str, field: str) -> str:
    """Normalized path relative to the repository root; rejects absolute paths and `..`."""
    value = _no_control_chars(value.strip(), field).replace("\\", "/")
    if PurePosixPath(value).is_absolute() or PureWindowsPath(value).drive:
        raise ValueError(f"{field} must be relative to the repository root")
    parts = [p for p in value.split("/") if p not in ("", ".")]
    if ".." in parts:
        raise ValueError(f"{field} must not contain '..'")
    if not parts:
        raise ValueError(f"{field} must not be empty")
    if any(not re.fullmatch(r"[A-Za-z0-9._ +=@-]+", p) for p in parts):
        raise ValueError(f"{field} contains unsupported characters")
    return "/".join(parts)


class DataItem(BaseModel):
    """Dataset prepared by ReproLab before the run (contract v2.1), never by the author's code.

    - `torchvision`: `torchvision.datasets.<name>(root, train=..., download=True)`;
    - `url`: an https file saved (and optionally extracted) into `dest`.
    Paths are relative to the repository root inside the container.
    """

    kind: Literal["torchvision", "url"]
    name: str | None = None
    root: str = "data"
    split: Literal["train", "test", "both"] = "both"
    url: str | None = Field(default=None, max_length=MAX_URL_LEN)
    sha256: str | None = None
    dest: str | None = None
    extract: Literal["zip", "tar.gz", "none"] = "none"

    @field_validator("root", "dest")
    @classmethod
    def _paths(cls, value: str | None) -> str | None:
        return None if value is None else relative_repo_path(value, "data path")

    @field_validator("sha256")
    @classmethod
    def _sha(cls, value: str | None) -> str | None:
        if value is None or value == "":
            return None
        if not _SHA256_RE.match(value):
            raise ValueError("sha256 must be 64 hex characters")
        return value.lower()

    @model_validator(mode="after")
    def _kind_fields(self) -> "DataItem":
        if self.kind == "torchvision":
            if self.name not in TORCHVISION_DATASETS:
                raise ValueError(f"torchvision dataset must be one of {TORCHVISION_DATASETS}")
            return self
        if not self.url:
            raise ValueError("url is required for kind 'url'")
        _no_control_chars(self.url, "url")
        parsed = urlsplit(self.url)
        host = (parsed.hostname or "").lower()
        if parsed.scheme != "https" or not host or parsed.username or parsed.password:
            raise ValueError("url must be https:// without credentials")
        # без IP-литералов и внутренних имён: подготовка данных идёт с сетью
        if (
            host == "localhost"
            or "." not in host
            or re.fullmatch(r"[0-9.]+|\[?[0-9a-f:]+\]?", host)
        ):
            raise ValueError("url host must be a public DNS name")
        if self.dest is None:
            self.dest = "data"
        return self


class RunInput(BaseModel):
    repo_url: str
    arxiv_id: str | None = None
    paper_path: str | None = None
    gpu_budget_hours: float = Field(default=2.0, gt=0, allow_inf_nan=False)
    # naive = базовая линия по README: 1 попытка, без фиксеров и без починки импортов
    mode: Literal["repair", "naive"] = "repair"
    claims: list[ClaimInput] = Field(default_factory=list, max_length=MAX_CLAIMS)
    command: list[str] | None = Field(default=None, min_length=1, max_length=MAX_COMMAND_ARGS)
    workdir: str | None = Field(default=None, max_length=MAX_WORKDIR_LEN)
    time_limit_s: int = Field(default=1800, ge=MIN_TIME_LIMIT_S, le=MAX_TIME_LIMIT_S)
    # v2.1: датасеты, которые ReproLab скачивает сам до прогона (код авторов сети не получает)
    data: list[DataItem] = Field(default_factory=list, max_length=MAX_DATA_ITEMS)
    # v2.1: явное согласие дать сеть коду авторов во время прогона — только для доверенных репо
    allow_network_during_run: bool = False
    # Research Protocol: повторов каждой команды; None — из benchmark, иначе 5
    repeats: int | None = Field(default=None, ge=1, le=10)

    @field_validator("command")
    @classmethod
    def _command(cls, value: list[str] | None) -> list[str] | None:
        return check_command(value)

    @field_validator("workdir")
    @classmethod
    def _workdir(cls, value: str | None) -> str | None:
        return check_workdir(value)

    @model_validator(mode="after")
    def _claim_ids(self) -> "RunInput":
        used = {c.id for c in self.claims if c.id}
        if len(used) != sum(1 for c in self.claims if c.id):
            raise ValueError("claim ids must be unique")
        n = 0
        claims: list[ClaimInput] = []
        for claim in self.claims:
            if not claim.id:
                n += 1
                while f"c{n}" in used:
                    n += 1
                used.add(f"c{n}")
                # копия, чтобы не менять объект вызывающего
                claim = claim.model_copy(update={"id": f"c{n}"})
            claims.append(claim)
        self.claims = claims
        return self

    @property
    def safe_repo_url(self) -> str:
        return redact_url(self.repo_url)

    def safe_dump(self) -> dict[str, Any]:
        """`model_dump()` with credentials removed from the repository URL (for traces)."""
        return {**self.model_dump(), "repo_url": self.safe_repo_url}


class RunState(BaseModel):
    run_id: str = Field(default_factory=lambda: f"run-{uuid.uuid4().hex[:8]}")
    input: RunInput
    paper: PaperSpec | None = None
    repo: RepoSpec | None = None
    env: EnvSpec | None = None
    runs: list[RunResult] = Field(default_factory=list)
    claim_checks: list[ClaimCheck] = Field(default_factory=list)
    report: ReproReport | None = None
    failed_stage: str | None = None
    failure_reason: str | None = None

    @property
    def failed(self) -> bool:
        return self.failed_stage is not None
