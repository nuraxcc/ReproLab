"""Sandbox contract: build an isolated Python environment and execute commands in it (ADR-0002)."""

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

# сколько символов вывода храним — хвост лога обычно содержит саму ошибку
TAIL_CHARS = 4000


def tail(text: str, limit: int = TAIL_CHARS) -> str:
    return text if len(text) <= limit else text[-limit:]


@dataclass(frozen=True)
class BuildRequest:
    """Everything needed to build one environment attempt."""

    run_id: str
    attempt: int
    python_version: str
    requirements: tuple[str, ...] = ()
    # клон репозитория на хосте; копируется в окружение, сам не модифицируется
    repo_path: Path | None = None
    timeout_s: float = 3600.0
    # индекс только для torch/torchvision/torchaudio (CPU-сборки); None — обычный PyPI
    torch_index_url: str | None = None
    # вызывается примерно раз в 30 с во время долгой сборки: {"phase": ..., ...}
    progress: Callable[[dict[str, Any]], None] | None = field(default=None, compare=False)


@dataclass(frozen=True)
class BuildResult:
    succeeded: bool
    env_id: str | None = None
    stderr_tail: str = ""
    lockfile: str | None = None
    duration_s: float = 0.0


@dataclass(frozen=True)
class ExecResult:
    exit_code: int
    stdout_tail: str = ""
    stderr_tail: str = ""
    duration_s: float = 0.0
    timed_out: bool = False
    # почему процесс остановлен снаружи: "timeout" или "output_limit" (каталог вывода переполнен)
    stop_reason: str | None = None


class Sandbox(Protocol):
    def available(self) -> bool: ...

    def build(self, spec: BuildRequest) -> BuildResult: ...

    def exec(
        self,
        env_id: str,
        cmd: list[str],
        timeout: float,
        network: bool = False,
        out_dir: Path | None = None,
    ) -> ExecResult: ...
