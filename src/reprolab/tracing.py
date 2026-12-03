"""JSONL trace of a run. The demo UI will replay these events (ADR-0004)."""

import json
import math
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


def json_safe(obj: Any) -> Any:
    """Replace NaN/inf with None so the output is strict JSON (browsers reject NaN)."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: json_safe(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [json_safe(v) for v in obj]
    return obj


def dumps_strict(obj: Any, **kwargs: Any) -> str:
    """json.dumps that never emits NaN/Infinity literals."""
    return json.dumps(json_safe(obj), allow_nan=False, default=str, **kwargs)


class Tracer:
    def __init__(self, run_id: str, path: Path | None = None) -> None:
        self.run_id = run_id
        self.path = path
        self.events: list[dict[str, Any]] = []
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)

    def emit(self, agent: str | None, event: str, **data: Any) -> None:
        record = {
            "ts": datetime.now(UTC).isoformat(timespec="milliseconds"),
            "run_id": self.run_id,
            "agent": agent,
            "event": event,
            "data": data,
        }
        self.events.append(record)
        if self.path is not None:
            with self.path.open("a", encoding="utf-8") as f:
                f.write(dumps_strict(record, ensure_ascii=False) + "\n")
