"""Optional LLM layer (Claude via the user's own ANTHROPIC_API_KEY).

Entry point for pipeline owners: `build_llm_components()` returns `None` when the layer is
disabled (no `anthropic` package or no key), so every call site is `if llm is not None: ...`.
See docs/LLM.md and docs/CONTRACT-v2.md, section "v2.2 LLM".
"""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from reprolab.llm.claims import ClaimExtraction, ClaimExtractor
from reprolab.llm.client import (
    LLMClient,
    LLMError,
    ScriptedTransport,
    Transport,
    available,
    build_client,
    llm_status,
)
from reprolab.llm.fixer import LLMFixer, make_llm_fixer
from reprolab.llm.mapping import ClaimCommandMapper, MappingProposal, MappingResult
from reprolab.tracing import Tracer


@dataclass
class LLMComponents:
    client: LLMClient
    claims: ClaimExtractor
    mapper: ClaimCommandMapper
    fixer: LLMFixer

    def bind(self, tracer: Tracer | None) -> None:
        """Send all LLM events of the current run to `tracer` (call at the start of run())."""
        self.client.bind(tracer)
        self.fixer.bind(tracer)


def build_llm_components(
    tracer: Tracer | None = None,
    *,
    agent: str = "llm",
    env: Mapping[str, str] | None = None,
    dotenv_path: Path | None = Path(".env"),
    transport: Transport | None = None,
) -> LLMComponents | None:
    """Components, or None (and an `llm_disabled` trace event if a tracer is given)."""
    client, reason = build_client(env=env, dotenv_path=dotenv_path, transport=transport)
    if client is None:
        if tracer is not None:
            tracer.emit(agent, "llm_disabled", reason=reason)
        return None
    components = LLMComponents(
        client=client,
        claims=ClaimExtractor(client),
        mapper=ClaimCommandMapper(client),
        fixer=make_llm_fixer(client),
    )
    components.bind(tracer)
    return components


def summarize_llm_usage(events: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Token totals from trace records (`llm_call` events) — for reports and cost estimates."""
    calls = input_tokens = output_tokens = cache_read = 0
    models: set[str] = set()
    for record in events:
        if record.get("event") != "llm_call":
            continue
        data = record.get("data") or {}
        calls += 1
        input_tokens += int(data.get("input_tokens") or 0)
        output_tokens += int(data.get("output_tokens") or 0)
        cache_read += int(data.get("cache_read_tokens") or 0)
        if data.get("model"):
            models.add(str(data["model"]))
    return {
        "calls": calls,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "cache_read_tokens": cache_read,
        "models": sorted(models),
    }


__all__ = [
    "ClaimCommandMapper",
    "ClaimExtraction",
    "ClaimExtractor",
    "LLMClient",
    "LLMComponents",
    "LLMError",
    "LLMFixer",
    "MappingProposal",
    "MappingResult",
    "ScriptedTransport",
    "available",
    "build_llm_components",
    "llm_status",
    "make_llm_fixer",
    "summarize_llm_usage",
]
