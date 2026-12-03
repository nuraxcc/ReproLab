"""LLM fixer: a `Fixer` (FixContext -> Fix | None) for errors the rule-based fixers miss.

The model may propose exactly one change from a closed set; everything else is rejected:
- pin   <package already required> <spec>
- unpin <package already required>
- add   <package from the well-known allowlist (py_imports)> [spec]
- python <version from PYTHON_LADDER>
Package names and specifiers are validated with the same grammar as the rule-based fixers;
nothing the model writes is executed. Meant to be appended LAST to the fixer chains.
"""

import re
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError, field_validator

from reprolab.agents.env_fixers import (
    PYTHON_LADDER,
    Fix,
    FixContext,
    canonical_name,
    parse_requirement,
    strip_buildkit_prefixes,
)
from reprolab.agents.py_imports import IMPORT_TO_PACKAGE, KNOWN_SAME_NAME
from reprolab.llm.client import LLMClient, LLMError, clip, strip_control
from reprolab.llm.prompts import FIXER_SYSTEM, FIXER_TOOL
from reprolab.tracing import Tracer

MAX_ERROR_CHARS = 6000
MAX_REQUIREMENTS = 150
DEFAULT_MAX_FIX_CALLS = 3

_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,99}$")
_SPEC_ITEM = r"(?:===|==|!=|<=|>=|~=|<|>)\s*[0-9][0-9A-Za-z.*+!_-]*"
_SPEC_RE = re.compile(rf"^{_SPEC_ITEM}(?:\s*,\s*{_SPEC_ITEM})*$")

ALLOWED_NEW_PACKAGES = frozenset(
    canonical_name(p) for p in (*IMPORT_TO_PACKAGE.values(), *KNOWN_SAME_NAME)
)


class FixProposal(BaseModel):
    action: Literal["pin", "unpin", "add", "python", "none"]
    package: str | None = Field(default=None, max_length=100)
    spec: str | None = Field(default=None, max_length=100)
    python_version: str | None = Field(default=None, max_length=10)
    rationale: str = Field(default="", max_length=2000)

    @field_validator("package", "spec", "python_version")
    @classmethod
    def _strip(cls, value: str | None) -> str | None:
        return value.strip() or None if value is not None else None

    @field_validator("rationale")
    @classmethod
    def _short(cls, value: str) -> str:
        return clip(" ".join(strip_control(value).split()), 200)


def apply_proposal(p: FixProposal, ctx: FixContext) -> tuple[Fix | None, str]:
    """(Fix, description) or (None, rejection reason). Pure: no I/O."""
    reqs = list(ctx.requirements)
    if p.action == "none":
        return None, "model found no applicable change"
    if p.action == "python":
        version = p.python_version or ""
        if version not in PYTHON_LADDER:
            return None, f"python version must be one of {', '.join(PYTHON_LADDER)}"
        if version == ctx.python_version:
            return None, "python version unchanged"
        return Fix(tuple(reqs), version, (f"LLM fixer: python {version}",)), f"python {version}"

    if not p.package or not _NAME_RE.match(p.package):
        return None, "invalid package name"
    key = canonical_name(p.package)
    index = next(
        (i for i, line in enumerate(reqs) if (r := parse_requirement(line)) and r.key == key),
        None,
    )
    spec = (p.spec or "").replace(" ", "")
    if spec and not _SPEC_RE.match(spec):
        return None, "invalid version specifier"

    if p.action == "add":
        if index is not None:
            return None, "package is already required"
        if key not in ALLOWED_NEW_PACKAGES:
            return None, "package is not on the well-known allowlist"
        line = f"{p.package}{spec}"
        return _fix(ctx, [*reqs, line], f"add {line}")

    if index is None:
        return None, "package is not in the requirements"
    req = parse_requirement(reqs[index])
    assert req is not None
    if p.action == "pin":
        if not spec:
            return None, "pin needs a version specifier"
        reqs[index] = req.with_spec(spec)
        return _fix(ctx, reqs, f"pin {req.name}{spec}")
    # unpin
    if not req.spec:
        return None, "package is not pinned"
    reqs[index] = req.unpinned()
    return _fix(ctx, reqs, f"unpin {req.name}")


def _fix(ctx: FixContext, reqs: list[str], what: str) -> tuple[Fix, str]:
    return Fix(tuple(reqs), ctx.python_version, (f"LLM fixer: {what}",)), what


@dataclass
class LLMFixer:
    client: LLMClient
    max_calls: int = DEFAULT_MAX_FIX_CALLS
    tracer: Tracer | None = None
    agent: str = "env_builder"
    calls: int = 0

    name = "llm_fixer"

    def bind(self, tracer: Tracer | None) -> None:
        # новый trace = новый прогон: счётчик вызовов начинается заново
        if tracer is not self.tracer:
            self.calls = 0
        self.tracer = tracer

    def __call__(self, ctx: FixContext) -> Fix | None:
        # фиксер не должен ронять Env Builder: любые сбои -> None
        if self.calls >= self.max_calls or not self.client.available():
            return None
        self.calls += 1
        tracer = self.tracer or self.client.tracer
        try:
            raw = self.client.call_tool(
                purpose="fix_env",
                agent=self.agent,
                system=FIXER_SYSTEM,
                user=self._prompt(ctx),
                tool=FIXER_TOOL,
                max_tokens=600,
                tracer=tracer,
            )
        except LLMError as exc:
            self._emit(tracer, None, False, str(exc))
            return None
        except Exception as exc:
            self._emit(tracer, None, False, f"unexpected error: {type(exc).__name__}")
            return None
        try:
            proposal = FixProposal.model_validate(raw)
        except ValidationError:
            self._emit(tracer, raw, False, "action outside the allowed set or invalid shape")
            return None
        fix, info = apply_proposal(proposal, ctx)
        self._emit(tracer, proposal.model_dump(), fix is not None, info)
        return fix

    @staticmethod
    def _prompt(ctx: FixContext) -> str:
        error = clip(strip_control(strip_buildkit_prefixes(ctx.error)), MAX_ERROR_CHARS, tail=True)
        reqs = "\n".join(ctx.requirements[:MAX_REQUIREMENTS])
        return (
            f"Python version: {ctx.python_version}\n"
            f"Allowed python versions: {', '.join(PYTHON_LADDER)}\n"
            f"<requirements>\n{reqs}\n</requirements>\n"
            f"<error>\n{error}\n</error>"
        )

    def _emit(self, tracer: Tracer | None, proposal: Any, accepted: bool, info: str | None) -> None:
        if tracer is None:
            return
        shown = None
        if isinstance(proposal, dict):
            # только ожидаемые поля, обрезанные; модельный текст — недоверенные данные
            keys = FIXER_TOOL.input_schema["properties"]
            shown = {k: clip(str(proposal.get(k)), 200) for k in keys}
        tracer.emit(self.agent, "llm_fix_proposed", proposal=shown, accepted=accepted, info=info)


def make_llm_fixer(
    client: LLMClient, *, tracer: Tracer | None = None, max_calls: int = DEFAULT_MAX_FIX_CALLS
) -> LLMFixer:
    """Fixer compatible with `env_fixers.Fixer`. Append it LAST to the fixer chains."""
    return LLMFixer(client, max_calls=max_calls, tracer=tracer)


__all__ = ["ALLOWED_NEW_PACKAGES", "FixProposal", "LLMFixer", "apply_proposal", "make_llm_fixer"]
