"""Reproducibility pyramid L0-L5 (ADR-0003)."""

from collections.abc import Callable

from reprolab.schemas import ClaimStatus, PyramidLevel
from reprolab.state import RunState


def level_reached(state: RunState) -> tuple[PyramidLevel | None, bool]:
    """Return (highest level passed, whether L5 is partially passed).

    Levels are cumulative: a level counts only if all lower levels passed.
    L5 is fully passed only when EVERY claim was checked and is PASS on a full-length run.
    "partial" means at least one PASS but not all — including claims that were never
    checked (NOT_RUN): an unchecked claim must not be counted as reproduced, and a PASS
    from a budget-scaled run (cut by the time limit) is a partial result, not L5.
    """
    checks: list[Callable[[RunState], bool]] = [
        lambda s: s.repo is not None and bool(s.repo.entrypoints),
        # L1 — образ собрался (даже если зависимостей не нашли); честность обеспечивает L2:
        # пустая среда с падающими импортами дальше L1 не проходит
        lambda s: s.env is not None and s.env.succeeded,
        lambda s: s.env is not None and s.env.imports_ok,
        lambda s: any(r.smoke_ok for r in s.runs),
        lambda s: any(r.completed for r in s.runs),
    ]
    reached: PyramidLevel | None = None
    for level, check in zip(PyramidLevel, checks, strict=False):
        if not check(state):
            return reached, False
        reached = level

    claims = state.claim_checks
    passed = sum(c.status == ClaimStatus.PASS for c in claims)
    scaled = any(c.budget_scaled for c in claims)
    if claims and passed == len(claims) and not scaled:
        return PyramidLevel.METRICS_WITHIN_TOLERANCE, False
    return reached, passed > 0
