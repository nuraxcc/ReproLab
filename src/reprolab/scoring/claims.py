"""Compare one paper claim with a reproduced value (or the mean of repeated runs)."""

import math
from collections.abc import Sequence

from reprolab.schemas import Claim, ClaimCheck, ClaimStatus


def compare_claim(
    claim: Claim,
    reproduced: float | None,
    *,
    tolerance: float | None = None,
    budget_scaled: bool = False,
    values: Sequence[float] | None = None,
) -> ClaimCheck:
    """Return a ClaimCheck.

    Rules (pre-registered in the Research Protocol):
    - no reproduced value -> NOT_RUN;
    - with `values` (repeated runs) the MEAN is compared, `reproduced` is ignored;
    - effective tolerance = max(tolerance, claim.std or 0, 2 × SE of our runs when n >= 2);
    - |mean - paper| <= effective tolerance -> PASS (symmetric: "better" is still a discrepancy);
    - outside it on a budget-scaled run -> PARTIAL, otherwise FAIL.
    """
    if not claim.is_quantitative:
        return ClaimCheck(
            claim_id=claim.id,
            status=ClaimStatus.NOT_RUN,
            reason="qualitative claims are not checked yet",
        )

    tol = tolerance if tolerance is not None else claim.tolerance
    if tol is None:
        raise ValueError(f"claim {claim.id!r} has no tolerance")
    if tol < 0:
        raise ValueError("tolerance must be non-negative")

    paper_value = claim.value
    assert paper_value is not None  # гарантировано is_quantitative

    runs = list(values) if values else ([reproduced] if reproduced is not None else [])
    if not runs:
        return ClaimCheck(
            claim_id=claim.id,
            paper_value=paper_value,
            tolerance=tol,
            status=ClaimStatus.NOT_RUN,
            reason="metric not found in run output",
            paper_std=claim.std,
        )

    n = len(runs)
    mean = sum(runs) / n
    std = math.sqrt(sum((v - mean) ** 2 for v in runs) / (n - 1)) if n >= 2 else None
    se = std / math.sqrt(n) if std is not None else 0.0
    effective = max(tol, claim.std or 0.0, 2 * se)

    delta = mean - paper_value
    if abs(delta) <= effective:
        status, reason = ClaimStatus.PASS, None
    elif budget_scaled:
        status, reason = ClaimStatus.PARTIAL, "outside tolerance on a budget-scaled run"
    else:
        what = "|mean-paper|" if n > 1 else "|delta|"
        status, reason = (
            ClaimStatus.FAIL,
            f"{what}={abs(delta):.4g} exceeds tolerance {effective:.4g}",
        )

    return ClaimCheck(
        claim_id=claim.id,
        paper_value=paper_value,
        reproduced_value=round(mean, 6),
        tolerance=tol,
        status=status,
        reason=reason,
        n_runs=n,
        values=runs,
        mean=round(mean, 6),
        std=None if std is None else round(std, 6),
        paper_std=claim.std,
        effective_tolerance=round(effective, 6),
    )
