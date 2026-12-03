"""Small, dependency-free statistics for the benchmark analysis (Research Protocol v1, sec. 6).

- `wilson`: Wilson score interval for a binomial proportion.
- `mcnemar_exact`: exact (binomial) two-sided McNemar test on the discordant pairs.
- `bootstrap_paired_diff`: percentile bootstrap CI for the difference of paired proportions.
"""

import math
import random
from collections.abc import Sequence
from dataclasses import dataclass

Z95 = 1.959963984540054  # квантиль N(0,1) для 95%


@dataclass(frozen=True)
class Proportion:
    k: int
    n: int
    p: float
    low: float
    high: float


def wilson(k: int, n: int, z: float = Z95) -> Proportion:
    """Wilson score interval. Raises ValueError for n <= 0 or k outside [0, n]."""
    if n <= 0:
        raise ValueError("n must be positive")
    if not 0 <= k <= n:
        raise ValueError("k must be in [0, n]")
    p = k / n
    z2 = z * z
    denom = 1 + z2 / n
    center = (p + z2 / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n)) / denom
    # на краях Wilson даёт ровно 0/1, убираем шум округления
    low = 0.0 if k == 0 else max(0.0, center - half)
    high = 1.0 if k == n else min(1.0, center + half)
    return Proportion(k, n, p, low, high)


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value.

    b = pairs where only the first condition succeeded, c = only the second. Under H0 the
    discordant pairs split Binomial(b + c, 0.5); p = min(1, 2 * P(X <= min(b, c))).
    """
    if b < 0 or c < 0:
        raise ValueError("counts must be non-negative")
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return float(min(1.0, 2 * tail))


def bootstrap_paired_diff(
    pairs: Sequence[tuple[bool, bool]],
    *,
    n_boot: int = 10_000,
    seed: int = 0,
    alpha: float = 0.05,
) -> tuple[float, float, float]:
    """(observed diff, low, high) for mean(second) - mean(first) over paired outcomes.

    Pairs are resampled with replacement (keeps the pairing); percentile interval. The same
    seed always gives the same interval.
    """
    if not pairs:
        raise ValueError("no pairs")
    if n_boot < 1 or not 0 < alpha < 1:
        raise ValueError("bad n_boot/alpha")
    diffs_per_pair = [int(b) - int(a) for a, b in pairs]
    n = len(diffs_per_pair)
    observed = sum(diffs_per_pair) / n
    rng = random.Random(seed)
    stats = sorted(sum(rng.choices(diffs_per_pair, k=n)) / n for _ in range(n_boot))
    lo_i = max(0, math.floor((alpha / 2) * n_boot))
    hi_i = min(n_boot - 1, math.ceil((1 - alpha / 2) * n_boot) - 1)
    return observed, stats[lo_i], stats[hi_i]
