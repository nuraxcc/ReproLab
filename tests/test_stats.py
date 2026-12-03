import math

import pytest

from reprolab.stats import bootstrap_paired_diff, mcnemar_exact, wilson


def test_wilson_known_values() -> None:
    # k=5, n=10: классический пример, [0.2366, 0.7634]
    w = wilson(5, 10)
    assert w.p == 0.5
    assert w.low == pytest.approx(0.2366, abs=1e-4)
    assert w.high == pytest.approx(0.7634, abs=1e-4)
    # k=0, n=10: верхняя граница 0.2775, нижняя ровно 0
    w0 = wilson(0, 10)
    assert w0.low == 0.0
    assert w0.high == pytest.approx(0.2775, abs=1e-4)
    w1 = wilson(10, 10)
    assert w1.high == 1.0
    assert w1.low == pytest.approx(0.7225, abs=1e-4)
    w3 = wilson(81, 263)
    assert w3.low == pytest.approx(0.2553, abs=1e-3)
    assert w3.high == pytest.approx(0.3662, abs=1e-3)


@pytest.mark.parametrize(("k", "n"), [(0, 0), (-1, 5), (6, 5)])
def test_wilson_rejects_bad_input(k: int, n: int) -> None:
    with pytest.raises(ValueError):
        wilson(k, n)


def test_mcnemar_exact_known_values() -> None:
    assert mcnemar_exact(0, 0) == 1.0
    assert mcnemar_exact(0, 6) == pytest.approx(2 / 64)
    assert mcnemar_exact(1, 5) == pytest.approx(2 * 7 / 64)
    assert mcnemar_exact(5, 1) == mcnemar_exact(1, 5)
    assert mcnemar_exact(3, 3) == 1.0
    # 0 vs 10: 2 / 1024
    assert mcnemar_exact(0, 10) == pytest.approx(0.001953125)
    with pytest.raises(ValueError):
        mcnemar_exact(-1, 2)


def test_bootstrap_is_seeded_and_brackets_observed() -> None:
    pairs = [(False, True)] * 6 + [(True, True)] * 3 + [(False, False)] * 3
    a = bootstrap_paired_diff(pairs, n_boot=2000, seed=7)
    b = bootstrap_paired_diff(pairs, n_boot=2000, seed=7)
    assert a == b
    diff, lo, hi = a
    assert diff == pytest.approx(0.5)
    assert lo <= diff <= hi
    assert 0 < lo < hi <= 1


def test_bootstrap_degenerate_and_errors() -> None:
    assert bootstrap_paired_diff([(True, True)] * 4, n_boot=100) == (0.0, 0.0, 0.0)
    assert bootstrap_paired_diff([(False, True)] * 4, n_boot=100) == (1.0, 1.0, 1.0)
    with pytest.raises(ValueError):
        bootstrap_paired_diff([])
    assert not math.isnan(bootstrap_paired_diff([(True, False)], n_boot=10)[0])
