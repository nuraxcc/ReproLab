import pytest
from pydantic import ValidationError

from reprolab.agents import ResultsValidator
from reprolab.schemas import Claim, ClaimStatus, PyramidLevel
from reprolab.scoring import ScoreWeights, compare_claim, compute_score, level_reached
from reprolab.state import RunInput, RunState
from reprolab.tracing import Tracer

CLAIM = Claim(id="c", description="error", metric="err", value=6.97, tolerance=0.5)


@pytest.mark.parametrize(
    ("reproduced", "budget_scaled", "expected"),
    [
        (7.29, False, ClaimStatus.PASS),
        (7.47, False, ClaimStatus.PASS),  # ровно на границе допуска
        (6.40, False, ClaimStatus.FAIL),  # «лучше статьи» — тоже расхождение
        (7.80, False, ClaimStatus.FAIL),
        (7.80, True, ClaimStatus.PARTIAL),
        (None, False, ClaimStatus.NOT_RUN),
    ],
)
def test_compare_claim(
    reproduced: float | None, budget_scaled: bool, expected: ClaimStatus
) -> None:
    assert compare_claim(CLAIM, reproduced, budget_scaled=budget_scaled).status == expected


def test_compare_claim_requires_tolerance() -> None:
    claim = Claim(id="c", description="error", value=1.0)
    with pytest.raises(ValueError, match="no tolerance"):
        compare_claim(claim, 1.0)


def test_qualitative_claim_is_not_run() -> None:
    claim = Claim(id="trend", description="deeper is better")
    assert compare_claim(claim, None).status == ClaimStatus.NOT_RUN


def test_weights_must_sum_to_one() -> None:
    with pytest.raises(ValidationError):
        ScoreWeights(env=0.5, exec=0.5, claims=0.5)


def test_demo_scenario_score(resnet_state: RunState) -> None:
    state = ResultsValidator().run(resnet_state, Tracer("t"))
    statuses = [c.status for c in state.claim_checks]
    assert statuses.count(ClaimStatus.PASS) == 3
    assert statuses.count(ClaimStatus.FAIL) == 1

    level, partial = level_reached(state)
    assert level == PyramidLevel.EXPERIMENT_COMPLETES
    assert partial is True

    score = compute_score(state, level)
    assert score.env == pytest.approx(0.8)
    assert score.exec == 1.0
    assert score.claims == pytest.approx(0.75)
    assert score.total == pytest.approx(0.825)


def test_all_claims_pass_reaches_l5(resnet_state: RunState) -> None:
    resnet_state.runs[0].metrics["err_r110"] = 6.50
    state = ResultsValidator().run(resnet_state, Tracer("t"))
    assert level_reached(state) == (PyramidLevel.METRICS_WITHIN_TOLERANCE, False)


def test_empty_state_has_no_level() -> None:
    state = RunState(input=RunInput(repo_url="x"))
    level, _ = level_reached(state)
    assert level is None
    assert compute_score(state, level).total == 0.0


def test_levels_are_cumulative(resnet_state: RunState) -> None:
    # среда не собралась → выше L0 не поднимаемся, даже если runs заполнены
    assert resnet_state.env is not None
    for attempt in resnet_state.env.attempts:
        attempt.succeeded = False
    level, _ = level_reached(resnet_state)
    assert level == PyramidLevel.REPO_ANALYZED


def test_unchecked_claims_block_full_l5(resnet_state: RunState) -> None:
    # регрессия с реального gcn: 1 claim pass, 2 не запускались → не «чистый» L5
    for key in ("err_r56", "err_r110", "err_r32"):
        del resnet_state.runs[0].metrics[key]
    state = ResultsValidator().run(resnet_state, Tracer("t"))
    level, partial = level_reached(state)
    assert level == PyramidLevel.EXPERIMENT_COMPLETES
    assert partial is True
