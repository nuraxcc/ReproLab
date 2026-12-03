import pytest
from pydantic import ValidationError

from reprolab.agents import ResultsValidator
from reprolab.schemas import Claim, ClaimStatus, EnvAttempt, EnvSpec, PyramidLevel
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


def test_budget_scaled_pass_does_not_reach_l5(resnet_state: RunState) -> None:
    # две команды: первая завершилась, вторая упёрлась в лимит (budget_scaled), но её claim
    # попал в допуск → это partial, а не L5
    full = resnet_state.runs[0]
    full.metrics["err_r110"] = 6.50
    full.claim_ids = ["r20", "r56", "r110"]
    scaled = full.model_copy(
        update={
            "command": ["python", "trainer.py", "--depth", "32"],
            "claim_ids": ["r32"],
            "completed": False,
            "budget_scaled": True,
            "metrics": {"err_r32": 7.6},
        }
    )
    resnet_state.runs.append(scaled)
    state = ResultsValidator().run(resnet_state, Tracer("t"))
    assert all(c.status == ClaimStatus.PASS for c in state.claim_checks)
    by_id = {c.claim_id: c for c in state.claim_checks}
    assert by_id["r32"].budget_scaled is True
    assert by_id["r20"].budget_scaled is None
    assert level_reached(state) == (PyramidLevel.EXPERIMENT_COMPLETES, True)


def test_env_score_needs_working_imports(resnet_state: RunState) -> None:
    # образ собран, но импорты падают (L1) — env не выше, чем у среды, дошедшей до L2
    assert resnet_state.env is not None
    broken = resnet_state.model_copy(deep=True)
    assert broken.env is not None
    broken.env.imports_ok = False
    broken.env.attempts = [
        EnvAttempt(number=i, python_version="3.11", succeeded=True) for i in range(1, 9)
    ]
    working = resnet_state.model_copy(deep=True)
    assert working.env is not None
    working.env.attempts = [
        EnvAttempt(number=1, python_version="3.11", succeeded=False, error="x"),
        EnvAttempt(number=2, python_version="3.11", succeeded=False, error="x"),
        EnvAttempt(number=3, python_version="3.11", succeeded=True),
    ]
    assert level_reached(broken)[0] == PyramidLevel.DEPS_RESOLVED
    assert compute_score(broken, PyramidLevel.DEPS_RESOLVED).env == 0.0
    assert compute_score(working, PyramidLevel.IMPORTS_OK).env == pytest.approx(0.6)


def test_env_penalty_counts_import_failures() -> None:
    # gcn: 3 упавшие сборки + 1 образ с падающим импортом, 5-я попытка рабочая
    env = EnvSpec(
        attempts=[
            EnvAttempt(number=i, python_version="3.7", succeeded=i >= 4) for i in range(1, 6)
        ],
        imports_ok=True,
    )
    state = RunState(input=RunInput(repo_url="x"), env=env)
    assert compute_score(state, PyramidLevel.IMPORTS_OK).env == pytest.approx(0.2)


def test_score_is_monotonic_in_level(resnet_state: RunState) -> None:
    # тот же прогон, обрезанный на каждом уровне: score не убывает с уровнем
    full = ResultsValidator().run(resnet_state, Tracer("t"))
    stages = [
        RunState(input=full.input, repo=full.repo),
        full.model_copy(
            update={
                "env": full.env.model_copy(update={"imports_ok": False}) if full.env else None,
                "runs": [],
                "claim_checks": [],
            }
        ),
        full.model_copy(update={"runs": [], "claim_checks": []}),
        full.model_copy(
            update={
                "runs": [full.runs[0].model_copy(update={"completed": False})],
                "claim_checks": [],
            }
        ),
        full.model_copy(update={"claim_checks": []}),
        full,
    ]
    scores = []
    for s in stages:
        level, _ = level_reached(s)
        scores.append(compute_score(s, level).total)
    assert scores == sorted(scores)


def test_not_run_reason_says_why(resnet_state: RunState) -> None:
    run = resnet_state.runs[0]
    del run.metrics["err_r56"]  # команда отработала, но метрики нет в выводе
    run.claim_ids = ["r20", "r56", "r110"]  # для r32 команда не запускалась
    state = ResultsValidator().run(resnet_state, Tracer("t"))
    reasons = {c.claim_id: c.reason for c in state.claim_checks}
    assert reasons["r56"] == "metric not found in run output"
    assert reasons["r32"] is not None and "no command was run" in reasons["r32"]


def test_unchecked_claims_block_full_l5(resnet_state: RunState) -> None:
    # регрессия с реального gcn: 1 claim pass, 2 не запускались → не «чистый» L5
    for key in ("err_r56", "err_r110", "err_r32"):
        del resnet_state.runs[0].metrics[key]
    state = ResultsValidator().run(resnet_state, Tracer("t"))
    level, partial = level_reached(state)
    assert level == PyramidLevel.EXPERIMENT_COMPLETES
    assert partial is True
