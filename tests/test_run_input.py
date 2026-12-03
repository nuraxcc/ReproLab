from typing import Any

import pytest
from pydantic import ValidationError

from reprolab.state import ClaimInput, RunInput

REPO = "https://github.com/tkipf/gcn"


def claim(**extra: Any) -> dict[str, Any]:
    return {"description": "Cora test accuracy", "metric": "test_accuracy", "value": 81.5, **extra}


def test_defaults_match_contract() -> None:
    run = RunInput(repo_url=REPO)
    assert run.mode == "repair"
    assert run.claims == [] and run.command is None and run.workdir is None
    assert run.time_limit_s == 1800 and run.gpu_budget_hours == 2.0
    c = ClaimInput(**claim())
    assert (c.id, c.tolerance, c.unit, c.pattern, c.scale) == (None, 0.5, None, None, 1.0)


def test_claim_ids_auto_assigned_without_clashes() -> None:
    given = ClaimInput(**claim())
    run = RunInput(repo_url=REPO, claims=[given, claim(id="c1"), claim(id="  ")])
    assert [c.id for c in run.claims] == ["c2", "c1", "c3"]
    assert given.id is None  # объект вызывающего не меняется


def test_duplicate_claim_ids_rejected() -> None:
    with pytest.raises(ValidationError, match="unique"):
        RunInput(repo_url=REPO, claims=[claim(id="a"), claim(id="a")])


def test_claims_limit() -> None:
    RunInput(repo_url=REPO, claims=[claim()] * 20)
    with pytest.raises(ValidationError):
        RunInput(repo_url=REPO, claims=[claim()] * 21)


@pytest.mark.parametrize(
    "pattern",
    [
        r"no groups \d+",
        r"(\d+) and (\d+)",
        r"(unclosed",
        "(" + "a" * 199 + ")",  # 201 символ
    ],
)
def test_bad_patterns(pattern: str) -> None:
    with pytest.raises(ValidationError):
        ClaimInput(**claim(pattern=pattern))


def test_good_patterns() -> None:
    assert ClaimInput(**claim(pattern=r"acc(?:uracy)?=(\d+\.\d+)")).pattern
    assert ClaimInput(**claim(pattern="(" + "a" * 198 + ")")).pattern  # ровно 200
    assert ClaimInput(**claim(pattern="")).pattern is None


@pytest.mark.parametrize(
    "extra",
    [
        {"value": float("nan")},
        {"value": float("inf")},
        {"tolerance": -1},
        {"description": "   "},
        {"metric": ""},
        {"description": "bad\x00text"},
    ],
)
def test_bad_claim_fields(extra: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        ClaimInput(**claim(**extra))


@pytest.mark.parametrize("limit", [60, 7200])
def test_time_limit_bounds_ok(limit: int) -> None:
    assert RunInput(repo_url=REPO, time_limit_s=limit).time_limit_s == limit


@pytest.mark.parametrize("limit", [59, 7201, 0, -5])
def test_time_limit_bounds_rejected(limit: int) -> None:
    with pytest.raises(ValidationError):
        RunInput(repo_url=REPO, time_limit_s=limit)


def test_command_limits() -> None:
    cmd = ["python", "train.py", "--dataset", "cora; rm -rf /"]  # argv, оболочки нет
    assert RunInput(repo_url=REPO, command=cmd).command == cmd
    RunInput(repo_url=REPO, command=["x"] * 20)
    RunInput(repo_url=REPO, command=["x" * 200])
    for bad in (["x"] * 21, ["x" * 201], [], [""], ["python", "a\x00b"]):
        with pytest.raises(ValidationError):
            RunInput(repo_url=REPO, command=bad)


@pytest.mark.parametrize(
    ("given", "expected"),
    [
        ("gcn", "gcn"),
        ("gcn/", "gcn"),
        ("./gcn/./sub", "gcn/sub"),
        ("gcn\\sub", "gcn/sub"),
        (".", None),
        ("", None),
        ("..name", "..name"),
    ],
)
def test_workdir_normalized(given: str, expected: str | None) -> None:
    assert RunInput(repo_url=REPO, workdir=given).workdir == expected


@pytest.mark.parametrize(
    "workdir",
    [
        "..",
        "../x",
        "gcn/../../x",
        "gcn\\..\\x",
        "/etc",
        "\\\\server\\share",
        "C:\\x",
        "C:x",
        "a\nb",
    ],
)
def test_workdir_rejected(workdir: str) -> None:
    with pytest.raises(ValidationError):
        RunInput(repo_url=REPO, workdir=workdir)


def test_mode_literal() -> None:
    assert RunInput(repo_url=REPO, mode="naive").mode == "naive"
    with pytest.raises(ValidationError):
        RunInput(repo_url=REPO, mode="fast")


def test_safe_dump_contains_v2_fields() -> None:
    dump = RunInput(repo_url="https://u:p@github.com/a/b", claims=[claim()]).safe_dump()
    assert dump["repo_url"] == "https://***@github.com/a/b"
    assert dump["mode"] == "repair" and dump["claims"][0]["id"] == "c1"
