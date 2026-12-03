from pathlib import Path
from typing import Any

import pytest

from reprolab.taxonomy import (
    classify,
    classify_build_error,
    classify_file,
    count_codes,
    effective_level,
    evidence_line,
    level_label,
    redact,
)

TRACES = Path(__file__).parent / "fixtures" / "traces"


def rec(agent: str | None, event: str, **data: Any) -> dict[str, Any]:
    return {"ts": "2026-11-26T09:00:00.000+00:00", "run_id": "run-x", "agent": agent,
            "event": event, "data": data}  # fmt: skip


def finished(failed_stage: str | None = None) -> dict[str, Any]:
    return rec(None, "run_finished", failed_stage=failed_stage)


# --- real (redacted) traces ----------------------------------------------------------------


def test_fixtures_have_no_local_paths() -> None:
    for trace in TRACES.glob("*/trace.jsonl"):
        text = trace.read_text(encoding="utf-8")
        assert "Users\\\\Admin" not in text and "C:\\\\Users" not in text


def test_real_gcn_repair_success() -> None:
    c = classify_file(TRACES / "run-94b8dfa7" / "trace.jsonl")
    assert c.codes == ["ABI", "PIN", "API"]
    assert c.first_blocking == "ABI"
    assert c.terminal is None
    assert c.finished
    pins = [i for i in c.issues if i.code == "PIN"]
    assert len(pins) == 2
    assert pins[0].evidence.startswith("Because tensorflow==1.15.4 depends on numpy")
    api = next(i for i in c.issues if i.code == "API")
    assert "protobuf" in api.detail


def test_real_gcn_smoke_fails_on_local_package() -> None:
    c = classify_file(TRACES / "run-bc8beea6" / "trace.jsonl")
    assert c.terminal == "INFRA"
    infra = c.issues[-1]
    assert infra.event == "smoke_finished"
    assert "'gcn' not on PYTHONPATH" in infra.detail


def test_real_sgc_stdlib_removed_api_and_missing_modules() -> None:
    c = classify_file(TRACES / "run-d7dde7b6" / "trace.jsonl")
    assert c.codes == ["MISS", "API", "INFRA"]
    assert c.first_blocking == "API"
    api = [i for i in c.issues if i.code == "API"]
    assert "removed name 'gcd' from stdlib module 'fractions'" in api[0].detail
    timeout = next(i for i in c.issues if i.code == "INFRA")
    assert timeout.detail == "docker build timeout"


def test_real_dgi_inferred_requirements_then_stub_stage() -> None:
    c = classify_file(TRACES / "run-8fbbaadc" / "trace.jsonl")
    assert c.codes == ["MISS", "INFRA"]
    miss = c.issues[0]
    assert not miss.blocking and "inferred from imports" in miss.evidence
    assert c.first_blocking == "INFRA" and c.issues[-1].detail == "stage not implemented yet"


# --- synthetic -----------------------------------------------------------------------------


def test_no_issues_is_none() -> None:
    c = classify([rec(None, "run_started"), finished()])
    assert c.codes == ["NONE"] and c.first_blocking is None and c.terminal is None


def test_unclassified_build_error_takes_code_from_fix() -> None:
    c = classify(
        [
            rec("env_builder", "attempt_failed", number=1, error="ERROR: failed to build"),
            rec("env_builder", "fix_applied", number=1,
                changes=["setuptools==40 -> setuptools>=41 (required by tensorflow==1.15.4)"]),
            finished(),
        ]
    )  # fmt: skip
    assert c.codes == ["PIN"]
    assert c.issues[0].detail.startswith("inferred from fix")


def test_unclassified_without_fix_is_other() -> None:
    c = classify(
        [
            rec("env_builder", "attempt_failed", number=1, error="something odd"),
            rec("env_builder", "no_fix_found", number=1),
            rec("env_builder", "stage_failed", error="EnvBuildError: failed"),
            finished("env_builder"),
        ]
    )
    assert c.codes == ["OTHER"] and c.terminal == "OTHER"


def test_tool_and_net_build_errors() -> None:
    tool = classify(
        [rec("env_builder", "attempt_failed", error="error: subprocess-exited-with-error")]
    )
    assert tool.codes == ["TOOL"]
    net = classify([rec("env_builder", "attempt_failed", error="Could not resolve host: pypi.org")])
    assert net.codes == ["NET"]


@pytest.mark.parametrize(
    ("stdout", "code"),
    [
        ("RuntimeError: CUDA out of memory. Tried to allocate 2.00 GiB", "HW"),
        ("AssertionError: Torch not compiled with CUDA enabled", "HW"),
        ("urllib.error.URLError: <urlopen error [Errno -3] Temporary failure>", "DATA"),
        ("FileNotFoundError: [Errno 2] No such file or directory: 'data/cora.npz'", "DATA"),
        ("requests.exceptions.ConnectionError: Max retries exceeded with url", "NET"),
        ("ModuleNotFoundError: No module named 'yaml'", "MISS"),
        ("AttributeError: module 'numpy' has no attribute 'float'", "API"),
        ("Traceback (most recent call last):\nZeroDivisionError: division by zero", "CODE"),
        ("exit without message", "OTHER"),
    ],
)
def test_run_output_codes(stdout: str, code: str) -> None:
    c = classify(
        [
            rec("env_builder", "imports_checked", ok=True, failed=[]),
            rec("experiment_runner", "smoke_finished", ok=False, exit_code=1, stdout_tail=stdout),
            rec("experiment_runner", "stage_failed", error="ExperimentError: smoke run failed"),
            finished("experiment_runner"),
        ]
    )
    assert c.codes == [code]
    assert c.terminal == code


def test_experiment_timeout_is_not_a_failure() -> None:
    c = classify(
        [
            rec("experiment_runner", "experiment_finished", exit_code=None, timed_out=True),
            finished(),
        ]
    )
    assert c.codes == ["NONE"]


def test_experiment_log_lines_are_used() -> None:
    c = classify(
        [
            rec(
                "experiment_runner", "experiment_log", lines=["RuntimeError: CUDA error: no kernel"]
            ),
            rec("experiment_runner", "experiment_finished", exit_code=1, timed_out=False),
        ]
    )
    assert c.codes == ["HW"]


def test_import_failure_codes_and_abi_python_note() -> None:
    c = classify(
        [
            rec(
                "env_builder",
                "python_resolved",
                note="pinned tensorflow only has wheels for cp37",
            ),
            rec("env_builder", "imports_checked", ok=False,
                failed=["x: AttributeError: module 'scipy' has no attribute 'misc'",
                        "y: OSError: libcuda.so.1: cannot open shared object file",
                        "z: SyntaxError: invalid syntax"]),
        ]
    )  # fmt: skip
    assert c.codes == ["ABI", "API", "HW", "OTHER"]
    assert c.first_blocking == "API"  # ABI из python_resolved не блокирующая


def test_docker_unavailable_is_infra() -> None:
    c = classify(
        [
            rec("env_builder", "stage_failed", error="RuntimeError: Docker is not available"),
            finished("env_builder"),
        ]
    )
    assert c.codes == ["INFRA"] and c.issues[0].detail == "docker unavailable"


def test_unfinished_trace() -> None:
    c = classify([rec(None, "run_started")])
    assert not c.finished


def test_count_codes() -> None:
    a = classify([finished()])
    b = classify([rec("env_builder", "attempt_failed", error="only found wheels for cp37")])
    assert count_codes([a, b, b]) == {"ABI": 2, "NONE": 1}


def test_redact_and_evidence() -> None:
    assert redact({"p": ["C:\\Users\\bob\\x", "/home/alice/y"]}) == {"p": ["<HOME>\\x", "<HOME>/y"]}
    log = "   5 | >>> RUN uv pip install\nhint: only found wheels for cp37\nView build details: x"
    assert evidence_line(log) == "hint: only found wheels for cp37"


def checks(*statuses: str) -> list[dict[str, Any]]:
    return [rec("results_validator", "claim_checked", status=s) for s in statuses]


def test_effective_level_recomputes_old_l5() -> None:
    # старое правило дало бы L5 по одной прошедшей claim из трёх
    records = checks("pass", "not_run", "not_run")
    assert effective_level(5, records) == (4, True)
    assert level_label(4, True, records) == "L4 · L5 partial (1/3 claims passed)"
    assert effective_level(5, checks("pass", "pass")) == (5, False)
    assert effective_level(4, checks("fail")) == (4, False)
    assert effective_level(2, []) == (2, False)
    assert effective_level(None, []) == (None, False)
    assert level_label(None, False, []) == "none"


def test_buildkit_boilerplate_is_not_tool() -> None:
    boiler = 'ERROR: failed to build: failed to solve: process "/bin/sh -c uv pip install"'
    assert classify([rec("env_builder", "attempt_failed", error=boiler)]).codes == ["OTHER"]
    uv = "error: Failed to build `pycocotools==2.0.2`"
    assert classify([rec("env_builder", "attempt_failed", error=uv)]).codes == ["TOOL"]


def test_base_image_network_failure_is_infra() -> None:
    error = (
        "dial tcp 140.82.121.33:443: connectex: A connection attempt failed\n"
        " > [internal] load metadata for ghcr.io/astral-sh/uv:0.11.30:"
    )
    assert classify_build_error(error) == "INFRA"
    assert classify_build_error("dial tcp 1.2.3.4:443: i/o timeout") == "NET"
