import json
import shutil
from pathlib import Path

import pytest
from typer.testing import CliRunner

from reprolab.cli import app
from reprolab.fixexport import ExportError, badge_for_run, badge_payload, export_fix, plan_export

TRACES = Path(__file__).parent / "fixtures" / "traces"
LOCK = "absl-py==2.1.0\nnumpy==1.18.5\nprotobuf==3.19.6\ntensorflow==1.15.4\n"
BUILD_DOCKERFILE = (
    "FROM python:3.7-slim\nCOPY --from=ghcr.io/astral-sh/uv:0.11.30 /uv /usr/local/bin/uv\n"
)


@pytest.fixture
def gcn(tmp_path: Path) -> tuple[Path, Path]:
    """(runs dir, root) with the real gcn trace and its final-attempt build artifacts."""
    runs = tmp_path / "runs"
    shutil.copytree(TRACES / "run-94b8dfa7", runs / "run-94b8dfa7")
    build = tmp_path / "workspace" / "run-94b8dfa7" / "build" / "attempt-5"
    build.mkdir(parents=True)
    (build / "requirements.lock").write_text(LOCK, encoding="utf-8")
    (build / "Dockerfile").write_text(BUILD_DOCKERFILE, encoding="utf-8")
    return runs, tmp_path


def test_export_fix_from_real_gcn_trace(gcn: tuple[Path, Path], tmp_path: Path) -> None:
    runs, root = gcn
    out = tmp_path / "fixes" / "gcn"
    files = export_fix(runs / "run-94b8dfa7", out, roots=[root])
    assert sorted(p.name for p in files) == sorted(
        ["requirements.reprolab.txt", "Dockerfile.reprolab", ".python-version", "PR_BODY.md"]
    )
    req = (out / "requirements.reprolab.txt").read_text(encoding="utf-8")
    assert req.splitlines()[2:] == LOCK.splitlines()
    assert (out / ".python-version").read_text(encoding="utf-8") == "3.7\n"
    docker = (out / "Dockerfile.reprolab").read_text(encoding="utf-8")
    assert "FROM python:3.7-slim" in docker
    assert "COPY --from=ghcr.io/astral-sh/uv:0.11.30 /uv /usr/local/bin/uv" in docker
    assert 'CMD ["python", "train.py", "--dataset", "cora"]' in docker
    assert "WORKDIR /workspace/repo/gcn" in docker
    # флаги нашей песочницы не попадают в рецепт
    for sandbox_only in ("--mount=type=cache", "useradd", "--from=repo", "requirements.lock"):
        assert sandbox_only not in docker
    body = (out / "PR_BODY.md").read_text(encoding="utf-8")
    assert "none of your source files are modified" in body
    assert "numpy==1.15.4 -> numpy>=1.16.0,<1.19.0 (required by tensorflow==1.15.4)" in body
    assert "evidence: `Because tensorflow==1.15.4 depends on numpy" in body
    assert "only found wheels" in body
    assert "docker build -f Dockerfile.reprolab" in body
    assert "| gcn_cora | 81.5 | 81.6 | pass |" in body
    assert "Not checked by this run: gcn_citeseer, gcn_pubmed." in body
    assert "L4 · L5 partial (1/3 claims passed)" in body
    assert "<HOME>" not in body and "Users" not in body


def test_plan_lists_four_fixes(gcn: tuple[Path, Path]) -> None:
    runs, root = gcn
    plan = plan_export(runs / "run-94b8dfa7", roots=[root])
    assert plan.attempt == 5 and plan.level == 4
    assert [f.attempt for f in plan.fixes] == [1, 2, 3, 4]
    assert all(f.evidence for f in plan.fixes)


def test_export_requires_lockfile(gcn: tuple[Path, Path], tmp_path: Path) -> None:
    runs, _root = gcn
    with pytest.raises(ExportError, match="lockfile"):
        plan_export(runs / "run-94b8dfa7", roots=[tmp_path / "elsewhere"])


def test_export_refuses_unsuccessful_run(tmp_path: Path) -> None:
    with pytest.raises(ExportError, match="L2"):
        plan_export(TRACES / "run-d7dde7b6", roots=[tmp_path])


@pytest.mark.parametrize(
    ("level", "partial", "message", "color"),
    [
        (None, False, "not reproduced", "lightgrey"),
        (0, False, "L0 · repo analyzed", "red"),
        (2, False, "L2 · env ok", "yellow"),
        (5, False, "L5 · claims reproduced", "brightgreen"),
        (4, True, "L5 partial · 1/3 claims checked", "green"),
    ],
)
def test_badge_payload(level: int | None, partial: bool, message: str, color: str) -> None:
    p = badge_payload(level, partial=partial, checked=1, total=3)
    assert p == {
        "schemaVersion": 1,
        "label": "reproducibility",
        "message": message,
        "color": color,
    }


def test_badge_for_real_runs() -> None:
    assert badge_for_run(TRACES / "run-94b8dfa7")["message"] == "L5 partial · 1/3 claims checked"
    assert badge_for_run(TRACES / "run-8fbbaadc")["message"] == "L2 · env ok"


runner = CliRunner()


def test_cli_export_fix_and_badge(gcn: tuple[Path, Path], tmp_path: Path) -> None:
    runs, root = gcn
    out = tmp_path / "f"
    args = ["export-fix", "run-94b8dfa7", "--out", str(out), "--runs-dir", str(runs)]
    result = runner.invoke(app, [*args, "--root", str(root)])
    assert result.exit_code == 0, result.output
    assert "opening the pull request is up to you" in result.output
    assert (out / "PR_BODY.md").exists()
    assert runner.invoke(app, [*args, "--root", str(tmp_path / "nope")]).exit_code == 2

    badge_out = tmp_path / "badge.json"
    b = runner.invoke(
        app, ["badge", "run-94b8dfa7", "--runs-dir", str(runs), "--out", str(badge_out)]
    )
    assert b.exit_code == 0, b.output
    assert json.loads(badge_out.read_text(encoding="utf-8"))["schemaVersion"] == 1
    default = runner.invoke(app, ["badge", "run-94b8dfa7", "--runs-dir", str(runs)])
    assert default.exit_code == 0 and (runs / "run-94b8dfa7" / "badge.json").exists()


@pytest.mark.parametrize("run_id", ["../etc", "a/b", "..", "run-missing"])
def test_cli_rejects_bad_or_missing_run_id(tmp_path: Path, run_id: str) -> None:
    result = runner.invoke(app, ["badge", run_id, "--runs-dir", str(tmp_path)])
    assert result.exit_code == 2


def test_export_keeps_only_plain_pins_from_lockfile(gcn: tuple[Path, Path], tmp_path: Path) -> None:
    runs, root = gcn
    lock = root / "workspace" / "run-94b8dfa7" / "build" / "attempt-5" / "requirements.lock"
    lock.write_text(
        LOCK + "--index-url https://evil.example/simple\nevil @ git+https://evil.example/x\n",
        encoding="utf-8",
    )
    out = tmp_path / "fixes" / "gcn"
    export_fix(runs / "run-94b8dfa7", out, roots=[root])
    req = (out / "requirements.reprolab.txt").read_text(encoding="utf-8")
    assert req.splitlines()[2:] == LOCK.splitlines()
    assert "evil" not in req
