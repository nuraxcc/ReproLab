"""Turn a successful repair run into what an author pull request would contain (P3), and a
shields.io endpoint badge.

`export_fix` writes, from the trace and the final build's lockfile:
  requirements.reprolab.txt  exact lock of the build that passed the import check
  Dockerfile.reprolab        that image recipe, without ReproLab's sandbox specifics
  .python-version            Python used by that build
  PR_BODY.md                 what broke, each fix with evidence lines from the trace, how to verify

Nothing is sent anywhere: opening the PR is a manual step for the user. Author sources are not
modified (ADR-0002) — every file is new and has a `.reprolab` suffix or is a dotfile.
"""

import json
import re
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

from reprolab.sandbox.wheel_download import lock_pins
from reprolab.taxonomy import (
    claim_counts,
    data_of,
    effective_level,
    evidence_line,
    level_label,
    load_trace,
    redact_text,
)

PROJECT_URL = "https://github.com/nuraxcc/ReproLab"
LEVEL_LABELS = {
    0: "repo analyzed",
    1: "deps resolved",
    2: "env ok",
    3: "runs",
    4: "experiment completes",
    5: "claims reproduced",
}
LEVEL_COLORS = {
    None: "lightgrey",
    0: "red",
    1: "orange",
    2: "yellow",
    3: "yellowgreen",
    4: "green",
    5: "brightgreen",
}
_UV_IMAGE_RE = re.compile(r"^COPY --from=(ghcr\.io/astral-sh/uv:[\w.\-]+) ", re.M)


class ExportError(ValueError):
    """The run cannot be exported (not successful, lockfile missing, ...)."""


@dataclass
class Failure:
    attempt: int | None
    kind: str  # build | imports
    evidence: list[str]


@dataclass
class FixStep:
    attempt: int | None
    changes: list[str]
    evidence: list[str]


@dataclass
class ExportPlan:
    run_id: str
    repo_url: str
    commit: str | None
    python_version: str
    lock_lines: list[str]
    attempt: int | None
    uv_image: str | None
    command: list[str] | None
    workdir: str | None
    pythonpath: str | None
    level: int | None
    fixes: list[FixStep] = field(default_factory=list)
    claims: list[dict[str, Any]] = field(default_factory=list)
    level_label: str = ""


def _resolve(path_text: str, roots: list[Path]) -> Path | None:
    """Lockfile path from the trace (may be Windows-style and relative) → existing file."""
    parts = (
        PureWindowsPath(path_text).parts if "\\" in path_text else PurePosixPath(path_text).parts
    )
    candidate = Path(*parts) if parts else Path(path_text)
    if candidate.is_absolute():
        return candidate if candidate.is_file() else None
    for root in roots:
        if (root / candidate).is_file():
            return root / candidate
    return None


def _level(records: list[dict[str, Any]], run_dir: Path) -> int | None:
    report = run_dir / "report.json"
    if report.exists():
        try:
            value = json.loads(report.read_text(encoding="utf-8")).get("level_reached")
            return value if isinstance(value, int) else None
        except (OSError, ValueError):
            pass
    for rec in reversed(records):
        if rec.get("event") == "scored":
            lv = data_of(rec).get("level")
            return lv if isinstance(lv, int) else None
    return None


def plan_export(run_dir: Path, *, roots: list[Path] | None = None) -> ExportPlan:
    records = load_trace(run_dir / "trace.jsonl")
    if not records:
        raise ExportError(f"empty trace: {run_dir}")
    roots = roots or [Path.cwd()]
    started = data_of(records[0]) if records[0].get("event") == "run_started" else {}
    run_id = str(records[0].get("run_id") or run_dir.name)
    commit = None
    last_failure: Failure | None = None
    fixes: list[FixStep] = []
    ready: dict[str, Any] | None = None
    good: dict[str, Any] | None = None
    command = workdir = pythonpath = None
    claims: list[dict[str, Any]] = []
    for rec in records:
        ev, d = rec.get("event"), data_of(rec)
        if ev == "clone_finished":
            commit = d.get("commit")
        elif ev == "attempt_failed":
            last_failure = Failure(d.get("number"), "build", [evidence_line(str(d.get("error")))])
        elif ev == "env_ready":
            ready = d
        elif ev == "imports_checked":
            if d.get("ok") is True and ready is not None:
                good = ready
            elif d.get("ok") is False:
                failed = [redact_text(str(x))[:240] for x in d.get("failed") or []]
                last_failure = Failure(ready.get("number") if ready else None, "imports", failed)
        elif ev == "fix_applied":
            changes = [redact_text(str(c)) for c in d.get("changes") or []]
            fixes.append(
                FixStep(d.get("number"), changes, last_failure.evidence if last_failure else [])
            )
            last_failure = None
        elif ev in ("smoke_started", "experiment_started"):
            cmd = d.get("command")
            command = [str(a) for a in cmd] if isinstance(cmd, list) else command
            workdir = d.get("workdir") if isinstance(d.get("workdir"), str) else workdir
            if isinstance(d.get("pythonpath"), str):
                pythonpath = d["pythonpath"]
        elif ev == "claim_checked":
            claims.append(d)

    level, partial = effective_level(_level(records, run_dir), records)
    if good is None or level is None or level < 2:
        raise ExportError(
            f"{run_id} has no environment that passed the import check (level "
            f"{'none' if level is None else f'L{level}'}); only runs reaching L2+ can be exported"
        )
    lock_text = good.get("lockfile")
    lock_path = _resolve(str(lock_text), roots) if lock_text else None
    if lock_path is None:
        raise ExportError(
            f"lockfile of the successful build not found ({lock_text!r}); run export-fix from "
            "the directory the run was started in, or pass --root"
        )
    # лок вышел из контейнера: в PR попадают только строки вида name==version
    lock_lines = lock_pins(lock_path.read_text(encoding="utf-8", errors="replace"))
    build_dockerfile = lock_path.parent / "Dockerfile"
    uv_image = None
    if build_dockerfile.is_file():
        m = _UV_IMAGE_RE.search(build_dockerfile.read_text(encoding="utf-8"))
        uv_image = m.group(1) if m else None
    return ExportPlan(
        run_id=run_id,
        repo_url=redact_text(str(started.get("repo_url") or "")),
        commit=commit,
        python_version=str(good.get("python_version")),
        lock_lines=lock_lines,
        attempt=good.get("number"),
        uv_image=uv_image,
        command=command,
        workdir=workdir,
        pythonpath=pythonpath,
        level=level,
        fixes=fixes,
        claims=claims,
        level_label=level_label(level, partial, records),
    )


def render_requirements(plan: ExportPlan) -> str:
    head = [
        f"# Exact environment that passed ReproLab's import check (run {plan.run_id}).",
        f"# Python {plan.python_version}. Install: pip install -r requirements.reprolab.txt",
    ]
    return "\n".join([*head, *plan.lock_lines]) + "\n"


def render_dockerfile(plan: ExportPlan) -> str:
    lines = [
        f"# Generated by ReproLab from run {plan.run_id}: the image recipe whose environment",
        "# passed the import check. Build from the repository root:",
        "#   docker build -f Dockerfile.reprolab -t repro .",
        f"FROM python:{plan.python_version}-slim",
        "ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1",
    ]
    if plan.uv_image:
        lines += [
            f"COPY --from={plan.uv_image} /uv /usr/local/bin/uv",
            "COPY requirements.reprolab.txt /tmp/requirements.reprolab.txt",
            "RUN uv pip install --system -r /tmp/requirements.reprolab.txt",
        ]
    else:
        lines += [
            "COPY requirements.reprolab.txt /tmp/requirements.reprolab.txt",
            "RUN pip install --no-cache-dir -r /tmp/requirements.reprolab.txt",
        ]
    lines += ["WORKDIR /workspace/repo", "COPY . /workspace/repo"]
    if plan.pythonpath:
        lines.append(f"ENV PYTHONPATH={plan.pythonpath}")
    if plan.workdir:
        lines.append(f"WORKDIR /workspace/repo/{plan.workdir}")
    if plan.command:
        lines.append("CMD " + json.dumps(plan.command))
    return "\n".join(lines) + "\n"


def render_pr_body(plan: ExportPlan) -> str:
    repo_name = plan.repo_url.rstrip("/").rsplit("/", 1)[-1] or "this repository"
    out = [
        f"# Pinned, working environment for {repo_name}",
        "",
        "Hi! Thank you for publishing the code for your paper. While checking whether it can "
        "still be installed today, I found that the declared dependencies no longer resolve "
        "or import as-is on a fresh machine. This PR only **adds** files describing an "
        "environment that works; none of your source files are modified.",
        "",
        "## What broke and how it was fixed",
        "",
    ]
    if not plan.fixes:
        out.append("The declared environment built on the first attempt; no fixes were needed.")
    for i, fix in enumerate(plan.fixes, start=1):
        att = f" (after build attempt {fix.attempt})" if fix.attempt is not None else ""
        out.append(f"{i}. **Fix{att}:** " + "; ".join(fix.changes))
        for ev in fix.evidence[:3]:
            out.append(f"   - evidence: `{ev.replace('`', chr(39))}`")
    out += [
        "",
        "## Files",
        "",
        f"- `requirements.reprolab.txt` — exact versions ({len(plan.lock_lines)} packages) of "
        f"the environment that passed the import check, Python {plan.python_version}.",
        "- `Dockerfile.reprolab` — a minimal image recipe using that lock.",
        f"- `.python-version` — `{plan.python_version}`.",
        "",
        "## How to verify",
        "",
        "```bash",
        "docker build -f Dockerfile.reprolab -t repro .",
        "docker run --rm repro" + ("" if plan.command else " python -c 'print(\"ok\")'"),
        "```",
        "",
        "Or without Docker:",
        "",
        "```bash",
        f"# Python {plan.python_version}",
        "pip install -r requirements.reprolab.txt",
        "```",
    ]
    if plan.command:
        out += [
            "",
            f"Command run by the check: `{' '.join(plan.command)}`"
            + (f" in `{plan.workdir}/`" if plan.workdir else "")
            + ".",
        ]
    passed = [c for c in plan.claims if c.get("reproduced_value") is not None]
    if passed:
        out += ["", "## Results observed in this environment", ""]
        out.append("| claim | paper | reproduced | status |")
        out.append("|---|---|---|---|")
        for c in passed:
            out.append(
                f"| {c.get('claim_id')} | {c.get('paper_value')} | {c.get('reproduced_value')} "
                f"| {c.get('status')} |"
            )
    unchecked = [str(c.get("claim_id")) for c in plan.claims if c.get("status") == "not_run"]
    if unchecked:
        out += ["", f"Not checked by this run: {', '.join(unchecked)}."]
    commit = f" at commit `{plan.commit}`" if plan.commit else ""
    out += [
        "",
        "---",
        f"Generated with [ReproLab]({PROJECT_URL}) (run `{plan.run_id}`{commit}, "
        f"reproducibility level {plan.level_label}). The environment was built in a sandboxed "
        "Docker container; author sources were not modified. Feel free to close this PR if "
        "it is not useful — no further action is needed.",
        "",
    ]
    return "\n".join(out)


def export_fix(run_dir: Path, out_dir: Path, *, roots: list[Path] | None = None) -> list[Path]:
    plan = plan_export(run_dir, roots=roots)
    out_dir.mkdir(parents=True, exist_ok=True)
    files = {
        "requirements.reprolab.txt": render_requirements(plan),
        "Dockerfile.reprolab": render_dockerfile(plan),
        ".python-version": plan.python_version + "\n",
        "PR_BODY.md": render_pr_body(plan),
    }
    written = []
    for name, text in files.items():
        path = out_dir / name
        path.write_text(text, encoding="utf-8", newline="\n")
        written.append(path)
    return written


# --- badge --------------------------------------------------------------------------------


def badge_payload(
    level: int | None, *, partial: bool = False, checked: int = 0, total: int = 0
) -> dict[str, Any]:
    """shields.io endpoint JSON (https://shields.io/badges/endpoint-badge).

    `partial` = L4 reached and some (not all) claims passed: shown as "L5 partial".
    """
    if level is None:
        message, color = "not reproduced", LEVEL_COLORS[None]
    elif partial:
        message, color = f"L5 partial · {checked}/{total} claims checked", "green"
    else:
        message = f"L{level} · {LEVEL_LABELS.get(level, '?')}"
        color = LEVEL_COLORS.get(level, "lightgrey")
    return {"schemaVersion": 1, "label": "reproducibility", "message": message, "color": color}


def badge_for_run(run_dir: Path) -> dict[str, Any]:
    trace = run_dir / "trace.jsonl"
    if not trace.exists() and not (run_dir / "report.json").exists():
        raise ExportError(f"no trace.jsonl or report.json in {run_dir}")
    records = load_trace(trace) if trace.exists() else []
    level, partial = effective_level(_level(records, run_dir), records)
    _passed, checked, total = claim_counts(records)
    return badge_payload(level, partial=partial, checked=checked, total=total)
