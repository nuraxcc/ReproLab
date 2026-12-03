"""Self-contained HTML reproducibility report built from a run trace (+ report.json).

Traces contain third-party output (build logs, stdout of the authors' code), so every piece of
text taken from them goes through `html.escape`. The page has no scripts and no external
requests: inline CSS only, light/dark via `prefers-color-scheme`.
"""

import html
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

REPORT_HTML = "report.html"
AUTHOR_FIX_MARK = "required by"
ERROR_SNIPPET_CHARS = 400
ERROR_SNIPPET_LINES = 3

PYRAMID = [
    (0, "Repository analyzed"),
    (1, "Dependencies resolved"),
    (2, "Imports OK"),
    (3, "Entrypoint runs"),
    (4, "Experiment completes"),
    (5, "Metrics within tolerance"),
]

_ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
_CTRL_RE = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")
_ERROR_HINT_RE = re.compile(r"error|hint:|exception|failed|not found|unsatisfiable", re.I)


# --- helpers ------------------------------------------------------------------------------


def esc(value: object) -> str:
    """Escape any value for HTML text and attribute context; None -> em dash."""
    if value is None:
        return "&mdash;"
    return html.escape(str(value), quote=True)


def fmt_num(value: object) -> str:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return esc(value)
    return esc(f"{value:.6g}")


def clean_error(text: object, limit: int = ERROR_SNIPPET_CHARS) -> str | None:
    """Short human-readable tail of a build/run error: ANSI codes and log noise removed."""
    if not isinstance(text, str) or not text.strip():
        return None
    text = _CTRL_RE.sub("", _ANSI_RE.sub("", text))
    lines = [ln.strip() for ln in text.splitlines()]
    lines = [ln for ln in lines if ln and not set(ln) <= set("-=_~ ")]
    if not lines:
        return None
    # длинная строка обрезается с конца: начало сообщения (тип ошибки) важнее хвоста
    lines = [ln if len(ln) <= 200 else ln[:199] + "…" for ln in dict.fromkeys(lines)]
    hinted = [ln for ln in lines if _ERROR_HINT_RE.search(ln)]
    picked = (hinted or lines)[-ERROR_SNIPPET_LINES:]
    snippet = "\n".join(picked)
    if len(snippet) > limit:
        snippet = "…" + snippet[-(limit - 1) :]
    return snippet


def author_fix_changes(records: list[dict[str, Any]]) -> list[str]:
    """`fix_applied` changes that correct the authors' own pins ("... (required by X)")."""
    found: list[str] = []
    for rec in records:
        if rec.get("event") != "fix_applied":
            continue
        changes = _data(rec).get("changes")
        if isinstance(changes, list):
            found.extend(c for c in changes if isinstance(c, str) and AUTHOR_FIX_MARK in c)
    return found


def parse_jsonl(text: str) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for line in text.splitlines():
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(record, dict):
            records.append(record)
    return records


def _data(rec: dict[str, Any]) -> dict[str, Any]:
    raw = rec.get("data")
    return raw if isinstance(raw, dict) else {}


# --- trace digest -------------------------------------------------------------------------


@dataclass
class Attempt:
    number: int
    python: str | None = None
    changes: list[str] = field(default_factory=list)
    outcome: str = "running"  # failed | built | imports_failed | ready | running
    duration_s: float | None = None
    error: str | None = None


@dataclass
class Digest:
    run_id: str | None = None
    repo_url: str | None = None
    commit: str | None = None
    arxiv_id: str | None = None
    paper_title: str | None = None
    mode: str | None = None
    started_at: str | None = None
    finished: bool = False
    attempts: list[Attempt] = field(default_factory=list)
    env_notes: list[str] = field(default_factory=list)
    claims_source: str | None = None
    claim_info: dict[str, dict[str, Any]] = field(default_factory=dict)
    smoke: dict[str, Any] | None = None
    experiment: dict[str, Any] = field(default_factory=dict)
    metrics: list[dict[str, Any]] = field(default_factory=list)
    claim_checks: list[dict[str, Any]] = field(default_factory=list)
    scored: dict[str, Any] | None = None
    failed_stage: str | None = None
    failure_reason: str | None = None
    author_fixes: list[str] = field(default_factory=list)


def _str(value: object) -> str | None:
    return value if isinstance(value, str) and value else None


def digest_trace(records: list[dict[str, Any]]) -> Digest:
    d = Digest(author_fixes=author_fix_changes(records))
    pending_changes: list[str] = []
    by_number: dict[int, Attempt] = {}

    def attempt(number: object) -> Attempt | None:
        return by_number.get(number) if isinstance(number, int) else None

    for rec in records:
        data = _data(rec)
        event = rec.get("event")
        if event == "run_started":
            d.run_id = _str(rec.get("run_id"))
            d.started_at = _str(rec.get("ts"))
            d.repo_url = _str(data.get("repo_url"))
            d.arxiv_id = _str(data.get("arxiv_id"))
            d.mode = _str(data.get("mode")) or "repair"
        elif event in ("clone_finished", "local_repo"):
            d.commit = _str(data.get("commit"))
        elif event == "paper_fetched":
            d.paper_title = _str(data.get("title")) or d.paper_title
        elif event == "claims_loaded":
            d.claims_source = _str(data.get("source"))
            claims = data.get("claims")
            if isinstance(claims, list):
                for c in claims:
                    if isinstance(c, dict) and isinstance(c.get("id"), str):
                        d.claim_info[c["id"]] = c
        elif event == "attempt_started" and isinstance(data.get("number"), int):
            a = Attempt(
                number=data["number"],
                python=_str(data.get("python_version")),
                changes=pending_changes,
            )
            pending_changes = []
            by_number[a.number] = a
            d.attempts.append(a)
        elif event == "attempt_failed" and (failed_at := attempt(data.get("number"))):
            failed_at.outcome = "failed"
            failed_at.error = clean_error(data.get("error"))
            failed_at.duration_s = data.get("duration_s")
        elif event == "env_ready" and (ready := attempt(data.get("number"))):
            ready.outcome = "built"
            ready.duration_s = data.get("duration_s")
            ready.python = _str(data.get("python_version")) or ready.python
        elif event == "imports_checked" and d.attempts:
            a = d.attempts[-1]
            if data.get("ok") is True:
                a.outcome = "ready"
            else:
                a.outcome = "imports_failed"
                failed = data.get("failed")
                text = "\n".join(failed) if isinstance(failed, list) else data.get("stderr")
                a.error = clean_error(text)
        elif event == "fix_applied":
            changes = data.get("changes")
            pending_changes = [str(c) for c in changes] if isinstance(changes, list) else []
        elif event == "no_fix_found":
            d.env_notes.append("No known fix for the last error; repair stopped.")
        elif event == "attempts_exhausted":
            d.env_notes.append(f"Attempt limit reached ({data.get('attempts')}).")
        elif event == "import_repair_disabled":
            d.env_notes.append("Import repair disabled (naive mode).")
        elif event == "smoke_finished":
            d.smoke = data
        elif event == "experiment_started":
            d.experiment.update(started=data)
        elif event == "experiment_finished":
            d.experiment.update(finished=data)
        elif event == "metric_found":
            d.metrics.append(data)
        elif event == "claim_checked":
            d.claim_checks.append(data)
        elif event == "scored":
            d.scored = data
        elif event == "stage_failed":
            d.failure_reason = _str(data.get("error"))
            d.failed_stage = _str(rec.get("agent"))
        elif event == "run_error":
            d.failure_reason = _str(data.get("error"))
        elif event == "run_finished":
            d.finished = True
            d.failed_stage = _str(data.get("failed_stage")) or d.failed_stage
    return d


# --- rendering ----------------------------------------------------------------------------

CSS = """
:root{--bg:#f7f7f9;--card:#fff;--fg:#1d1f24;--muted:#61656f;--line:#e2e4e9;--ok:#1a7f37;
--bad:#c4302b;--warn:#b26b00;--accent:#3b5bdb;--off:#e9ebf0;--code:#f1f2f5}
@media (prefers-color-scheme:dark){:root{--bg:#121318;--card:#1b1d24;--fg:#e6e7eb;
--muted:#9aa0ab;--line:#2c2f38;--ok:#3fb950;--bad:#f85149;--warn:#d29922;--accent:#7c93ff;
--off:#262933;--code:#23262e}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);
font:15px/1.5 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
main{max-width:960px;margin:0 auto;padding:24px 16px 48px}
h1{font-size:1.5rem;margin:0 0 4px}h2{font-size:1.1rem;margin:0 0 12px}
section,header{background:var(--card);border:1px solid var(--line);border-radius:10px;
padding:16px 20px;margin:0 0 16px}
.muted{color:var(--muted)}.meta{display:grid;grid-template-columns:max-content 1fr;
gap:2px 16px;margin-top:10px}.meta dt{color:var(--muted)}.meta dd{margin:0;word-break:break-all}
code,pre{font-family:ui-monospace,SFMono-Regular,Consolas,monospace;font-size:.85rem;
background:var(--code);border-radius:4px}code{padding:1px 4px}
pre{padding:8px 10px;margin:6px 0 0;white-space:pre-wrap;word-break:break-word}
.badge{display:inline-block;padding:1px 8px;border-radius:999px;font-size:.8rem;
border:1px solid currentColor}
.ok{color:var(--ok)}.bad{color:var(--bad)}.warn{color:var(--warn)}
.pyr{display:flex;flex-direction:column;align-items:center;gap:4px}
.pyr div{padding:6px 10px;border-radius:6px;text-align:center;background:var(--off);
color:var(--muted)}
.pyr div.on{background:var(--accent);color:#fff}.pyr div.partial{outline:2px dashed var(--warn)}
.bars{display:grid;grid-template-columns:max-content 1fr max-content;gap:6px 12px;
align-items:center}.bar{height:10px;border-radius:5px;background:var(--off);overflow:hidden}
.bar i{display:block;height:100%;background:var(--accent)}
table{border-collapse:collapse;width:100%}th,td{text-align:left;padding:6px 8px;
border-bottom:1px solid var(--line);vertical-align:top}th{color:var(--muted);font-weight:600}
td.n{font-variant-numeric:tabular-nums;white-space:nowrap}
ol.timeline{list-style:none;margin:0;padding:0}
ol.timeline li{border-left:3px solid var(--line);padding:4px 0 10px 14px;margin-left:4px}
ol.timeline li.failed,ol.timeline li.imports_failed{border-color:var(--bad)}
ol.timeline li.ready,ol.timeline li.built{border-color:var(--ok)}
ul{margin:0;padding-left:20px}footer{text-align:center;color:var(--muted);font-size:.85rem}
"""

_OUTCOME = {
    "failed": ("build failed", "bad"),
    "built": ("image built", "ok"),
    "imports_failed": ("built, imports fail", "warn"),
    "ready": ("ready", "ok"),
    "running": ("in progress", "muted"),
}
_STATUS_CLASS = {"pass": "ok", "fail": "bad", "partial": "warn", "not_run": "muted"}


def _level(d: Digest, report: dict[str, Any]) -> tuple[int | None, bool]:
    """Same pyramid rule as the server and `reprolab results` (taxonomy.effective_level)."""
    from reprolab.taxonomy import effective_level

    level = report.get("level_reached", (d.scored or {}).get("level"))
    partial = report.get("level5_partial", (d.scored or {}).get("level5_partial"))
    checks = [{"event": "claim_checked", "data": c} for c in d.claim_checks]
    recorded = level if isinstance(level, int) else None
    eff_level, eff_partial = effective_level(recorded, checks)
    return eff_level, eff_partial or (partial is True and eff_level == 4)


def _render_header(d: Digest, report: dict[str, Any]) -> str:
    title = _str(report.get("paper_title")) or d.paper_title
    repo = _str(report.get("repo_url")) or d.repo_url
    date = d.started_at.replace("T", " ")[:16] + " UTC" if d.started_at else None
    failed = _str(report.get("failed_stage")) or d.failed_stage
    status = (
        '<span class="badge muted">in progress</span>'
        if not d.finished and not report
        else f'<span class="badge bad">stopped at {esc(failed)}</span>'
        if failed
        else '<span class="badge ok">finished</span>'
    )
    rows = [
        ("Repository", f"<code>{esc(repo)}</code>"),
        ("Commit", f"<code>{esc(d.commit)}</code>"),
        ("Paper", esc(title) + (f" (arXiv {esc(d.arxiv_id)})" if d.arxiv_id else "")),
        ("Mode", esc(d.mode or "repair")),
        ("Date", esc(date)),
        ("Run", f"<code>{esc(report.get('run_id') or d.run_id)}</code> {status}"),
    ]
    reason = _str(report.get("failure_reason")) or d.failure_reason
    meta = "".join(f"<dt>{k}</dt><dd>{v}</dd>" for k, v in rows)
    fail = f'<pre class="bad">{esc(clean_error(reason))}</pre>' if failed and reason else ""
    return (
        f"<header><h1>Reproducibility report</h1>"
        f'<div class="muted">{esc(title or repo)}</div><dl class="meta">{meta}</dl>{fail}'
        "</header>"
    )


def _render_pyramid(level: int | None, partial: bool) -> str:
    items = []
    for n, name in reversed(PYRAMID):
        cls = "on" if level is not None and n <= level else ""
        if n == 5 and partial:
            cls += " partial"
        width = 40 + (5 - n) * 12
        style = f"width:{width}%"
        items.append(f'<div class="{cls.strip()}" style="{style}">L{n} &middot; {name}</div>')
    reached = "none" if level is None else f"L{level}"
    note = " (L5 partial: some claims passed, not all were checked or passed)" if partial else ""
    return (
        f"<section><h2>Reproducibility pyramid</h2><p>Reached level: <b>{esc(reached)}</b>"
        f'{esc(note)}</p><div class="pyr">{"".join(items)}</div></section>'
    )


def _render_score(d: Digest, report: dict[str, Any]) -> str:
    raw = report.get("score")
    score: dict[str, Any] = raw if isinstance(raw, dict) else (d.scored or {})
    rows = []
    for key, label in (("env", "Environment"), ("exec", "Execution"), ("claims", "Claims")):
        rows.append((label, score.get(key)))
    rows.append(("Total", score.get("total")))
    out = []
    for label, value in rows:
        if isinstance(value, int | float) and not isinstance(value, bool):
            pct = max(0.0, min(1.0, float(value))) * 100
            out.append(
                f'<span>{label}</span><div class="bar"><i style="width:{pct:.0f}%"></i></div>'
                f'<span class="n">{pct:.0f}%</span>'
            )
        else:
            out.append(f'<span>{label}</span><div class="bar"></div><span>&mdash;</span>')
    return f'<section><h2>Score</h2><div class="bars">{"".join(out)}</div></section>'


def _render_env(d: Digest) -> str:
    if not d.attempts:
        return '<section><h2>Environment</h2><p class="muted">No build attempts.</p></section>'
    items = []
    for a in d.attempts:
        label, cls = _OUTCOME.get(a.outcome, (a.outcome, "muted"))
        dur = f" &middot; {fmt_num(a.duration_s)} s" if a.duration_s is not None else ""
        changes = (
            "<ul>" + "".join(f"<li><code>{esc(c)}</code></li>" for c in a.changes) + "</ul>"
            if a.changes
            else ""
        )
        error = f"<pre>{esc(a.error)}</pre>" if a.error else ""
        items.append(
            f'<li class="{esc(a.outcome)}"><b>Attempt {a.number}</b> &middot; Python '
            f'{esc(a.python)} &middot; <span class="{cls}">{label}</span>{dur}{changes}{error}</li>'
        )
    notes = "".join(f'<p class="muted">{esc(n)}</p>' for n in d.env_notes)
    return (
        f"<section><h2>Environment repair timeline</h2>"
        f'<p class="muted">{len(d.attempts)} attempt(s)</p>'
        f'<ol class="timeline">{"".join(items)}</ol>{notes}</section>'
    )


def _command_text(value: object) -> str | None:
    if isinstance(value, list):
        return " ".join(str(v) for v in value)
    return _str(value)


def _render_experiment(d: Digest) -> str:
    started = d.experiment.get("started") or {}
    finished = d.experiment.get("finished") or {}
    if not started and not finished and d.smoke is None and not d.metrics:
        return '<section><h2>Experiment</h2><p class="muted">Experiment was not run.</p></section>'
    rows = [
        ("Command", f"<code>{esc(_command_text(started.get('command')))}</code>"),
        ("Workdir", f"<code>{esc(started.get('workdir') or '.')}</code>"),
        ("Time limit", f"{fmt_num(started.get('time_limit_s'))} s"),
    ]
    if d.smoke is not None:
        rows.append(("Smoke test", f"exit {fmt_num(d.smoke.get('exit_code'))}"))
    if finished:
        flags = [
            name
            for name in ("completed", "budget_scaled", "timed_out")
            if finished.get(name) is True
        ]
        rows += [
            ("Exit code", fmt_num(finished.get("exit_code"))),
            ("Duration", f"{fmt_num(finished.get('duration_s'))} s"),
            ("Flags", esc(", ".join(flags) or "none")),
        ]
    meta = "".join(f"<dt>{k}</dt><dd>{v}</dd>" for k, v in rows)
    metrics = ""
    if d.metrics:
        body = "".join(
            f"<tr><td>{esc(m.get('claim_id'))}</td><td>{esc(m.get('metric'))}</td>"
            f'<td class="n">{fmt_num(m.get("value"))}</td><td><code>{esc(m.get("line"))}</code>'
            "</td></tr>"
            for m in d.metrics
        )
        metrics = (
            "<h2>Metrics found</h2><table><tr><th>Claim</th><th>Metric</th><th>Value</th>"
            f"<th>Log line</th></tr>{body}</table>"
        )
    return f'<section><h2>Experiment</h2><dl class="meta">{meta}</dl>{metrics}</section>'


def _render_claims(d: Digest, report: dict[str, Any]) -> str:
    raw = report.get("claim_checks")
    checks = [c for c in raw if isinstance(c, dict)] if isinstance(raw, list) else d.claim_checks
    if not checks:
        note = (
            "No claims were provided or found for this paper; L5 cannot be reached."
            if d.claims_source in (None, "none")
            else "Claims were loaded but not checked."
        )
        return f'<section><h2>Claims</h2><p class="muted">{esc(note)}</p></section>'
    body = []
    passed = 0
    for c in checks:
        cid = c.get("claim_id")
        info = d.claim_info.get(cid, {}) if isinstance(cid, str) else {}
        paper, got = c.get("paper_value"), c.get("reproduced_value")
        delta = (
            got - paper if isinstance(got, int | float) and isinstance(paper, int | float) else None
        )
        status = str(c.get("status") or "")
        passed += status == "pass"
        unit = f" {esc(info['unit'])}" if _str(info.get("unit")) else ""
        notes = [str(c["reason"])] if c.get("reason") else []
        if c.get("budget_scaled"):
            notes.append("value from a budget-scaled run: counts as partial, not L5")
        reason = "".join(f'<div class="muted">{esc(n)}</div>' for n in notes)
        # вердикт считается по эффективному допуску; базовый показываем, если он отличается
        tol, eff = c.get("tolerance"), c.get("effective_tolerance")
        shown = eff if isinstance(eff, int | float) else tol
        tol_cell = f"&plusmn;{fmt_num(shown)}"
        if isinstance(eff, int | float) and isinstance(tol, int | float) and eff > tol:
            tol_cell += f'<div class="muted">base &plusmn;{fmt_num(tol)}</div>'
        n_runs, std = c.get("n_runs"), c.get("std")
        runs_note = ""
        if isinstance(n_runs, int) and n_runs > 1:
            spread = f", sd {fmt_num(std)}" if isinstance(std, int | float) else ""
            runs_note = f'<div class="muted">mean of {n_runs} runs{spread}</div>'
        body.append(
            f"<tr><td>{esc(info.get('description') or cid)}{reason}</td>"
            f'<td class="n">{fmt_num(paper)}{unit}</td>'
            f'<td class="n">{fmt_num(got)}{runs_note}</td>'
            f'<td class="n">{"&mdash;" if delta is None else esc(f"{delta:+.4g}")}</td>'
            f'<td class="n">{tol_cell}</td>'
            f'<td><span class="badge {_STATUS_CLASS.get(status, "muted")}">{esc(status)}</span>'
            "</td></tr>"
        )
    source = f" &middot; source: {esc(d.claims_source)}" if d.claims_source else ""
    return (
        f'<section><h2>Claims</h2><p class="muted">{passed}/{len(checks)} passed{source}</p>'
        "<table><tr><th>Claim</th><th>Paper</th><th>Reproduced</th><th>&Delta;</th>"
        f"<th>Tolerance</th><th>Status</th></tr>{''.join(body)}</table></section>"
    )


def _render_author_fixes(d: Digest) -> str:
    if not d.author_fixes:
        body = '<p class="muted">No inconsistencies in the authors\' pinned dependencies found.</p>'
    else:
        body = "<ul>" + "".join(f"<li><code>{esc(c)}</code></li>" for c in d.author_fixes)
        body += "</ul>"
    return f"<section><h2>Issues found in the authors' setup</h2>{body}</section>"


def render_report(records: list[dict[str, Any]], report: dict[str, Any] | None = None) -> str:
    """Render the full HTML page. `report` is the parsed report.json (optional)."""
    rep = report or {}
    d = digest_trace(records)
    level, partial = _level(d, rep)
    title = _str(rep.get("paper_title")) or d.paper_title or d.repo_url or "run"
    parts = [
        _render_header(d, rep),
        _render_pyramid(level, partial),
        _render_score(d, rep),
        _render_env(d),
        _render_experiment(d),
        _render_claims(d, rep),
        _render_author_fixes(d),
    ]
    return (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        '<meta name="color-scheme" content="light dark">'
        f"<title>ReproLab report &middot; {esc(title)}</title><style>{CSS}</style></head>"
        f"<body><main>{''.join(parts)}<footer>Generated by ReproLab</footer></main></body></html>"
    )


def render_run_dir(run_dir: Path) -> str:
    try:
        text = (run_dir / "trace.jsonl").read_text(encoding="utf-8", errors="replace")
    except OSError:
        text = ""
    report: dict[str, Any] | None = None
    try:
        loaded = json.loads((run_dir / "report.json").read_text(encoding="utf-8"))
        report = loaded if isinstance(loaded, dict) else None
    except (OSError, ValueError):
        report = None
    return render_report(parse_jsonl(text), report)


def write_report(run_dir: Path) -> Path:
    """Render `run_dir/report.html` from its trace.jsonl and report.json."""
    path = run_dir / REPORT_HTML
    path.write_bytes(render_run_dir(run_dir).encode("utf-8"))
    return path
