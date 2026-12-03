"""Benchmark runner and results aggregation (`reprolab bench`, `reprolab results`).

Layout of a results directory `results/<name>/`:
  runs.jsonl    append-only log, one record per (repo id, mode, repeat) execution;
                the last record for a key wins. Committable (small, provenance).
  summary.md    human-readable summary + README-ready block      (committable)
  summary.csv   one row per run                                   (committable)
  summary.json  everything the markdown is built from             (committable)
  raw/          optional local copies of traces — git-ignored

The run directories themselves stay in `runs/` (git-ignored); runs.jsonl stores their paths.
"""

import csv
import io
import json
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from reprolab.agents.paper_parser import normalize_repo_url, parse_benchmark_entries
from reprolab.report import author_fix_changes
from reprolab.state import RunInput
from reprolab.stats import bootstrap_paired_diff, mcnemar_exact, wilson
from reprolab.taxonomy import (
    CODES,
    DEPENDENCY_ROT,
    Classification,
    classify,
    count_codes,
    data_of,
    effective_level,
    level_label,
    load_trace,
)

RUNS_FILE = "runs.jsonl"
MODES = ("naive", "repair")
THRESHOLDS = {"L1": 1, "L2": 2, "L3": 3, "L5": 5}
PRIMARY_THRESHOLD = "L2"  # RQ1 в протоколе — «достиг L2»
MAIN_STUDY_MIN_N = 30
README_BEGIN = "<!-- reprolab:results:begin -->"
README_END = "<!-- reprolab:results:end -->"


# --- suite --------------------------------------------------------------------------------


@dataclass
class SuiteEntry:
    id: str
    repo: str
    arxiv: str | None = None
    title: str | None = None
    command: list[str] | None = None
    workdir: str | None = None
    claims: list[dict[str, Any]] = field(default_factory=list)


def load_suite(path: Path) -> list[SuiteEntry]:
    """`selected:` entries of a benchmark yaml (same YAML subset as the Paper Parser)."""
    entries: list[SuiteEntry] = []
    seen: set[str] = set()
    for raw in parse_benchmark_entries(path.read_text(encoding="utf-8")):
        repo, sid = raw.get("repo"), raw.get("id")
        if not isinstance(repo, str) or not isinstance(sid, str):
            raise ValueError(f"suite entry without id/repo: {raw!r}")
        if sid in seen:
            raise ValueError(f"duplicate suite id: {sid}")
        seen.add(sid)
        paper_raw = raw.get("paper")
        paper: dict[str, Any] = paper_raw if isinstance(paper_raw, dict) else {}
        command = raw.get("command")
        workdir = raw.get("workdir")
        entries.append(
            SuiteEntry(
                id=sid,
                repo=repo,
                arxiv=str(paper["arxiv"]) if paper.get("arxiv") else None,
                title=str(paper["title"]) if paper.get("title") else None,
                command=[str(a) for a in command] if isinstance(command, list) else None,
                workdir=str(workdir) if isinstance(workdir, str) else None,
                claims=[c for c in raw.get("claims") or [] if isinstance(c, dict)],
            )
        )
    return entries


def run_input_for(entry: SuiteEntry, mode: str, *, explicit: bool) -> RunInput:
    """RunInput for a suite entry. `explicit` passes command/workdir/claims from the suite
    (needed when the suite is not the file the Paper Parser reads by default)."""
    extra: dict[str, Any] = {}
    if explicit:
        claims = []
        for c in entry.claims:
            if c.get("metric") is None or c.get("value") is None:
                continue
            desc = f"{c['metric']} ({c['source']})" if c.get("source") else str(c["metric"])
            claims.append(
                {
                    k: v
                    for k, v in {
                        "id": c.get("id"),
                        "description": desc,
                        "metric": c["metric"],
                        "value": c["value"],
                        "tolerance": c.get("tolerance"),
                        "unit": c.get("unit"),
                        "pattern": c.get("pattern"),
                        "scale": c.get("scale"),
                    }.items()
                    if v is not None
                }
            )
        extra = {"claims": claims, "command": entry.command, "workdir": entry.workdir}
    return RunInput(repo_url=entry.repo, arxiv_id=entry.arxiv, mode=mode, **extra)


# --- runs.jsonl ---------------------------------------------------------------------------


def _key(rec: dict[str, Any]) -> tuple[str, str, int]:
    return (str(rec.get("id")), str(rec.get("mode")), int(rec.get("repeat") or 1))


def read_records(out_dir: Path) -> list[dict[str, Any]]:
    path = out_dir / RUNS_FILE
    if not path.exists():
        return []
    records = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            if isinstance(rec, dict):
                records.append(rec)
    return records


def latest_records(records: Iterable[dict[str, Any]]) -> dict[tuple[str, str, int], dict[str, Any]]:
    latest: dict[tuple[str, str, int], dict[str, Any]] = {}
    for rec in records:
        latest[_key(rec)] = rec
    return latest


def append_record(out_dir: Path, rec: dict[str, Any]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / RUNS_FILE).open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


class BenchAborted(RuntimeError):
    """Stop the whole bench (e.g. the disk is almost full); the pending pair is not recorded,
    so `--resume` runs it later."""


# run_fn(RunInput) -> (run_id, run_dir, level or None); исключение = внутренняя ошибка
RunFn = Callable[[RunInput], tuple[str, Path, int | None]]


def run_suite(
    entries: list[SuiteEntry],
    modes: list[str],
    repeat: int,
    out_dir: Path,
    run_fn: RunFn,
    *,
    explicit: bool,
    resume: bool = False,
    echo: Callable[[str], None] = print,
) -> list[dict[str, Any]]:
    """Run every entry x mode x repeat sequentially; failures are recorded and skipped over."""
    done = {
        k for k, r in latest_records(read_records(out_dir)).items() if r.get("status") == "finished"
    }
    if done and not resume:
        raise ValueError(f"{out_dir / RUNS_FILE} already has runs; pass --resume or a new --out")
    new: list[dict[str, Any]] = []
    total = len(entries) * len(modes) * repeat
    n = 0
    for entry in entries:
        for mode in modes:
            for rep in range(1, repeat + 1):
                n += 1
                key = (entry.id, mode, rep)
                if key in done:
                    echo(f"[{n}/{total}] {entry.id} {mode} #{rep}: done, skipped")
                    continue
                rec: dict[str, Any] = {
                    "id": entry.id,
                    "repo": entry.repo,
                    "paper": entry.title,
                    "mode": mode,
                    "repeat": rep,
                    "started": _now(),
                }
                echo(f"[{n}/{total}] {entry.id} {mode} #{rep}: running")
                try:
                    run_id, run_dir, level = run_fn(run_input_for(entry, mode, explicit=explicit))
                    rec.update(run_id=run_id, run_dir=run_dir.as_posix(), level=level)
                    rec["status"] = "finished"
                except BenchAborted as exc:
                    echo(f"    -> bench stopped: {exc}")
                    return new
                except Exception as exc:  # продолжаем со следующей пары, ошибку пишем в журнал
                    rec.update(status="error", error=f"{type(exc).__name__}: {exc}"[:500])
                    run_dir_attr = getattr(exc, "run_dir", None)
                    if isinstance(run_dir_attr, Path):
                        rec["run_dir"] = run_dir_attr.as_posix()
                rec["finished"] = _now()
                append_record(out_dir, rec)
                new.append(rec)
                level_txt = "none" if rec.get("level") is None else f"L{rec['level']}"
                echo(f"    -> {rec['status']} {rec.get('run_id', '')} level={level_txt}")
    return new


# --- per-run summary ----------------------------------------------------------------------


@dataclass
class RunSummary:
    run_id: str
    run_dir: str
    repo_url: str | None
    mode: str
    mode_inferred: bool
    arxiv_id: str | None
    title: str | None
    level: int | None
    level5_partial: bool
    level_label: str
    finished: bool
    failed_stage: str | None
    attempts: int
    fix_events: int
    fix_changes: int
    rule_fixes: int
    llm_fixes: int
    author_issues: int
    claims_passed: int
    claims_total: int
    duration_s: float
    started: str | None
    taxonomy: Classification

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["taxonomy"] = {
            "codes": self.taxonomy.codes,
            "first_blocking": self.taxonomy.first_blocking,
            "terminal": self.taxonomy.terminal,
        }
        return out


def _ts(value: Any) -> datetime | None:
    try:
        return datetime.fromisoformat(str(value))
    except ValueError:
        return None


def is_llm_fix(rec: dict[str, Any]) -> bool:
    """LLM-made fix: `fix_applied` with data.source == "llm", or any llm_* fix event."""
    event = str(rec.get("event") or "")
    if event.startswith("llm_") and "fix" in event:
        return True
    return event == "fix_applied" and str(data_of(rec).get("source") or "") == "llm"


def summarize_records(records: list[dict[str, Any]], run_dir: Path) -> RunSummary:
    started = next((r for r in records if r.get("event") == "run_started"), None)
    sdata = data_of(started) if started else {}
    mode_raw = sdata.get("mode")
    title = None
    level: int | None = None
    partial = False
    failed_stage = None
    claims_total = 0
    checks: list[dict[str, Any]] = []
    for rec in records:
        d, ev = data_of(rec), rec.get("event")
        if ev == "paper_fetched" and d.get("title"):
            title = str(d["title"])
        elif ev == "claims_loaded":
            claims_total = len(d.get("claims") or [])
        elif ev == "claim_checked":
            checks.append(d)
        elif ev == "scored":
            level = d.get("level") if isinstance(d.get("level"), int) else None
            partial = bool(d.get("level5_partial"))
        elif ev == "run_finished":
            failed_stage = d.get("failed_stage")
    report_path = run_dir / "report.json"
    if report_path.exists():
        try:
            rep = json.loads(report_path.read_text(encoding="utf-8"))
            level = rep.get("level_reached", level)
            partial = bool(rep.get("level5_partial", partial))
            title = title or rep.get("paper_title")
        except (OSError, ValueError):
            pass
    # старые trace посчитаны прежним правилом L5 — пересчитываем по claim_checked
    level, partial = effective_level(level, records)
    fixes = [r for r in records if r.get("event") == "fix_applied" or is_llm_fix(r)]
    llm = sum(1 for r in fixes if is_llm_fix(r))
    times = [t for t in (_ts(r.get("ts")) for r in records) if t is not None]
    tax = classify(records)
    return RunSummary(
        run_id=str((started or {}).get("run_id") or run_dir.name),
        run_dir=run_dir.as_posix(),
        repo_url=sdata.get("repo_url"),
        mode=str(mode_raw or "repair"),
        mode_inferred=mode_raw is None,
        arxiv_id=sdata.get("arxiv_id"),
        title=title,
        level=level,
        level5_partial=partial,
        level_label=level_label(level, partial, records),
        finished=tax.finished,
        failed_stage=failed_stage,
        attempts=sum(1 for r in records if r.get("event") == "attempt_started"),
        fix_events=len(fixes),
        fix_changes=sum(len(data_of(r).get("changes") or []) for r in fixes),
        rule_fixes=len(fixes) - llm,
        llm_fixes=llm,
        author_issues=len(author_fix_changes(records)),
        claims_passed=sum(1 for c in checks if c.get("status") == "pass"),
        claims_total=len(checks) or claims_total,
        duration_s=round((max(times) - min(times)).total_seconds(), 1) if times else 0.0,
        started=str(records[0].get("ts")) if records else None,
        taxonomy=tax,
    )


def summarize_run(run_dir: Path) -> RunSummary:
    return summarize_records(load_trace(run_dir / "trace.jsonl"), run_dir)


# --- import of existing runs (ad-hoc pilot) -----------------------------------------------


def import_runs(
    runs_dir: Path, out_dir: Path, suite: list[SuiteEntry] | None = None
) -> list[dict[str, Any]]:
    """Build runs.jsonl from existing finished run dirs: latest run per (repo, mode)."""
    by_url = {normalize_repo_url(e.repo): e for e in suite or []}
    latest: dict[tuple[str, str], RunSummary] = {}
    for trace in sorted(runs_dir.glob("*/trace.jsonl")):
        s = summarize_run(trace.parent)
        if not s.finished or not s.repo_url:
            continue
        key = (normalize_repo_url(s.repo_url), s.mode)
        if key not in latest or (s.started or "") > (latest[key].started or ""):
            latest[key] = s
    records = []
    for (url, mode), s in sorted(latest.items()):
        entry = by_url.get(url)
        rec = {
            "id": entry.id if entry else url.rstrip("/").rsplit("/", 1)[-1],
            "repo": s.repo_url,
            "paper": s.title or (entry.title if entry else None),
            "mode": mode,
            "repeat": 1,
            "run_id": s.run_id,
            "run_dir": s.run_dir,
            "level": s.level,
            "status": "finished",
            "imported": True,
            "mode_inferred": s.mode_inferred,
            "started": s.started,
        }
        append_record(out_dir, rec)
        records.append(rec)
    return records


# --- aggregation --------------------------------------------------------------------------


def _reached(level: int | None, threshold: int) -> bool:
    return level is not None and level >= threshold


def _prop(k: int, n: int) -> dict[str, Any]:
    if n == 0:
        return {"k": 0, "n": 0, "p": None, "low": None, "high": None}
    w = wilson(k, n)
    return {"k": k, "n": n, "p": w.p, "low": w.low, "high": w.high}


def _level_name(level: int | None) -> str:
    return "none" if level is None else f"L{level}"


def _locate_run_dir(raw: str, out_dir: Path) -> Path:
    """runs.jsonl хранит относительный путь (без личных путей хоста) — ищем его от cwd,
    затем от корня проекта, в котором лежит results/<name>/."""
    path = Path(raw)
    if path.is_absolute() or (path / "trace.jsonl").exists():
        return path
    for base in (out_dir.resolve().parent.parent, out_dir.resolve().parent):
        if (base / path / "trace.jsonl").exists():
            return base / path
    return path


def build_results(out_dir: Path, *, seed: int = 0, n_boot: int = 10_000) -> dict[str, Any]:
    records = read_records(out_dir)
    latest = latest_records(records)
    notes: list[str] = []
    missing: list[str] = []
    # для каждого (id, mode) — один завершённый повтор. Пара naive/repair для McNemar берётся
    # с ОДНИМ номером повтора (наименьший, где завершились оба режима); иначе — первый
    # завершённый повтор режима, и такой репо в парный тест не входит
    errors = 0
    order: list[str] = []
    papers: dict[str, str] = {}
    finished: dict[tuple[str, str], dict[int, dict[str, Any]]] = {}
    for (sid, mode, rep), rec in sorted(latest.items(), key=lambda kv: kv[0]):
        if sid not in order:
            order.append(sid)
        if rec.get("paper"):
            papers.setdefault(sid, str(rec["paper"]))
        if rec.get("status") != "finished":
            errors += 1
            continue
        finished.setdefault((sid, mode), {})[rep] = rec
    paired_rep: dict[str, int] = {}
    for sid in order:
        common = set(finished.get((sid, "naive"), {})) & set(finished.get((sid, "repair"), {}))
        if common:
            paired_rep[sid] = min(common)
    chosen: dict[tuple[str, str], RunSummary] = {}
    for (sid, mode), by_rep in finished.items():
        rep = paired_rep.get(sid, min(by_rep))
        rec = by_rep[rep]
        run_dir = _locate_run_dir(str(rec.get("run_dir") or ""), out_dir)
        if not (run_dir / "trace.jsonl").exists():
            missing.append(f"{sid}/{mode}: {run_dir.as_posix()}")
            continue
        chosen[(sid, mode)] = summarize_run(run_dir)
    if errors:
        notes.append(f"{errors} (repo, mode, repeat) execution(s) ended with an internal error.")
    if missing:
        notes.append(f"{len(missing)} run dir(s) listed in runs.jsonl are missing locally.")
    if any(r.get("imported") for r in latest.values()):
        notes.append(
            "Runs were imported from existing run directories (latest finished run per repo "
            "and mode), not produced by one pre-registered `reprolab bench` invocation."
        )
    if any(s.mode_inferred for s in chosen.values()):
        notes.append(
            "Some traces predate the `mode` field (contract v2); they are counted as `repair`, "
            "the only pipeline that existed then (with fewer fixers than today)."
        )
    if any(s.taxonomy.terminal == "INFRA" for s in chosen.values()):
        notes.append(
            "Some runs were stopped by harness problems (INFRA: stub stage, build timeout, "
            "launch path); their level is a lower bound for the repository, not a property of it."
        )

    if any(s.level5_partial for s in chosen.values()):
        notes.append(
            "Levels are recomputed from claim_checked events with the current rule: L5 only "
            "if every claim was checked and passed; otherwise L4 + 'L5 partial' (counted as "
            "L4 in distributions and tests)."
        )

    repos: list[dict[str, Any]] = []
    for sid in order:
        runs = {m: chosen[(sid, m)] for m in MODES if (sid, m) in chosen}
        if not runs:
            continue
        any_run = runs.get("repair") or runs["naive"]
        repos.append(
            {
                "id": sid,
                "paper": any_run.title or papers.get(sid),
                "repo": any_run.repo_url,
                "runs": {m: s.to_dict() for m, s in runs.items()},
            }
        )

    modes_present = [m for m in MODES if any(m in r["runs"] for r in repos)]
    distribution = {
        m: {
            name: sum(
                1 for r in repos if m in r["runs"] and _level_name(r["runs"][m]["level"]) == name
            )
            for name in ["none", "L0", "L1", "L2", "L3", "L4", "L5"]
        }
        for m in modes_present
    }

    # RQ1: парное сравнение naive vs repair
    pairs = [r for r in repos if r["id"] in paired_rep and len(r["runs"]) == 2]
    rq1: dict[str, Any] = {"n_pairs": len(pairs), "thresholds": {}}
    for name, t in THRESHOLDS.items():
        outcome = [
            (_reached(r["runs"]["naive"]["level"], t), _reached(r["runs"]["repair"]["level"], t))
            for r in pairs
        ]
        entry: dict[str, Any] = {
            "naive": _prop(sum(a for a, _ in outcome), len(outcome)),
            "repair": _prop(sum(b for _, b in outcome), len(outcome)),
            "b_naive_only": sum(1 for a, b in outcome if a and not b),
            "c_repair_only": sum(1 for a, b in outcome if b and not a),
        }
        if outcome:
            entry["p_value"] = mcnemar_exact(entry["b_naive_only"], entry["c_repair_only"])
            diff, lo, hi = bootstrap_paired_diff(outcome, n_boot=n_boot, seed=seed)
            entry.update(diff=diff, diff_low=lo, diff_high=hi, bootstrap_seed=seed, n_boot=n_boot)
        rq1["thresholds"][name] = entry
    if not pairs:
        rq1["note"] = "not computable: no repository has both a naive and a repair run"

    # таксономия
    taxonomy: dict[str, Any] = {}
    for m in modes_present:
        cls = [chosen[(r["id"], m)].taxonomy for r in repos if m in r["runs"]]
        first = [c.first_blocking for c in cls if c.first_blocking]
        first_counts = {code: first.count(code) for code in CODES if first.count(code)}
        non_infra = [c for c in first if c != "INFRA"]
        taxonomy[m] = {
            "runs": len(cls),
            "any": count_codes(cls),
            "first_blocking": first_counts,
            # RQ2: доля «гниения зависимостей» среди первых блокирующих причин (без INFRA)
            "dependency_rot_share": _prop(
                sum(c in DEPENDENCY_ROT for c in non_infra), len(non_infra)
            ),
        }

    # RQ3: ремонты правилами vs LLM
    repair_runs = [chosen[(r["id"], "repair")] for r in repos if "repair" in r["runs"]]
    repaired = [s for s in repair_runs if s.fix_events and _reached(s.level, 2)]
    fixes = {
        "rule_fix_events": sum(s.rule_fixes for s in chosen.values()),
        "llm_fix_events": sum(s.llm_fixes for s in chosen.values()),
        "fix_changes": sum(s.fix_changes for s in chosen.values()),
        "author_pin_fixes": sum(s.author_issues for s in chosen.values()),
        "successful_repairs": len(repaired),
        "successful_repairs_without_llm": _prop(
            sum(1 for s in repaired if s.llm_fixes == 0), len(repaired)
        ),
    }
    compute_s = round(sum(s.duration_s for s in chosen.values()), 1)
    return {
        "name": out_dir.name,
        "generated_at": _now(),
        "n_repos": len(repos),
        "n_runs": len(chosen),
        "modes": modes_present,
        "repos": repos,
        "level_distribution": distribution,
        "rq1": rq1,
        "taxonomy": taxonomy,
        "fixes": fixes,
        "compute_s": compute_s,
        "missing": missing,
        "notes": notes,
    }


# --- rendering ----------------------------------------------------------------------------


def _pct(p: float | None) -> str:
    return "—" if p is None else f"{100 * p:.0f}%"


def _ci(prop: dict[str, Any]) -> str:
    if not prop.get("n"):
        return "n/a (n = 0)"
    ci = f"[95% CI {_pct(prop['low'])}–{_pct(prop['high'])}]"
    return f"{prop['k']}/{prop['n']} = {_pct(prop['p'])} {ci}"


def _md_cell(value: Any) -> str:
    text = "—" if value is None or value == "" else str(value)
    return text.replace("|", "\\|").replace("\n", " ")


def _repo_row(r: dict[str, Any]) -> list[str]:
    runs = r["runs"]
    main = runs.get("repair") or runs.get("naive") or {}
    blocking = " \\| ".join(
        f"{m}: {runs[m]['taxonomy']['first_blocking'] or '—'}" for m in MODES if m in runs
    )
    repo = str(r["repo"] or "").removeprefix("https://github.com/")
    return [
        _md_cell(r["paper"]),
        _md_cell(repo),
        runs["naive"]["level_label"] if "naive" in runs else "—",
        runs["repair"]["level_label"] if "repair" in runs else "—",
        str(main.get("attempts", "—")),
        str(main.get("fix_changes", "—")),
        str(main.get("author_issues", "—")),
        f"{main.get('claims_passed', 0)}/{main.get('claims_total', 0)}",
        blocking,
    ]


def honesty_line(res: dict[str, Any]) -> str:
    n, pairs = res["n_repos"], res["rq1"]["n_pairs"]
    text = f"N = {n} repositories, {res['n_runs']} runs, {pairs} naive/repair pair(s)."
    if n < MAIN_STUDY_MIN_N:
        text += (
            f" This is below the {MAIN_STUDY_MIN_N} repositories planned for the main study; "
            "all numbers are descriptive, confidence intervals are wide and no claim of "
            "statistical significance is made."
        )
    return text


def readme_block(res: dict[str, Any]) -> str:
    lines = [README_BEGIN, f"**ReproLab results — `{res['name']}`.** {honesty_line(res)}", ""]
    for m in res["modes"]:
        reached = res["level_distribution"][m]
        n = sum(reached.values())
        l2 = sum(v for k, v in reached.items() if k in ("L2", "L3", "L4", "L5"))
        lines.append(f"- `{m}`: {l2}/{n} repositories reached ≥ L2 (imports OK).")
    t = res["rq1"]["thresholds"].get(PRIMARY_THRESHOLD, {})
    if res["rq1"]["n_pairs"] and "p_value" in t:
        lines.append(
            f"- RQ1 (≥ {PRIMARY_THRESHOLD}, paired, exact McNemar): p = {t['p_value']:.3g}; "
            f"difference repair − naive = {100 * t['diff']:+.0f} pp "
            f"[bootstrap 95% CI {100 * t['diff_low']:+.0f}…{100 * t['diff_high']:+.0f}]."
        )
    else:
        lines.append("- RQ1: not computed — no paired naive/repair runs in this set.")
    f = res["fixes"]
    lines.append(
        f"- Fixes: {f['rule_fix_events']} by deterministic rules, {f['llm_fix_events']} by LLM; "
        f"{f['author_pin_fixes']} corrected conflicting pins in the authors' own requirements."
    )
    lines.append(f"- Compute: {res['compute_s'] / 3600:.2f} h wall-clock in total.")
    lines.append(README_END)
    return "\n".join(lines)


def render_markdown(res: dict[str, Any]) -> str:
    out = [f"# ReproLab results: {res['name']}", "", f"Generated {res['generated_at']}.", ""]
    out += [honesty_line(res), ""]
    if res["notes"]:
        out += ["Notes:", *[f"- {n}" for n in res["notes"]], ""]
    out += [
        "## Per repository",
        "",
        "Attempts, fixes, author issues and claims are from the repair run (naive if absent).",
        "",
        "| paper | repo | naive | repair | attempts | fixes | author issues | claims passed | "
        "first blocking |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    out += ["| " + " | ".join(_repo_row(r)) + " |" for r in res["repos"]]
    out += [
        "",
        "## Level distribution",
        "",
        "| mode | " + " | ".join(["none", "L0", "L1", "L2", "L3", "L4", "L5"]) + " |",
        "|---" * 8 + "|",
    ]
    for m, dist in res["level_distribution"].items():
        out.append(f"| {m} | " + " | ".join(str(v) for v in dist.values()) + " |")
    out += ["", "## RQ1: naive vs repair (paired)", ""]
    rq1 = res["rq1"]
    if not rq1["n_pairs"]:
        out.append(f"{rq1['note']}.")
    else:
        out += [
            "| threshold | naive | repair | b / c | exact McNemar p | diff [bootstrap 95% CI] |",
            "|---|---|---|---|---|---|",
        ]
        for name, t in rq1["thresholds"].items():
            out.append(
                f"| ≥ {name} | {_ci(t['naive'])} | {_ci(t['repair'])} | "
                f"{t['b_naive_only']} / {t['c_repair_only']} | {t['p_value']:.3g} | "
                f"{100 * t['diff']:+.0f} pp "
                f"[{100 * t['diff_low']:+.0f}, {100 * t['diff_high']:+.0f}] |"
            )
        out += [
            "",
            "b = only naive reached the level, c = only repair did. Bootstrap: "
            f"{rq1['thresholds'][PRIMARY_THRESHOLD].get('n_boot')} resamples of repositories, "
            f"seed {rq1['thresholds'][PRIMARY_THRESHOLD].get('bootstrap_seed')}.",
        ]
    out += ["", "## Failure taxonomy", ""]
    for m, tax in res["taxonomy"].items():
        any_codes = ", ".join(f"{k} {v}" for k, v in tax["any"].items()) or "—"
        first = ", ".join(f"{k} {v}" for k, v in tax["first_blocking"].items()) or "—"
        out += [
            f"**{m}** ({tax['runs']} runs)",
            f"- runs with code (a run can have several): {any_codes}",
            f"- first blocking code: {first}",
            "- dependency rot (ABI/PIN/MISS/API/TOOL) among first blocking causes, INFRA "
            f"excluded: {_ci(tax['dependency_rot_share'])}",
            "",
        ]
    f = res["fixes"]
    out += [
        "## Fixes",
        "",
        f"- fix events by deterministic rules: {f['rule_fix_events']}; by LLM: "
        f"{f['llm_fix_events']} (individual changes: {f['fix_changes']})",
        f"- changes correcting the authors' own conflicting pins: {f['author_pin_fixes']}",
        f"- successful repairs (repair run with ≥ 1 fix reaching ≥ L2): {f['successful_repairs']};"
        f" without LLM: {_ci(f['successful_repairs_without_llm'])}",
        "",
        f"Total compute (sum of run wall-clock times): {res['compute_s']:.0f} s "
        f"({res['compute_s'] / 3600:.2f} h).",
        "",
        "## README block",
        "",
        "```markdown",
        readme_block(res),
        "```",
        "",
    ]
    if res["missing"]:
        out += ["## Missing run dirs", "", *[f"- {m}" for m in res["missing"]], ""]
    return "\n".join(out)


CSV_FIELDS = [
    "id",
    "paper",
    "repo",
    "mode",
    "run_id",
    "level",
    "level5_partial",
    "attempts",
    "fix_changes",
    "rule_fixes",
    "llm_fixes",
    "author_issues",
    "claims_passed",
    "claims_total",
    "codes",
    "first_blocking",
    "terminal",
    "failed_stage",
    "duration_s",
]


def render_csv(res: dict[str, Any]) -> str:
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=CSV_FIELDS, lineterminator="\n")
    w.writeheader()
    for r in res["repos"]:
        for m, s in r["runs"].items():
            w.writerow(
                {
                    **{k: s.get(k) for k in CSV_FIELDS if k in s},
                    "id": r["id"],
                    "paper": r["paper"],
                    "repo": r["repo"],
                    "mode": m,
                    "codes": " ".join(s["taxonomy"]["codes"]),
                    "first_blocking": s["taxonomy"]["first_blocking"] or "",
                    "terminal": s["taxonomy"]["terminal"] or "",
                }
            )
    return buf.getvalue()


def write_results(out_dir: Path, *, seed: int = 0, n_boot: int = 10_000) -> dict[str, Any]:
    res = build_results(out_dir, seed=seed, n_boot=n_boot)
    (out_dir / "summary.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), "utf-8")
    (out_dir / "summary.csv").write_text(render_csv(res), "utf-8")
    (out_dir / "summary.md").write_text(render_markdown(res), "utf-8")
    return res
