"""Export real run traces into demo/runs/ for the static demo (e.g. GitHub Pages).

Usage:
    python scripts/export_demo_runs.py                     # best finished run per repository
    python scripts/export_demo_runs.py run-94b8dfa7 ...    # explicit run ids
    python scripts/export_demo_runs.py --limit 6 --out demo/runs

Writes demo/runs/<run_id>.jsonl (redacted copy of runs/<run_id>/trace.jsonl) and
demo/runs/index.json (summaries in the same shape as GET /api/runs, plus paper_title/arxiv).
Local paths such as C:\\Users\\... or /home/... are replaced with "<local>".
Standard library only; reuses reprolab.server.summarize_run when the package is importable.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

RUN_ID_RE = re.compile(r"^run-[0-9A-Za-z_-]+$")
# Абсолютные пути Windows (любой диск) и домашние каталоги POSIX/macOS
WIN_PATH_RE = re.compile(r"\b[A-Za-z]:[\\/][^\s\"'<>|*?]*")
POSIX_HOME_RE = re.compile(r"(?<![\w.])/(?:home|Users)/[^\s\"'<>|]*")
AUTHOR_FIX_MARK = "required by"

try:  # тот же расчёт сводки, что и в GET /api/runs
    from reprolab.server import parse_benchmarks, read_compare, summarize_run
except Exception:  # noqa: BLE001 — пакет может быть не установлен
    parse_benchmarks = None  # type: ignore[assignment]
    read_compare = None  # type: ignore[assignment]
    summarize_run = None  # type: ignore[assignment]


def redact(value: Any) -> Any:
    if isinstance(value, str):
        return POSIX_HOME_RE.sub("<local>", WIN_PATH_RE.sub("<local>", value))
    if isinstance(value, list):
        return [redact(v) for v in value]
    if isinstance(value, dict):
        return {k: redact(v) for k, v in value.items()}
    return value


def read_records(path: Path) -> list[dict[str, Any]]:
    records = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(rec, dict) and rec.get("event"):
            records.append(rec)
    return records


def fallback_summary(run_id: str, records: list[dict[str, Any]]) -> dict[str, Any]:
    """Копия логики reprolab.server.summarize_run на случай, если пакет не импортируется."""
    s: dict[str, Any] = {
        "run_id": run_id,
        "repo_url": None,
        "started_at": None,
        "finished": False,
        "level": None,
        "score": None,
        "failed_stage": None,
        "mode": None,
        "attempts": 0,
        "author_fixes": 0,
        "claims_passed": 0,
        "claims_total": 0,
    }
    loaded = checked = 0
    for rec in records:
        data = rec.get("data") if isinstance(rec.get("data"), dict) else {}
        ev = rec.get("event")
        if ev == "run_started":
            s["started_at"], s["repo_url"] = rec.get("ts"), data.get("repo_url")
            s["mode"] = data.get("mode") if data.get("mode") in ("repair", "naive") else "repair"
        elif ev == "attempt_started":
            s["attempts"] += 1
        elif ev == "fix_applied" and isinstance(data.get("changes"), list):
            s["author_fixes"] += sum(
                1 for c in data["changes"] if isinstance(c, str) and AUTHOR_FIX_MARK in c
            )
        elif ev == "claims_loaded":
            loaded = len(data["claims"]) if isinstance(data.get("claims"), list) else 0
        elif ev == "claim_checked":
            checked += 1
            s["claims_passed"] += data.get("status") == "pass"
        elif ev == "scored":
            s["level"] = data.get("level") if isinstance(data.get("level"), int) else None
            s["score"] = (
                float(data["total"]) if isinstance(data.get("total"), int | float) else None
            )
        elif ev == "run_finished":
            s["finished"], s["failed_stage"] = True, data.get("failed_stage")
    s["claims_total"] = checked or loaded
    return s


def summarize(run_id: str, records: list[dict[str, Any]]) -> dict[str, Any]:
    s = summarize_run(run_id, records) if summarize_run else fallback_summary(run_id, records)
    return derive_level(s)


def derive_level(s: dict[str, Any]) -> dict[str, Any]:
    """Правило Scorer: L5 — только если прошли все claims; иначе L4 (+ L5 partial).

    Старые trace хранят прежний scored.level — пересчитываем по claim_checked.
    """
    level, passed, total = s.get("level"), s.get("claims_passed") or 0, s.get("claims_total") or 0
    if isinstance(level, int) and level >= 4 and total:
        s["level"] = 5 if passed == total else 4
        s["level5_partial"] = 0 < passed < total
    return s


def load_benchmarks() -> list[dict[str, Any]]:
    path = ROOT / "benchmarks" / "reprolab-mini.yaml"
    if parse_benchmarks is None or not path.is_file():
        return []
    try:
        return list(parse_benchmarks(path.read_text(encoding="utf-8")))
    except Exception:  # noqa: BLE001
        return []


def repo_key(url: str | None) -> str:
    return re.sub(r"(\.git)?/*$", "", str(url or "")).lower()


def rank(s: dict[str, Any]) -> tuple[int, int, int, str]:
    """Самый «показательный» прогон: уровень, прошедшие claims, проблемы у авторов, новее."""
    level = s["level"] if isinstance(s["level"], int) else -1
    passed = int(s.get("claims_passed") or 0)
    return level, passed, int(s["author_fixes"] or 0), str(s["started_at"] or "")


def pick_best(summaries: list[dict[str, Any]], limit: int) -> list[str]:
    best: dict[str, dict[str, Any]] = {}
    for s in summaries:
        if not s["finished"] or not str(s["repo_url"] or "").startswith(("https://", "http://")):
            continue
        k = repo_key(s["repo_url"])
        if k not in best or rank(s) > rank(best[k]):
            best[k] = s
    ordered = sorted(best.values(), key=rank, reverse=True)
    return [s["run_id"] for s in ordered[:limit]]


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "run_ids", nargs="*", help="run ids to export (default: best finished run per repo)"
    )
    ap.add_argument("--runs-dir", type=Path, default=ROOT / "runs")
    ap.add_argument("--out", type=Path, default=ROOT / "demo" / "runs")
    ap.add_argument("--limit", type=int, default=8, help="max runs when picking automatically")
    args = ap.parse_args()

    runs_dir: Path = args.runs_dir
    available: dict[str, list[dict[str, Any]]] = {}
    for child in sorted(runs_dir.iterdir()) if runs_dir.is_dir() else []:
        trace = child / "trace.jsonl"
        if RUN_ID_RE.match(child.name) and trace.is_file():
            available[child.name] = [redact(r) for r in read_records(trace)]
    if not available:
        print(f"No traces found in {runs_dir}", file=sys.stderr)
        return 1

    summaries = {rid: summarize(rid, recs) for rid, recs in available.items()}
    if args.run_ids:
        missing = [r for r in args.run_ids if r not in available]
        if missing:
            print(f"Unknown run ids: {', '.join(missing)}", file=sys.stderr)
            return 1
        chosen = list(dict.fromkeys(args.run_ids))
    else:
        chosen = pick_best(list(summaries.values()), args.limit)
    # пары naive/repair экспортируем вместе
    if read_compare is not None:
        for rid in list(chosen):
            pair = read_compare(runs_dir / rid)
            if pair:
                for other in pair.values():
                    if other in available and other not in chosen:
                        chosen.append(other)

    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)
    for stale in out.glob("run-*.jsonl"):
        if stale.stem not in chosen:
            stale.unlink()

    titles = {repo_key(b.get("repo")): b for b in load_benchmarks()}
    index = []
    for rid in chosen:
        recs = available[rid]
        (out / f"{rid}.jsonl").write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in recs) + "\n", encoding="utf-8"
        )
        summary = dict(summaries[rid])
        bench = titles.get(repo_key(summary["repo_url"]))
        if bench:
            summary["paper_title"], summary["arxiv"] = bench.get("paper_title"), bench.get("arxiv")
        if read_compare is not None:
            pair = read_compare(runs_dir / rid)
            if pair and rid in pair.values():
                other = pair["repair"] if pair["naive"] == rid else pair["naive"]
                if other in chosen:
                    summary["compare_with"] = other
        index.append(summary)
    index.sort(key=lambda s: s["started_at"] or "", reverse=True)
    (out / "index.json").write_text(
        json.dumps(index, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    leaks = [
        p.name for p in out.glob("run-*.jsonl") if WIN_PATH_RE.search(p.read_text(encoding="utf-8"))
    ]
    print(
        f"Exported {len(index)} runs to {out}"
        + (f" (WARNING: paths left in {leaks})" if leaks else "")
    )
    for s in index:
        print(f"  {s['run_id']}  {s['repo_url']}  L{s['level']}  author_fixes={s['author_fixes']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
