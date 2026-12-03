"""Deterministic failure taxonomy over a run trace (Research Protocol v1, section 5).

Every problem observed in a trace becomes an `Issue` with one code. A run gets the set of all
codes (including problems that were repaired later), the *first blocking* code (the earliest
failure — what a README baseline would have hit) and the *terminal* code (what stopped this
run, None when the pipeline finished without a failed stage).

Codes:
  ABI   no wheels / distribution for the Python version
  PIN   conflicting pins in the authors' own requirements
  MISS  dependency file missing or incomplete (No module named ...)
  API   removed or changed API in the stdlib or a library
  TOOL  build tooling cannot handle the old environment (compilers, setup.py, uv/pip)
  HW    CUDA / GPU / out of memory
  DATA  dataset unavailable (download error, missing data file)
  NET   network error at run time
  CODE  exception in the authors' code after imports were OK
  INFRA problem of the harness itself (Docker unavailable, stub stage, build timeout, network
        error while pulling ReproLab's own base images, local package not on PYTHONPATH) —
        not a property of the analyzed repository
  OTHER failure that matched no rule (kept visible instead of being forced into a code)
  NONE  no problems at all

Classification is regex-based and purely a function of the trace: same trace, same codes.
"""

import json
import re
import sys
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

CODES = (
    "ABI",
    "PIN",
    "MISS",
    "API",
    "TOOL",
    "HW",
    "DATA",
    "NET",
    "CODE",
    "INFRA",
    "OTHER",
    "NONE",
)
# «гниение зависимостей» для RQ2
DEPENDENCY_ROT = frozenset({"ABI", "PIN", "MISS", "API", "TOOL"})

EVIDENCE_CHARS = 240

_LOCAL_PATH_RE = re.compile(r"[A-Za-z]:[\\/]+Users[\\/]+[^\\/\"'\s]+", re.IGNORECASE)
_HOME_RE = re.compile(r"/(?:home|Users)/[^/\"'\s]+")
_ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")

_ABI_RE = re.compile(
    r"only found wheels|python abi tags|no wheels? (?:with a matching|for)|"
    r"requires-python|no compatible distribution for python|"
    r"is not supported on this platform|wheels for cp\d",
    re.IGNORECASE,
)
_PIN_RE = re.compile(
    r"requirements are unsatisfiable|no solution found when resolving|"
    r"ResolutionImpossible|conflicting dependencies|are incompatible|"
    r"No matching distribution found|required by",
    re.IGNORECASE,
)
_TOOL_RE = re.compile(
    # «failed to build: failed to solve» — шаблон BuildKit в любой ошибке, его не считаем
    r"subprocess-exited-with-error|metadata-generation-failed|Failed building wheel|"
    r"Failed to (?:download and )?build [`\w]|Failed to prepare distributions|"
    r"error: command '[^']*(?:gcc|g\+\+|cc|cl\.exe)' failed|gcc: (?:command )?not found|"
    r"Microsoft Visual C\+\+|setup\.py egg_info|Cython|uv: not found|"
    r"pip install uv|No module named 'setuptools'|legacy-install-failure",
    re.IGNORECASE,
)
_BUILD_TIMEOUT_RE = re.compile(r"docker build timed out", re.IGNORECASE)
_HW_RE = re.compile(
    r"CUDA (?:error|out of memory|driver)|no CUDA GPUs|Torch not compiled with CUDA|"
    r"CUDA_ERROR|cudaGetDevice|libcuda\.so|out of memory|OutOfMemoryError|"
    r"no kernel image is available|NVIDIA driver|could not select device driver",
    re.IGNORECASE,
)
_DATA_RE = re.compile(
    r"URLError|HTTPError|urlopen error|error while downloading|failed to download|"
    r"Downloading .*(?:Error|failed)|FileNotFoundError|No such file or directory",
    re.IGNORECASE,
)
_NET_RE = re.compile(
    r"Temporary failure in name resolution|Name or service not known|Network is unreachable|"
    r"Connection refused|Max retries exceeded|getaddrinfo failed|Could not resolve host|"
    r"ConnectionError|ConnectTimeout|dial tcp|connection attempt failed|TLS handshake timeout|"
    r"i/o timeout",
    re.IGNORECASE,
)
# сборка не смогла скачать базовый образ самого ReproLab (python-slim, uv) — проблема харнесса
_BASE_IMAGE_RE = re.compile(
    r"load metadata for (?:docker\.io/library/python|ghcr\.io/astral-sh/uv)", re.IGNORECASE
)
_NO_MODULE_RE = re.compile(r"No module named '([^']+)'")
_CANNOT_IMPORT_RE = re.compile(r"cannot import name '([^']+)' from '([^']+)'")
_API_RE = re.compile(
    r"AttributeError|cannot import name|Descriptors cannot not be created directly|"
    r"has no attribute|was removed in|is deprecated and (?:has been )?removed",
    re.IGNORECASE,
)
_HINT_RE = re.compile(
    r"hint:|error|wheels|unsatisf|No module|cannot import|Exception|Traceback|timed out",
    re.IGNORECASE,
)
_DOCKERFILE_LINE_RE = re.compile(r"^>*\s*\d+\s*\|")
_TRACEBACK_RE = re.compile(r"Traceback \(most recent call last\)|\b\w+(?:Error|Exception)\b")


@dataclass
class Issue:
    code: str
    index: int  # номер события в trace
    agent: str | None
    event: str
    blocking: bool  # остановило ли событие текущую попытку/стадию
    evidence: str
    detail: str = ""


@dataclass
class Classification:
    run_id: str | None
    codes: list[str]
    first_blocking: str | None
    terminal: str | None
    finished: bool
    issues: list[Issue] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# --- helpers ------------------------------------------------------------------------------


def load_trace(path: Path) -> list[dict[str, Any]]:
    """Trace records; malformed lines are skipped (a run may be cut mid-write)."""
    records: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except ValueError:
            continue
        if isinstance(rec, dict):
            records.append(rec)
    return records


def redact_text(text: str) -> str:
    """Remove local user paths (`C:\\Users\\name`, `/home/name`) from a string."""
    return _HOME_RE.sub("<HOME>", _LOCAL_PATH_RE.sub("<HOME>", text))


def redact(value: Any) -> Any:
    """Recursively apply `redact_text` to every string in a JSON-like value."""
    if isinstance(value, str):
        return redact_text(value)
    if isinstance(value, list):
        return [redact(v) for v in value]
    if isinstance(value, dict):
        return {k: redact(v) for k, v in value.items()}
    return value


def data_of(rec: dict[str, Any]) -> dict[str, Any]:
    data = rec.get("data")
    return data if isinstance(data, dict) else {}


def evidence_line(text: str, pattern: re.Pattern[str] | None = None) -> str:
    """The most telling line(s) of a log: uv's 'Because …' explanation, else a match, else tail."""
    text = redact_text(_ANSI_RE.sub("", text))
    because = re.search(r"Because .*?(?:unsatisfiable|incompatible)\.", text, re.S)
    if because:
        found = " ".join(re.sub(r"[╰─▶│×]", " ", because.group(0)).split())
    else:
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        noise = ("View build details", "-----", "failed to solve", "Dockerfile:")
        lines = [
            ln
            for ln in lines
            if not any(n in ln for n in noise) and not _DOCKERFILE_LINE_RE.match(ln)
        ]
        hit = [ln for ln in lines if pattern is not None and pattern.search(ln)]
        hint = [ln for ln in lines if _HINT_RE.search(ln)]
        found = (hit or hint or lines or [""])[-1]
    return found if len(found) <= EVIDENCE_CHARS else found[: EVIDENCE_CHARS - 1] + "…"


def claim_counts(records: list[dict[str, Any]]) -> tuple[int, int, int]:
    """(passed, checked, total) from `claim_checked` events; not_run = not checked."""
    checks = [data_of(r) for r in records if r.get("event") == "claim_checked"]
    passed = sum(1 for c in checks if c.get("status") == "pass")
    checked = sum(1 for c in checks if c.get("status") not in (None, "not_run"))
    return passed, checked, len(checks)


def effective_level(recorded: int | None, records: list[dict[str, Any]]) -> tuple[int | None, bool]:
    """(level, level5_partial) under the current pyramid rule, recomputed from the trace.

    L5 only if every claim was checked and passed on a full-length run; otherwise the level
    stays L4 and "partial" means at least one claim passed. Old traces were scored with a
    looser rule, so the recorded `scored.level` / report level is not trusted at L4+.
    """
    if recorded is None or recorded < 4:
        return recorded, False
    passed, _checked, total = claim_counts(records)
    scaled = any(
        data_of(r).get("budget_scaled") for r in records if r.get("event") == "claim_checked"
    )
    if total and passed == total and not scaled:
        return 5, False
    return 4, passed > 0


def level_label(level: int | None, partial: bool, records: list[dict[str, Any]]) -> str:
    """ "L2", "none", or "L4 · L5 partial (k/n claims passed)"."""
    if level is None:
        return "none"
    if partial:
        passed, _checked, total = claim_counts(records)
        return f"L{level} · L5 partial ({passed}/{total} claims passed)"
    return f"L{level}"


def _local_roots(records: list[dict[str, Any]]) -> set[str]:
    """Top-level directories of the repository (entrypoint paths, workdirs)."""
    roots: set[str] = set()
    for rec in records:
        d = data_of(rec)
        if rec.get("event") == "entrypoints_detected":
            for ep in d.get("entrypoints") or []:
                if isinstance(ep, str) and "/" in ep.replace("\\", "/"):
                    roots.add(ep.replace("\\", "/").split("/")[0])
        if rec.get("event") in ("smoke_started", "experiment_started"):
            wd = d.get("workdir")
            if isinstance(wd, str) and wd:
                roots.add(wd.replace("\\", "/").split("/")[0])
    return roots


def classify_build_error(error: str) -> str | None:
    if _BUILD_TIMEOUT_RE.search(error):
        return "INFRA"
    if _BASE_IMAGE_RE.search(error) and _NET_RE.search(error):
        return "INFRA"
    if _ABI_RE.search(error):
        return "ABI"
    if _PIN_RE.search(error):
        return "PIN"
    if _TOOL_RE.search(error):
        return "TOOL"
    if _NET_RE.search(error):
        return "NET"
    return None


def classify_fix_change(change: str) -> str | None:
    """Code implied by a `fix_applied` change text (used when the error tail was inconclusive)."""
    if "required by" in change:
        return "PIN"
    if re.search(r"wheels|no compatible distribution", change):
        return "ABI"
    if "import failed on this Python" in change or re.search(r"cannot import name", change):
        return "API"
    if "No module named" in change:
        return "MISS"
    if re.search(r"Descriptors cannot|predates", change):
        return "API"
    return None


def classify_import_failure(entry: str) -> str:
    m = _NO_MODULE_RE.search(entry)
    if m:
        return "MISS"
    if _HW_RE.search(entry):
        return "HW"
    if _API_RE.search(entry):
        return "API"
    return "OTHER"


def _import_detail(entry: str) -> str:
    m = _CANNOT_IMPORT_RE.search(entry)
    if m:
        root = m.group(2).split(".")[0]
        where = "stdlib" if root in sys.stdlib_module_names else "library"
        return f"removed name {m.group(1)!r} from {where} module {m.group(2)!r}"
    if "Descriptors cannot not be created directly" in entry:
        return "protobuf generated code incompatible with protobuf >= 4"
    return ""


def classify_run_output(text: str, local_roots: set[str]) -> tuple[str, str]:
    """(code, detail) for a failed smoke/experiment run from its output."""
    if _HW_RE.search(text):
        return "HW", ""
    if _DATA_RE.search(text):
        return "DATA", ""
    if _NET_RE.search(text):
        return "NET", ""
    m = _NO_MODULE_RE.search(text)
    if m:
        root = m.group(1).split(".")[0]
        if root in local_roots:
            return "INFRA", f"repository package {root!r} not on PYTHONPATH"
        return "MISS", ""
    if _CANNOT_IMPORT_RE.search(text) or re.search(r"AttributeError: module '", text):
        return "API", _import_detail(text)
    if _TRACEBACK_RE.search(text):
        return "CODE", ""
    return "OTHER", ""


# --- main ---------------------------------------------------------------------------------


def classify(records: list[dict[str, Any]]) -> Classification:
    """Classify one trace."""
    issues: list[Issue] = []
    roots = _local_roots(records)
    run_id: str | None = None
    finished = False
    failed_stage: str | None = None
    pending: Issue | None = None  # неклассифицированная ошибка сборки ждёт fix_applied
    run_lines: list[str] = []

    def add(
        code: str, i: int, rec: dict[str, Any], blocking: bool, ev: str, detail: str = ""
    ) -> Issue:
        issue = Issue(code, i, rec.get("agent"), str(rec.get("event")), blocking, ev, detail)
        issues.append(issue)
        return issue

    for i, rec in enumerate(records):
        run_id = run_id or rec.get("run_id")
        event = rec.get("event")
        d = data_of(rec)

        if event == "python_resolved":
            note = d.get("note")
            if isinstance(note, str) and "wheel" in note:
                add("ABI", i, rec, False, evidence_line(note))
        elif event == "requirements_inferred":
            reqs = ", ".join(str(r) for r in d.get("requirements") or [])
            add("MISS", i, rec, False, f"requirements inferred from {d.get('source')}: {reqs}")
        elif event == "attempt_failed":
            error = str(d.get("error") or "")
            code = classify_build_error(error)
            pat = {"ABI": _ABI_RE, "PIN": _PIN_RE, "TOOL": _TOOL_RE, "NET": _NET_RE}.get(code or "")
            detail = ""
            if code == "INFRA":
                timeout = _BUILD_TIMEOUT_RE.search(error)
                detail = "docker build timeout" if timeout else "base image pull failed (network)"
            issue = add(code or "OTHER", i, rec, True, evidence_line(error, pat), detail)
            pending = issue if code is None else None
        elif event == "fix_applied":
            changes = [c for c in d.get("changes") or [] if isinstance(c, str)]
            if pending is not None:
                implied = [c for c in (classify_fix_change(ch) for ch in changes) if c]
                if implied:
                    pending.code = implied[0]
                    pending.detail = "inferred from fix: " + redact_text(changes[0])[:160]
            pending = None
        elif event == "imports_checked" and d.get("ok") is False:
            pending = None
            for entry in d.get("failed") or []:
                if not isinstance(entry, str):
                    continue
                code = classify_import_failure(entry)
                add(code, i, rec, True, evidence_line(entry), _import_detail(entry))
        elif event == "experiment_log":
            run_lines.extend(str(x) for x in d.get("lines") or [])
            del run_lines[:-200]
        elif event in ("smoke_finished", "experiment_finished"):
            ok = d.get("ok") if event == "smoke_finished" else d.get("exit_code") == 0
            timed_out = bool(d.get("timed_out"))
            if not ok and not (event == "experiment_finished" and timed_out):
                text = "\n".join([*run_lines, str(d.get("stdout_tail") or "")])
                code, detail = classify_run_output(text, roots)
                pat = {"HW": _HW_RE, "DATA": _DATA_RE, "NET": _NET_RE}.get(code, _TRACEBACK_RE)
                # упавший повтор после полного прогона не блокирует результат (контракт v2.4)
                repeat = d.get("repeat") if event == "experiment_finished" else 0
                blocks = not (isinstance(repeat, int) and repeat > 0)
                add(code, i, rec, blocks, evidence_line(text, pat), detail)
        elif event == "stage_failed":
            failed_stage = rec.get("agent")
            error = str(d.get("error") or "")
            if "Docker is not available" in error:
                add("INFRA", i, rec, True, evidence_line(error), "docker unavailable")
            elif "NotImplementedError" in error:
                add("INFRA", i, rec, True, evidence_line(error), "stage not implemented yet")
            elif not any(x.blocking for x in issues):
                # причина не видна по событиям — оставляем видимой как OTHER
                add("OTHER", i, rec, True, evidence_line(error))
        elif event == "run_finished":
            finished = True
            failed_stage = d.get("failed_stage") or failed_stage

    blocking = [x for x in issues if x.blocking]
    codes = sorted({x.code for x in issues}, key=CODES.index) or ["NONE"]
    first = blocking[0].code if blocking else None
    terminal = blocking[-1].code if (blocking and failed_stage) else None
    return Classification(run_id, codes, first, terminal, finished, issues)


def classify_file(path: Path) -> Classification:
    return classify(load_trace(path))


def count_codes(items: Iterable[Classification]) -> dict[str, int]:
    """Number of runs where each code occurs at least once."""
    counts = dict.fromkeys(CODES, 0)
    for c in items:
        for code in c.codes:
            counts[code] += 1
    return {k: v for k, v in counts.items() if v}
