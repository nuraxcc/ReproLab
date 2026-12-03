"""Paper Parser (no LLM yet): title from arXiv, claims from the user or the benchmark list.

Claim sources, in order (contract v2):
1. `RunInput.claims` -> source "user";
2. the `benchmarks/reprolab-mini.yaml` entry whose `repo` matches the repository URL
   -> source "benchmark";
3. nothing -> source "none": the run continues, but L5 cannot be reached.

The benchmark file is read with a tiny YAML-subset parser (no pyyaml dependency) that knows
the structure of `selected:` entries, including flow mappings/lists such as
`{id: x, value: 81.0, pattern: "Acc: ([0-9.]+)"}` and `["python", "train.py"]`.
"""

import math
import re
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

from reprolab.resources import data_path
from reprolab.schemas import Claim, PaperSpec
from reprolab.security import redact_url
from reprolab.state import RunState, check_command, check_workdir
from reprolab.tracing import Tracer

if TYPE_CHECKING:  # reprolab.llm импортирует reprolab.agents — без цикла на рантайме
    from reprolab.llm import LLMComponents

DEFAULT_TOLERANCE = 0.5
ARXIV_API = "https://export.arxiv.org/api/query?id_list={id}"
ARXIV_TIMEOUT_S = 10.0
# новый формат (1902.07153v2) и старый (cs.LG/0601001)
_ARXIV_ID_RE = re.compile(r"^(\d{4}\.\d{4,5}|[a-z-]+(\.[A-Z]{2})?/\d{7})(v\d+)?$")
_ATOM = "{http://www.w3.org/2005/Atom}"

TitleFetcher = Callable[[str], str | None]


# --- benchmark file ---------------------------------------------------------------------------


def default_benchmarks_path() -> Path:
    return data_path("benchmarks", "reprolab-mini.yaml")


def normalize_repo_url(url: str) -> str:
    """`https://user@GitHub.com/A/B.git/` -> `github.com/a/b` (for matching only)."""
    text = redact_url(url.strip())
    parsed = urllib.parse.urlsplit(text if "://" in text else f"https://{text}")
    host = (parsed.hostname or "").lower().removeprefix("www.")
    path = parsed.path.strip("/").lower().removesuffix(".git").strip("/")
    return f"{host}/{path}" if path else host


class _Flow:
    """Recursive parser for one YAML flow value: `{...}`, `[...]`, quoted or plain scalar."""

    def __init__(self, text: str) -> None:
        self.text = text
        self.pos = 0

    def parse(self) -> Any:
        value = self._value(stop=",}]")
        self._skip_ws()
        if self.pos != len(self.text):
            raise ValueError(f"unexpected trailing text: {self.text[self.pos :]!r}")
        return value

    def _skip_ws(self) -> None:
        while self.pos < len(self.text) and self.text[self.pos] in " \t":
            self.pos += 1

    def _value(self, stop: str) -> Any:
        self._skip_ws()
        if self.pos >= len(self.text):
            return None
        ch = self.text[self.pos]
        if ch == "{":
            return self._mapping()
        if ch == "[":
            return self._sequence()
        if ch in "\"'":
            return self._quoted(ch)
        return self._plain(stop)

    def _mapping(self) -> dict[str, Any]:
        self.pos += 1
        result: dict[str, Any] = {}
        while True:
            self._skip_ws()
            if self._eat("}"):
                return result
            key = self._plain(":")
            if not self._eat(":"):
                raise ValueError(f"expected ':' after key {key!r}")
            result[str(key)] = self._value(stop=",}")
            self._skip_ws()
            if self._eat("}"):
                return result
            if not self._eat(","):
                raise ValueError("expected ',' or '}' in mapping")

    def _sequence(self) -> list[Any]:
        self.pos += 1
        result: list[Any] = []
        while True:
            self._skip_ws()
            if self._eat("]"):
                return result
            result.append(self._value(stop=",]"))
            self._skip_ws()
            if self._eat("]"):
                return result
            if not self._eat(","):
                raise ValueError("expected ',' or ']' in sequence")

    def _quoted(self, quote: str) -> str:
        self.pos += 1
        out: list[str] = []
        while self.pos < len(self.text):
            ch = self.text[self.pos]
            self.pos += 1
            if quote == '"' and ch == "\\" and self.pos < len(self.text):
                out.append(self.text[self.pos])
                self.pos += 1
            elif ch == quote:
                if quote == "'" and self.text[self.pos : self.pos + 1] == "'":
                    out.append("'")
                    self.pos += 1
                    continue
                return "".join(out)
            else:
                out.append(ch)
        raise ValueError("unterminated quoted string")

    def _plain(self, stop: str) -> Any:
        start = self.pos
        while self.pos < len(self.text) and self.text[self.pos] not in stop:
            self.pos += 1
        return _plain_scalar(self.text[start : self.pos].strip())

    def _eat(self, ch: str) -> bool:
        if self.text[self.pos : self.pos + 1] == ch:
            self.pos += 1
            return True
        return False


def _plain_scalar(text: str) -> Any:
    if text in ("", "~", "null"):
        return None
    if text in ("true", "false"):
        return text == "true"
    for cast in (int, float):
        try:
            return cast(text)
        except ValueError:
            pass
    return text


def _strip_comment(value: str) -> str:
    # комментарий — ` #` вне кавычек
    quote: str | None = None
    for i, ch in enumerate(value):
        if quote:
            if ch == quote:
                quote = None
        elif ch in "\"'":
            quote = ch
        elif ch == "#" and (i == 0 or value[i - 1] in " \t"):
            return value[:i].rstrip()
    return value.rstrip()


def parse_flow(text: str) -> Any:
    return _Flow(_strip_comment(text.strip())).parse()


def parse_benchmark_entries(text: str) -> list[dict[str, Any]]:
    """Entries of the `selected:` list with all scalar/flow keys and block lists (claims)."""
    entries: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None
    block_key: str | None = None
    in_selected = False
    for raw in text.splitlines():
        line = raw.rstrip()
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        indent = len(line) - len(line.lstrip())
        if indent == 0:
            in_selected = stripped.startswith("selected:")
            current, block_key = None, None
            continue
        if not in_selected:
            continue
        if indent <= 2 and stripped.startswith("- "):
            current, block_key = {}, None
            entries.append(current)
            stripped, indent = stripped[2:].strip(), indent + 2
        if current is None:
            continue
        if indent > 4 and block_key is not None and stripped.startswith("- "):
            current[block_key].append(parse_flow(stripped[2:]))
            continue
        if indent != 4:
            continue
        key, sep, value = stripped.partition(":")
        if not sep:
            continue
        value = _strip_comment(value).strip()
        if value:
            current[key.strip()] = parse_flow(value)
            block_key = None
        else:
            block_key = key.strip()
            current[block_key] = []
    return entries


def find_benchmark_entry(repo_url: str, path: Path | None = None) -> dict[str, Any] | None:
    """Benchmark entry for this repository, or None (missing/unreadable file is not an error)."""
    try:
        text = (path or default_benchmarks_path()).read_text(encoding="utf-8")
        entries = parse_benchmark_entries(text)
    except (OSError, ValueError):
        return None
    wanted = normalize_repo_url(repo_url)
    for entry in entries:
        repo = entry.get("repo")
        if isinstance(repo, str) and normalize_repo_url(repo) == wanted:
            return entry
    return None


# --- arXiv ------------------------------------------------------------------------------------


def arxiv_fetch_title(arxiv_id: str) -> str | None:
    """Title from the arXiv API; None if the id is unknown. Network errors propagate."""
    url = ARXIV_API.format(id=urllib.parse.quote(arxiv_id, safe="./"))
    request = urllib.request.Request(url, headers={"User-Agent": "reprolab"})
    with urllib.request.urlopen(request, timeout=ARXIV_TIMEOUT_S) as response:
        body = response.read(1_000_000)
    root = ET.fromstring(body)
    for entry in root.findall(f"{_ATOM}entry"):
        entry_id = entry.findtext(f"{_ATOM}id") or ""
        title = entry.findtext(f"{_ATOM}title")
        # неизвестный id: arXiv отдаёт entry с id .../api/errors
        if "api/errors" in entry_id or not title:
            continue
        return " ".join(title.split())
    return None


# --- agent ------------------------------------------------------------------------------------


class PaperParser:
    name = "paper_parser"

    def __init__(
        self,
        *,
        benchmarks_path: Path | None = None,
        fetch_title: TitleFetcher | None = None,
        default_tolerance: float = DEFAULT_TOLERANCE,
        llm: "LLMComponents | None" = None,
    ) -> None:
        self.benchmarks_path = benchmarks_path
        # необязательный LLM-слой (v2.2): claims из статьи, если нет ни user, ни benchmark
        self.llm = llm
        # None — сетевой запрос к arXiv; в тестах подменяется
        self.fetch_title = fetch_title
        self.default_tolerance = default_tolerance

    def run(self, state: RunState, tracer: Tracer) -> RunState:
        if self.llm is not None:
            self.llm.bind(tracer)
        inp = state.input
        entry = find_benchmark_entry(inp.repo_url, self.benchmarks_path)
        title = self._title(inp.arxiv_id, entry, tracer)

        user_claims = list(inp.claims)
        if user_claims:
            source = "user"
            raw = [_claim_dict(c) for c in user_claims]
        elif entry is not None and entry.get("claims"):
            source = "benchmark"
            raw = [c for c in entry["claims"] if isinstance(c, dict)]
        else:
            source, raw = "none", []
            if self.llm is not None and inp.arxiv_id:
                extraction = self.llm.claims.extract(inp.arxiv_id, tracer)  # не бросает
                if extraction.claims:
                    source, raw = "llm", list(extraction.claims)

        claims = [self._claim(c, i) for i, c in enumerate(raw, start=1)]
        tracer.emit(
            self.name,
            "claims_loaded",
            source=source,
            benchmark_id=entry.get("id") if entry else None,
            claims=[_claim_input_dict(c) for c in claims],
        )
        paper = PaperSpec(
            title=title or _repo_name(inp.repo_url),
            arxiv_id=inp.arxiv_id,
            claims=claims,
        )
        return state.model_copy(update={"paper": paper})

    def _title(self, arxiv_id: str | None, entry: dict[str, Any] | None, tracer: Tracer) -> str:
        fallback = _benchmark_title(entry)
        if not arxiv_id:
            tracer.emit(
                self.name, "paper_fetched", arxiv_id=None, title=fallback, note="no arXiv id"
            )
            return fallback or ""
        if not _ARXIV_ID_RE.match(arxiv_id):
            tracer.emit(
                self.name,
                "paper_fetched",
                arxiv_id=arxiv_id,
                title=fallback,
                note="not a valid arXiv id, not fetched",
            )
            return fallback or ""
        fetch = self.fetch_title or arxiv_fetch_title
        try:
            title = fetch(arxiv_id)
        except Exception as exc:  # заголовок необязателен: сбой сети — только заметка
            tracer.emit(
                self.name,
                "paper_fetched",
                arxiv_id=arxiv_id,
                title=fallback,
                note=f"arXiv request failed: {type(exc).__name__}: {exc}",
            )
            return fallback or ""
        note = None if title else "arXiv returned no entry for this id"
        tracer.emit(
            self.name, "paper_fetched", arxiv_id=arxiv_id, title=title or fallback, note=note
        )
        return title or fallback or ""

    def _claim(self, raw: dict[str, Any], index: int) -> Claim:
        tolerance = raw.get("tolerance")
        scale = raw.get("scale")
        metric = raw.get("metric")
        claim_id = str(raw.get("id") or f"c{index}")
        return Claim(
            id=claim_id,
            description=str(raw.get("description") or _describe(claim_id, raw)),
            metric=str(metric) if metric is not None else None,
            value=_float_or_none(raw.get("value")),
            unit=_str_or_none(raw.get("unit")),
            source=_str_or_none(raw.get("source")),
            tolerance=float(tolerance) if tolerance is not None else self.default_tolerance,
            pattern=_str_or_none(raw.get("pattern")),
            scale=float(scale) if scale is not None else 1.0,
            command=_command_or_none(raw.get("command")),
            std=_nonneg_or_none(raw.get("std")),
            workdir=_workdir_or_none(raw.get("workdir")),
        )


def _nonneg_or_none(value: Any) -> float | None:
    number = _float_or_none(value)
    return number if number is not None and number >= 0 and math.isfinite(number) else None


def _command_or_none(value: Any) -> list[str] | None:
    if not isinstance(value, list) or not value or not all(isinstance(a, str) for a in value):
        return None
    try:
        return check_command(value)
    except ValueError:
        return None


def _workdir_or_none(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    try:
        return check_workdir(value)
    except ValueError:
        return None


def _claim_dict(claim: Any) -> dict[str, Any]:
    if hasattr(claim, "model_dump"):
        dumped: dict[str, Any] = claim.model_dump()
        return dumped
    return dict(claim)


def _claim_input_dict(claim: Claim) -> dict[str, Any]:
    """Claim in the ClaimInput shape used by the `claims_loaded` event."""
    return {
        "id": claim.id,
        "description": claim.description,
        "metric": claim.metric,
        "value": claim.value,
        "tolerance": claim.tolerance,
        "unit": claim.unit,
        "pattern": claim.pattern,
        "scale": claim.scale,
        "std": claim.std,
        "command": claim.command,
        "workdir": claim.workdir,
    }


def _describe(claim_id: str, raw: dict[str, Any]) -> str:
    parts = [str(raw.get("metric") or claim_id)]
    if raw.get("source"):
        parts.append(f"({raw['source']})")
    return " ".join(parts)


def _benchmark_title(entry: dict[str, Any] | None) -> str | None:
    paper = entry.get("paper") if entry else None
    title = paper.get("title") if isinstance(paper, dict) else None
    return str(title) if title else None


def _repo_name(url: str) -> str:
    return normalize_repo_url(url).rsplit("/", 1)[-1] or "unknown paper"


def _float_or_none(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _str_or_none(value: Any) -> str | None:
    return None if value is None else str(value)
