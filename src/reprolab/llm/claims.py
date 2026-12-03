"""ClaimExtractor: arXiv LaTeX source -> tables/result sentences -> LLM -> verified claims.

Only excerpts (tables with captions, sentences with numbers) are sent to the API. Every value
the model returns must literally appear in the referenced table (or, for "Text" claims, in the
excerpt); otherwise the claim is dropped as a possible hallucination (ADR-0003: numbers are
compared by code, the LLM only extracts).
"""

import io
import re
import tarfile
import urllib.request
import zlib
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel, Field, ValidationError, field_validator

from reprolab.llm.client import LLMClient, LLMError, clip, strip_control
from reprolab.llm.prompts import CLAIMS_SYSTEM, CLAIMS_TOOL
from reprolab.state import ClaimInput
from reprolab.tracing import Tracer

EPRINT_URL = "https://arxiv.org/e-print/{id}"
FETCH_TIMEOUT_S = 30.0
MAX_DOWNLOAD_BYTES = 20_000_000
MAX_UNPACKED_BYTES = 60_000_000
MAX_TAR_MEMBERS = 5000
MAX_MEMBER_BYTES = 3_000_000
MAX_TEXT_CHARS = 2_000_000
MAX_TABLES = 15
MAX_TABLE_CHARS = 4000
MAX_SENTENCES = 40
MAX_SENTENCE_CHARS = 400
MAX_EXCERPT_CHARS = 40_000
MAX_CLAIMS = 20
DEFAULT_TOLERANCE = 0.5

ARXIV_ID_RE = re.compile(r"^(?:\d{4}\.\d{4,5}|[a-z][a-z.-]*(?:\.[A-Z]{2})?/\d{7})(?:v\d+)?$")
_COMMENT_RE = re.compile(r"(?<!\\)%.*")
_TABLE_ENV_RE = re.compile(r"\\begin\{(table\*?)\}(.*?)\\end\{\1\}", re.DOTALL)
_TABULAR_RE = re.compile(r"\\begin\{(tabular[x*]?)\}(.*?)\\end\{\1\}", re.DOTALL)
_SOURCE_TABLE_RE = re.compile(r"\btable\s*(\d+)\b", re.IGNORECASE)
_RESULT_WORDS_RE = re.compile(
    r"accura|\bacc\b|f1|bleu|rouge|auc|error|perplexit|\bmae\b|rmse|\bmap\b|top-?[15]|"
    r"outperform|achiev|improv|\\%|%|score",
    re.IGNORECASE,
)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z\\])")
_HAS_NUMBER_RE = re.compile(r"\d+\.\d+|\d+\s*\\?%")
_METRIC_KEY_RE = re.compile(r"[^a-z0-9]+")

Fetch = Callable[[str], bytes]


class UnsupportedSource(Exception):
    """The e-print is not LaTeX (PDF-only submission) or is malformed."""


# --------------------------------------------------------------------------- download/unpack


def fetch_eprint(arxiv_id: str) -> bytes:
    """Download the e-print (size-capped). Network errors propagate to the caller."""
    if not ARXIV_ID_RE.match(arxiv_id):
        raise ValueError("not a valid arXiv id")
    request = urllib.request.Request(
        EPRINT_URL.format(id=arxiv_id), headers={"User-Agent": "reprolab/0.1"}
    )
    with urllib.request.urlopen(request, timeout=FETCH_TIMEOUT_S) as response:  # noqa: S310
        length = response.headers.get("Content-Length")
        if length and length.isdigit() and int(length) > MAX_DOWNLOAD_BYTES:
            raise UnsupportedSource("e-print is larger than the 20 MB cap")
        data: bytes = response.read(MAX_DOWNLOAD_BYTES + 1)
    if len(data) > MAX_DOWNLOAD_BYTES:
        raise UnsupportedSource("e-print is larger than the 20 MB cap")
    return data


def _gunzip_capped(blob: bytes) -> bytes:
    # защита от gzip-бомбы: распаковываем не больше лимита
    decomp = zlib.decompressobj(16 + zlib.MAX_WBITS)
    try:
        out = decomp.decompress(blob, MAX_UNPACKED_BYTES + 1)
    except zlib.error:
        raise UnsupportedSource("corrupt gzip data") from None
    if len(out) > MAX_UNPACKED_BYTES:
        raise UnsupportedSource("unpacked e-print exceeds the size cap")
    return out


def _decode(data: bytes) -> str:
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return data.decode("latin-1")


def latex_from_eprint(blob: bytes) -> str:
    """Concatenated text of .tex/.bbl files, read in memory (nothing is written to disk)."""
    if blob[:4] == b"%PDF":
        raise UnsupportedSource("arXiv has only a PDF for this paper (no LaTeX source)")
    data = _gunzip_capped(blob) if blob[:2] == b"\x1f\x8b" else blob
    if data[:4] == b"%PDF":
        raise UnsupportedSource("arXiv has only a PDF for this paper (no LaTeX source)")
    try:
        archive = tarfile.open(fileobj=io.BytesIO(data), mode="r:")  # noqa: SIM115
    except tarfile.TarError:
        # одиночный .tex без архива
        return clip(_decode(data), MAX_TEXT_CHARS)
    parts: list[str] = []
    total = 0
    with archive:
        for n, member in enumerate(archive):
            if n >= MAX_TAR_MEMBERS:
                break
            # только обычные файлы: ни ссылок, ни устройств; пути не используются вовсе
            if not member.isreg() or member.size > MAX_MEMBER_BYTES:
                continue
            if not member.name.lower().endswith((".tex", ".bbl")):
                continue
            handle = archive.extractfile(member)
            if handle is None:
                continue
            text = _decode(handle.read(MAX_MEMBER_BYTES))
            parts.append(text)
            total += len(text)
            if total >= MAX_TEXT_CHARS:
                break
    if not parts:
        raise UnsupportedSource("no .tex files in the e-print")
    return clip("\n".join(parts), MAX_TEXT_CHARS)


# ---------------------------------------------------------------------------- LaTeX scanning


@dataclass(frozen=True)
class TableBlock:
    label: str  # "Table 3" or "Tabular 2 (unnumbered)"
    caption: str
    body: str

    @property
    def text(self) -> str:
        return f"{self.caption}\n{self.body}"


def strip_comments(tex: str) -> str:
    return _COMMENT_RE.sub("", tex)


def _caption(block: str) -> str:
    start = block.find("\\caption")
    if start < 0:
        return ""
    brace = block.find("{", start)
    if brace < 0:
        return ""
    depth, i = 0, brace
    while i < len(block):
        if block[i] == "{":
            depth += 1
        elif block[i] == "}":
            depth -= 1
            if depth == 0:
                return " ".join(block[brace + 1 : i].split())
        i += 1
    return ""


def find_tables(tex: str) -> list[TableBlock]:
    tex = strip_comments(tex)
    tables: list[TableBlock] = []
    covered: list[tuple[int, int]] = []
    for n, m in enumerate(_TABLE_ENV_RE.finditer(tex), start=1):
        block = m.group(2)
        body = "\n".join(t.group(2) for t in _TABULAR_RE.finditer(block)) or block
        tables.append(TableBlock(f"Table {n}", _caption(block), body.strip()))
        covered.append(m.span())
    loose = 0
    for t in _TABULAR_RE.finditer(tex):
        if any(a <= t.start() < b for a, b in covered):
            continue
        loose += 1
        tables.append(TableBlock(f"Tabular {loose} (unnumbered)", "", t.group(2).strip()))
    return tables


def find_result_sentences(tex: str) -> list[str]:
    tex = _TABULAR_RE.sub(" ", _TABLE_ENV_RE.sub(" ", strip_comments(tex)))
    body_start = tex.find("\\begin{document}")
    if body_start >= 0:
        tex = tex[body_start:]
    sentences: list[str] = []
    for raw in _SENTENCE_SPLIT_RE.split(tex):
        sentence = " ".join(raw.split())
        if len(sentence) < 20 or not _HAS_NUMBER_RE.search(sentence):
            continue
        if _RESULT_WORDS_RE.search(sentence):
            sentences.append(clip(sentence, MAX_SENTENCE_CHARS))
        if len(sentences) >= MAX_SENTENCES:
            break
    return sentences


def build_excerpt(tables: list[TableBlock], sentences: list[str]) -> str:
    chunks = ["## Tables"]
    for t in tables[:MAX_TABLES]:
        caption = t.caption or "(none)"
        chunks.append(f"[{t.label}] caption: {caption}\n{clip(t.body, MAX_TABLE_CHARS)}")
    chunks.append("## Result sentences")
    chunks.extend(f"- {s}" for s in sentences)
    return clip("\n\n".join(chunks), MAX_EXCERPT_CHARS)


# ------------------------------------------------------------------------- anti-hallucination


def _number_forms(value: float) -> set[str]:
    forms = {repr(abs(value)), f"{abs(value):g}"}
    if float(value).is_integer():
        forms.add(str(int(abs(value))))
    for form in list(forms):
        if form.startswith("0."):
            forms.add(form[1:])  # ".815"
    return {f for f in forms if "e" not in f}


def value_in_text(value: float, text: str) -> bool:
    """True if the number is literally printed in `text` (not as part of a longer number)."""
    for form in _number_forms(value):
        if re.search(rf"(?<![\d.]){re.escape(form)}(?!\.?\d)", text):
            return True
    return False


# ----------------------------------------------------------------------------- LLM extraction


class ExtractedClaim(BaseModel):
    description: str = Field(min_length=1, max_length=300)
    metric: str = Field(min_length=1, max_length=100)
    value: float = Field(allow_inf_nan=False)
    unit: str | None = Field(default=None, max_length=20)
    source: str = Field(default="", max_length=60)
    dataset: str | None = Field(default=None, max_length=100)
    setting: str | None = Field(default=None, max_length=100)

    @field_validator("description", "metric", "unit", "source", "dataset", "setting")
    @classmethod
    def _clean(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return " ".join(strip_control(value).split()) or None


@dataclass
class ClaimExtraction:
    claims: list[dict[str, Any]] = field(default_factory=list)
    kept: int = 0
    dropped: int = 0
    dropped_reasons: list[str] = field(default_factory=list)
    tables: int = 0
    note: str | None = None


def metric_key(metric: str) -> str:
    key = _METRIC_KEY_RE.sub("_", metric.lower()).strip("_")
    return key[:100] or "metric"


class ClaimExtractor:
    agent = "paper_parser"

    def __init__(
        self,
        client: LLMClient,
        *,
        fetch: Fetch | None = None,
        default_tolerance: float = DEFAULT_TOLERANCE,
    ) -> None:
        self.client = client
        # None — скачивание с arXiv; в тестах подменяется
        self.fetch = fetch or fetch_eprint
        self.default_tolerance = default_tolerance

    def extract(self, arxiv_id: str, tracer: Tracer | None = None) -> ClaimExtraction:
        """Never raises: failures become `note` and an empty claim list."""
        tracer = tracer or self.client.tracer
        result = self._extract(arxiv_id, tracer)
        if tracer is not None:
            tracer.emit(
                self.agent,
                "claims_extracted",
                arxiv_id=arxiv_id,
                kept=result.kept,
                dropped=result.dropped,
                dropped_reasons=result.dropped_reasons[:20],
                tables=result.tables,
                note=result.note,
            )
        return result

    def _extract(self, arxiv_id: str, tracer: Tracer | None) -> ClaimExtraction:
        if not ARXIV_ID_RE.match(arxiv_id):
            return ClaimExtraction(note="not a valid arXiv id")
        try:
            tex = latex_from_eprint(self.fetch(arxiv_id))
        except UnsupportedSource as exc:
            return ClaimExtraction(note=str(exc))
        except Exception as exc:  # сеть/архив: только заметка, прогон продолжается
            return ClaimExtraction(note=f"e-print download failed: {type(exc).__name__}")
        return self.extract_from_latex(tex, tracer)

    def extract_from_latex(self, tex: str, tracer: Tracer | None = None) -> ClaimExtraction:
        tables = find_tables(tex)
        sentences = find_result_sentences(tex)
        if not tables and not sentences:
            return ClaimExtraction(note="no tables or result sentences found in the LaTeX source")
        sent = tables[:MAX_TABLES]
        excerpt = build_excerpt(sent, sentences)
        try:
            raw = self.client.call_tool(
                purpose="extract_claims",
                agent=self.agent,
                system=CLAIMS_SYSTEM,
                user=f"<paper>\n{excerpt}\n</paper>",
                tool=CLAIMS_TOOL,
                max_tokens=3000,
                tracer=tracer,
            )
        except LLMError as exc:
            return ClaimExtraction(tables=len(tables), note=str(exc))
        return self._verify(raw, sent, excerpt, len(tables))

    def _verify(
        self, raw: dict[str, Any], tables: list[TableBlock], excerpt: str, n_tables: int
    ) -> ClaimExtraction:
        result = ClaimExtraction(tables=n_tables)
        items = raw.get("claims")
        if not isinstance(items, list):
            result.note = "LLM output has no claims list"
            return result
        by_number = {t.label.lower(): t for t in tables}
        seen: set[tuple[str, float, str]] = set()
        for item in items[:MAX_CLAIMS]:
            try:
                claim = ExtractedClaim.model_validate(item)
            except ValidationError:
                result.dropped += 1
                result.dropped_reasons.append("invalid shape")
                continue
            source = claim.source or ""
            m = _SOURCE_TABLE_RE.search(source)
            table = by_number.get(f"table {m.group(1)}") if m else None
            haystack = table.text if table is not None else excerpt
            if not value_in_text(claim.value, haystack):
                result.dropped += 1
                where = table.label if table is not None else "excerpt"
                result.dropped_reasons.append(f"value {claim.value:g} not found in {where}")
                continue
            key = (metric_key(claim.metric), claim.value, claim.dataset or "")
            if key in seen:
                continue
            seen.add(key)
            details = ", ".join(x for x in (claim.dataset, claim.setting) if x)
            description = claim.description
            if details and details.lower() not in description.lower():
                description = f"{description} ({details})"
            data = {
                "id": f"c{len(result.claims) + 1}",
                "description": description[:300],
                "metric": metric_key(claim.metric),
                "value": claim.value,
                "tolerance": self.default_tolerance,
                "unit": claim.unit,
                "pattern": None,
                "scale": 1.0,
            }
            try:
                ClaimInput.model_validate(data)
            except ValidationError:
                result.dropped += 1
                result.dropped_reasons.append("not a valid ClaimInput")
                continue
            data["source"] = table.label if table is not None else (source or "Text")
            result.claims.append(data)
        result.kept = len(result.claims)
        return result


__all__ = [
    "ClaimExtraction",
    "ClaimExtractor",
    "TableBlock",
    "UnsupportedSource",
    "build_excerpt",
    "fetch_eprint",
    "find_result_sentences",
    "find_tables",
    "latex_from_eprint",
    "value_in_text",
]
