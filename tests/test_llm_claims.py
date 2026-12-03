import gzip
import io
import os
import tarfile
from typing import Any

import pytest

import reprolab.llm.claims as claims_mod
from reprolab.llm.claims import (
    ClaimExtractor,
    UnsupportedSource,
    find_result_sentences,
    find_tables,
    latex_from_eprint,
    value_in_text,
)
from reprolab.llm.client import LLMClient, LLMResponse, ScriptedTransport, TransportError
from reprolab.state import ClaimInput
from reprolab.tracing import Tracer

TEX = r"""
\documentclass{article}
\begin{document}
\section{Results}
Our model SGC achieves 81.0\% accuracy on Cora while being much faster than GCN.
% commented out: we once reached 99.9 on Citeseer
\begin{table}[t]
\caption{Test accuracy (\%) on citation networks.}
\begin{tabular}{lccc}
Model & Cora & Citeseer & Pubmed \\
GCN & 81.4 $\pm$ 0.4 & 70.3 & 79.0 \\
SGC & {\bf 81.0} $\pm$ 0.0 & 71.9 $\pm$ 0.1 & 78.9 $\pm$ 0.0 \\
\end{tabular}
\end{table}
\begin{table}
\caption{Training time (seconds).}
\begin{tabular}{lc}
SGC & 0.81 \\
\end{tabular}
\end{table}
\end{document}
"""


def make_tarball(files: dict[str, bytes], *, symlink: bool = False) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for name, data in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
        if symlink:
            link = tarfile.TarInfo("evil.tex")
            link.type = tarfile.SYMTYPE
            link.linkname = "/etc/passwd"
            tar.addfile(link)
    return buf.getvalue()


def claim(value: float, source: str = "Table 1", **extra: Any) -> dict[str, Any]:
    return {
        "description": "SGC test accuracy",
        "metric": "Test Accuracy",
        "value": value,
        "unit": "%",
        "source": source,
        **extra,
    }


def extractor(*items: dict[str, Any], blob: bytes | None = None) -> tuple[ClaimExtractor, Any]:
    transport = ScriptedTransport(
        [LLMResponse(tool_input={"claims": list(items)}, input_tokens=900, output_tokens=120)]
    )
    data = blob if blob is not None else make_tarball({"main.tex": TEX.encode()})
    return ClaimExtractor(LLMClient(transport), fetch=lambda _id: data), transport


def test_value_in_text_is_literal_and_bounded() -> None:
    assert value_in_text(81.0, r"{\bf 81.0} $\pm$ 0.0")
    assert value_in_text(81.0, "accuracy 81 on Cora")
    assert value_in_text(0.815, "F1 of .815")
    assert not value_in_text(81.0, "81.5")
    assert not value_in_text(81.0, "181.0")
    assert not value_in_text(81.0, "81.05")
    assert not value_in_text(0.81, "81.0")  # единицы не конвертируем


def test_tables_and_sentences_found_comments_ignored() -> None:
    tables = find_tables(TEX)
    assert [t.label for t in tables] == ["Table 1", "Table 2"]
    assert "citation networks" in tables[0].caption
    assert "81.0" in tables[0].body
    sentences = find_result_sentences(TEX)
    assert any("81.0" in s for s in sentences)
    assert not any("99.9" in s for s in sentences)


def test_eprint_unpacked_in_memory_only_tex() -> None:
    blob = make_tarball(
        {"main.tex": b"hello tex", "refs.bbl": b"bib", "code.py": b"SECRET_CODE"},
        symlink=True,
    )
    text = latex_from_eprint(blob)
    assert "hello tex" in text and "bib" in text
    assert "SECRET_CODE" not in text
    assert "root:" not in text
    assert latex_from_eprint(gzip.compress(b"single tex file")) == "single tex file"
    with pytest.raises(UnsupportedSource, match="PDF"):
        latex_from_eprint(b"%PDF-1.5 ...")


def test_gzip_bomb_capped(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(claims_mod, "MAX_UNPACKED_BYTES", 1000)
    with pytest.raises(UnsupportedSource, match="cap"):
        latex_from_eprint(gzip.compress(b"0" * 100_000))


def test_hallucinated_values_dropped_and_counted() -> None:
    ext, transport = extractor(
        claim(81.0, dataset="Cora"),
        claim(71.9, dataset="Citeseer"),
        claim(99.9, dataset="Citeseer"),  # только в комментарии -> выдумка
        claim(0.81, source="Table 1", dataset="Cora"),  # число есть, но в другой таблице
        claim(81.0, source="Text", description="SGC on Cora (text)"),
        {"description": "broken", "value": "n/a"},
    )
    tracer = Tracer("r")
    result = ext.extract("1902.07153", tracer)
    assert result.kept == 3
    assert result.dropped == 3
    values = [c["value"] for c in result.claims]
    assert values == [81.0, 71.9, 81.0]
    first = result.claims[0]
    assert first["metric"] == "test_accuracy"
    assert first["source"] == "Table 1"
    assert first["pattern"] is None
    assert "Cora" in first["description"]
    for c in result.claims:
        ClaimInput.model_validate(c)
    events = {e["event"]: e["data"] for e in tracer.events}
    assert events["claims_extracted"]["kept"] == 3
    assert events["claims_extracted"]["dropped"] == 3
    assert events["llm_call"]["purpose"] == "extract_claims"
    # в API ушли только выдержки: таблицы и предложения, без закомментированного текста
    sent = transport.requests[0].user
    assert "[Table 1]" in sent and "99.9" not in sent


def test_failures_become_notes_not_exceptions() -> None:
    ext, _ = extractor(blob=b"%PDF-1.4")
    tracer = Tracer("r")
    result = ext.extract("1902.07153", tracer)
    assert result.claims == [] and "PDF" in (result.note or "")
    assert tracer.events[-1]["event"] == "claims_extracted"

    assert "valid" in (ext.extract("../../etc/passwd").note or "")

    def broken(_id: str) -> bytes:
        raise OSError("network down")

    ext = ClaimExtractor(LLMClient(ScriptedTransport([])), fetch=broken)
    assert "download failed" in (ext.extract("1902.07153").note or "")

    transport = ScriptedTransport([TransportError(400)])
    data = make_tarball({"main.tex": TEX.encode()})
    ext = ClaimExtractor(LLMClient(transport), fetch=lambda _id: data)
    assert "failed" in (ext.extract("1902.07153").note or "")


@pytest.mark.skipif(
    not (os.environ.get("ANTHROPIC_API_KEY") and os.environ.get("REPROLAB_LLM_LIVE") == "1"),
    reason="live smoke test: set ANTHROPIC_API_KEY and REPROLAB_LLM_LIVE=1",
)
def test_live_sgc_claims() -> None:  # pragma: no cover - сеть и платный API
    from reprolab.llm import build_llm_components

    tracer = Tracer("live")
    llm = build_llm_components(tracer, dotenv_path=None)
    assert llm is not None
    result = llm.claims.extract("1902.07153", tracer)
    usage = [e["data"] for e in tracer.events if e["event"] == "llm_call"]
    print("LIVE usage:", usage, "kept", result.kept, "dropped", result.dropped)
    assert any(abs(c["value"] - 81.0) < 1e-9 for c in result.claims)
