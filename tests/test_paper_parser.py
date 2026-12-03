from pathlib import Path

import pytest

from reprolab.agents.paper_parser import (
    PaperParser,
    find_benchmark_entry,
    normalize_repo_url,
    parse_benchmark_entries,
    parse_flow,
)
from reprolab.state import ClaimInput, RunInput, RunState
from reprolab.tracing import Tracer

BENCH = """\
version: 0
hardware: {gpu: "GTX 1650", vram_gb: 4}
selected:
  - id: sgc
    repo: https://github.com/Tiiiger/SGC
    paper: {title: "Simplifying Graph Convolutional Networks", arxiv: "1902.07153"}
    command: ["python", "citation.py", "--dataset", "cora"]  # comment
    workdir: "."
    claims:
      - {id: sgc_cora, metric: test_accuracy, value: 81.0, pattern: "Acc: ([0-9.]+)", scale: 100}
      - {id: sgc_pubmed, metric: test_accuracy, value: 78.9, tolerance: 1.0}
reserve:
  - {id: x, repo: https://github.com/a/b}
"""


@pytest.fixture
def bench(tmp_path: Path) -> Path:
    path = tmp_path / "bench.yaml"
    path.write_text(BENCH, encoding="utf-8")
    return path


def _events(tracer: Tracer, name: str) -> list[dict[str, object]]:
    return [e["data"] for e in tracer.events if e["event"] == name]


def test_parse_flow_handles_quotes_lists_and_numbers() -> None:
    assert parse_flow('{a: "x, y: }", b: [1, 2.5, "q"], c: plain text, d: true}') == {
        "a": "x, y: }",
        "b": [1, 2.5, "q"],
        "c": "plain text",
        "d": True,
    }
    assert parse_flow(r'"a\"b\\c"') == 'a"b\\c'


def test_parse_benchmark_entries(bench: Path) -> None:
    entries = parse_benchmark_entries(bench.read_text(encoding="utf-8"))
    assert [e["id"] for e in entries] == ["sgc"]
    sgc = entries[0]
    assert sgc["command"] == ["python", "citation.py", "--dataset", "cora"]
    assert sgc["paper"]["arxiv"] == "1902.07153"
    assert sgc["claims"][0]["pattern"] == "Acc: ([0-9.]+)"
    assert sgc["claims"][0]["scale"] == 100


def test_real_benchmark_file_parses() -> None:
    entry = find_benchmark_entry("https://github.com/Tiiiger/SGC")
    assert entry is not None and entry["id"] == "sgc"
    assert entry["claims"][0]["pattern"]


@pytest.mark.parametrize(
    "url",
    [
        "https://github.com/tiiiger/sgc.git",
        "https://www.GitHub.com/Tiiiger/SGC/",
        "https://user:token@github.com/Tiiiger/SGC",
        "github.com/Tiiiger/SGC",
    ],
)
def test_normalize_repo_url(url: str) -> None:
    assert normalize_repo_url(url) == "github.com/tiiiger/sgc"


def test_claims_from_benchmark(bench: Path) -> None:
    tracer = Tracer("t")
    parser = PaperParser(benchmarks_path=bench, fetch_title=lambda _id: "Real Title")
    state = RunState(
        input=RunInput(repo_url="https://github.com/Tiiiger/SGC.git", arxiv_id="1902.07153")
    )
    paper = parser.run(state, tracer).paper
    assert paper is not None and paper.title == "Real Title"
    cora, pubmed = paper.claims
    assert (cora.value, cora.tolerance, cora.pattern, cora.scale) == (
        81.0,
        0.5,
        "Acc: ([0-9.]+)",
        100,
    )
    assert (pubmed.tolerance, pubmed.pattern, pubmed.scale) == (1.0, None, 1.0)
    loaded = _events(tracer, "claims_loaded")[0]
    assert loaded["source"] == "benchmark"
    assert loaded["claims"][0]["id"] == "sgc_cora"  # type: ignore[index]
    assert _events(tracer, "paper_fetched")[0]["title"] == "Real Title"


def test_user_claims_take_precedence(bench: Path) -> None:
    tracer = Tracer("t")
    inp = RunInput(
        repo_url="https://github.com/Tiiiger/SGC",
        claims=[ClaimInput(description="acc", metric="acc", value=80.0, tolerance=1.0)],
    )
    paper = PaperParser(benchmarks_path=bench).run(RunState(input=inp), tracer).paper
    assert paper is not None
    assert [(c.id, c.value, c.tolerance) for c in paper.claims] == [("c1", 80.0, 1.0)]
    assert _events(tracer, "claims_loaded")[0]["source"] == "user"
    # без arXiv id сеть не трогаем, заголовок — из benchmark
    assert paper.title == "Simplifying Graph Convolutional Networks"


def test_no_claims_and_fetch_failure_are_notes(bench: Path) -> None:
    def broken(_id: str) -> str | None:
        raise OSError("offline")

    tracer = Tracer("t")
    inp = RunInput(repo_url="https://github.com/someone/unknown", arxiv_id="2101.00001")
    paper = (
        PaperParser(benchmarks_path=bench, fetch_title=broken)
        .run(RunState(input=inp), tracer)
        .paper
    )
    assert paper is not None and paper.claims == [] and paper.title == "unknown"
    assert _events(tracer, "claims_loaded")[0]["source"] == "none"
    assert "offline" in str(_events(tracer, "paper_fetched")[0]["note"])


def test_invalid_arxiv_id_is_not_fetched(bench: Path) -> None:
    called: list[str] = []

    def fetch(arxiv_id: str) -> str | None:
        called.append(arxiv_id)
        return "x"

    inp = RunInput(repo_url="https://github.com/a/b", arxiv_id="../../etc?x=1")
    PaperParser(benchmarks_path=bench, fetch_title=fetch).run(RunState(input=inp), Tracer("t"))
    assert called == []
