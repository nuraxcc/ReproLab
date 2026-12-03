# Architecture decision records

Each record states the context, the options considered, the decision and its consequences. An
accepted ADR is not rewritten; a later change gets a new ADR that supersedes or refines it. Each
file ends with a short note on how the decision looks in the 0.1.0 code.

| ADR | Title | Status | Date |
|---|---|---|---|
| [0001](0001-llm-and-orchestration.md) | LLM and orchestration: Claude API with a custom state machine | accepted | 2026-11-25 |
| [0002](0002-sandbox-docker-and-uv.md) | Sandbox: Docker and uv, authors' sources untouched | accepted, refined by 0005 | 2026-11-25 |
| [0003](0003-metric-pyramid-and-score.md) | Metric: reproducibility pyramid L0–L5 and score formula | accepted | 2026-11-25 |
| [0004](0004-demo-replays-real-traces.md) | The demo UI replays JSONL traces of real runs | accepted | 2026-11-25 |
| [0005](0005-sandbox-refinements.md) | Sandbox refinements: git-free snapshot, writable container copy, pinned uv | accepted | 2026-11-25 |

The research questions, sample, metrics and the log of deviations are in
[PROTOCOL.md](../PROTOCOL.md). The current architecture is in [ARCHITECTURE.md](../ARCHITECTURE.md).
