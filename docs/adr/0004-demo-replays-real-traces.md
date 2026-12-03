# ADR-0004: The demo UI replays JSONL traces of real runs

- **Status:** accepted
- **Date:** 2026-11-25

## Context

The project needs a clear visualisation of the agents for GitHub and short videos. The project is
about honest reproduction, so showing made-up numbers as a result would undermine trust. A concept
demo (`demo/index.html`) already existed but used simulated values.

Options considered:

| Option | Pros | Cons |
|---|---|---|
| Replay a real JSONL trace | honest; one format for logging and the UI; reproducible | needs a real run and a stable event schema |
| Simulated scenario | fast, looks good | does not show real results |
| Live streaming of a run | impressive | fragile for recording a video |

## Decision

Every run writes a JSONL trace; the UI (static front end + a replay endpoint) plays it back. The
concept demo stays as a mock-up, is labelled as a simulation and is not used in the final video.

## Consequences

- **Positive:** an honest demo; the trace is useful for debugging and tests as well.
- **Negative / risks:** the final video is possible only after the end-to-end milestone; the event
  schema has to be stabilised.
- **Follow-up:** JSONL tracing and demo replay; move the demo to replay.

## Note on the 0.1.0 implementation

The server is built on the Python standard library (`reprolab serve`) instead of FastAPI. The
GitHub Pages demo replays the recorded traces in `demo/runs/` (local paths redacted); the concept
animation is published separately and marked as simulated.
