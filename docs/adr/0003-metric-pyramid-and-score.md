# ADR-0003: Metric — reproducibility pyramid L0–L5 and score formula

- **Status:** accepted
- **Date:** 2026-11-25

## Context

A binary "reproduced / not reproduced" is not enough: we need to see at which step a repository
stops, and to tell a lack of budget from a real discrepancy. We need a metric to compare the
baseline with the agents (RQ1, RQ2) that is comparable in spirit to the pyramid of runtime checks
in ResearchEnvBench.

Options considered:

| Option | Pros | Cons |
|---|---|---|
| L0–L5 pyramid + weighted score | per-level diagnosis, accounts for partial results, comparable with ResearchEnvBench | the weights are a hyperparameter |
| Binary pass / fail | simple | does not show where it failed or tell budget from failure |
| Claims only | answers the paper's question directly | loses information about the environment and the run |

## Decision

Levels:

| Level | Meaning |
|---|---|
| L0 | repository obtained and analysed (cloned, entry point found) |
| L1 | dependencies resolved (`uv pip install` succeeds) |
| L2 | imports work |
| L3 | entry point starts (smoke run of 1–2 steps, exit code 0) |
| L4 | experiment completes (full or scaled run, metrics written) |
| L5 | metrics within tolerance (\|Δ\| ≤ tolerance for every claim) |

Score = 0.25 · env + 0.25 · exec + 0.5 · claims, where claims is the mean over claims of
pass = 1, partial (budget cut) = 0.5, fail = 0. Number comparison and tolerances live in code;
the LLM only extracts and explains.

## Consequences

- **Positive:** a report per level and per claim; an honest distinction between `partial` and `fail`.
- **Negative / risks:** the 0.25 / 0.25 / 0.5 weights were chosen without empirical validation; a
  tolerance has to be defined for every claim.
- **Follow-up:** implement `src/reprolab/scoring/`; validate the weights; label ground truth for
  ReproLab-Mini.

## Note on the 0.1.0 implementation

The levels and weights are unchanged, but the rules were made stricter: L5 requires every claim
to be checked and passed (an unchecked claim gives "L5 partial"), a pass from a budget-scaled run
is not L5, L4 requires a completed command, `env` counts only once imports work, and repeated runs
are compared by their mean with tolerance max(claim tolerance, paper std, 2 × SE). Changes that
affected reported results are logged in the
[protocol's deviations](../PROTOCOL.md#8-deviations-from-the-protocol). The rules as implemented:
[ARCHITECTURE.md](../ARCHITECTURE.md#pyramid-claims-and-score).
