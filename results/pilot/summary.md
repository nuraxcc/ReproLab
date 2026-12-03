# ReproLab results: pilot

Generated 2026-11-30T11:12:26+00:00.

N = 5 repositories, 5 runs, 0 naive/repair pair(s). This is below the 30 repositories planned for the main study; all numbers are descriptive, confidence intervals are wide and no claim of statistical significance is made.

Notes:
- Runs were imported from existing run directories (latest finished run per repo and mode), not produced by one pre-registered `reprolab bench` invocation.
- Some traces predate the `mode` field (contract v2); they are counted as `repair`, the only pipeline that existed then (with fewer fixers than today).
- Some runs were stopped by harness problems (INFRA: stub stage, build timeout, launch path); their level is a lower bound for the repository, not a property of it.
- Levels are recomputed from claim_checked events with the current rule: L5 only if every claim was checked and passed; otherwise L4 + 'L5 partial' (counted as L4 in distributions and tests).

## Per repository

Attempts, fixes, author issues and claims are from the repair run (naive if absent).

| paper | repo | naive | repair | attempts | fixes | author issues | claims passed | first blocking |
|---|---|---|---|---|---|---|---|---|
| 94% on CIFAR-10 in 3.29 Seconds on a Single GPU | KellerJordan/cifar10-airbench | — | L0 | 1 | 0 | 0 | 0/1 | repair: INFRA |
| Deep Graph Infomax | PetarV-/DGI | — | L2 | 1 | 0 | 0 | 0/0 | repair: INFRA |
| The Forward-Forward Algorithm | loeweX/Forward-Forward | — | L1 | 2 | 3 | 0 | 0/0 | repair: MISS |
| Semi-Supervised Classification with Graph Convolutional Networks | tkipf/gcn | — | L5 partial (1/3 claims checked) | 5 | 4 | 2 | 1/3 | repair: ABI |
| Simplifying Graph Convolutional Networks | Tiiiger/SGC | — | L1 | 2 | 5 | 0 | 0/3 | repair: API |

## Level distribution

| mode | none | L0 | L1 | L2 | L3 | L4 | L5 |
|---|---|---|---|---|---|---|---|
| repair | 0 | 1 | 2 | 1 | 0 | 1 | 0 |

## RQ1: naive vs repair (paired)

not computable: no repository has both a naive and a repair run.

## Failure taxonomy

**repair** (5 runs)
- runs with code (a run can have several): ABI 1, PIN 1, MISS 4, API 2, INFRA 4
- first blocking code: ABI 1, MISS 1, API 1, INFRA 2
- dependency rot (ABI/PIN/MISS/API/TOOL) among first blocking causes, INFRA excluded: 3/3 = 100% [95% CI 44%–100%]

## Fixes

- fix events by deterministic rules: 6; by LLM: 0 (individual changes: 12)
- changes correcting the authors' own conflicting pins: 2
- successful repairs (repair run with ≥ 1 fix reaching ≥ L2): 1; without LLM: 1/1 = 100% [95% CI 21%–100%]

Total compute (sum of run wall-clock times): 9399 s (2.61 h).

## README block

```markdown
<!-- reprolab:results:begin -->
**ReproLab results — `pilot`.** N = 5 repositories, 5 runs, 0 naive/repair pair(s). This is below the 30 repositories planned for the main study; all numbers are descriptive, confidence intervals are wide and no claim of statistical significance is made.

- `repair`: 2/5 repositories reached ≥ L2 (imports OK).
- RQ1: not computed — no paired naive/repair runs in this set.
- Fixes: 6 by deterministic rules, 0 by LLM; 2 corrected conflicting pins in the authors' own requirements.
- Compute: 2.61 h wall-clock in total.
<!-- reprolab:results:end -->
```
