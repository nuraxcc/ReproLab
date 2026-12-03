# ReproLab results: mini-v2

Generated 2026-12-02T11:47:35+00:00.

N = 5 repositories, 10 runs, 5 naive/repair pair(s). This is below the 30 repositories planned for the main study; all numbers are descriptive, confidence intervals are wide and no claim of statistical significance is made.

Notes:
- Levels are recomputed from claim_checked events with the current rule: L5 only if every claim was checked and passed; otherwise L4 + 'L5 partial' (counted as L4 in distributions and tests).

## Per repository

Attempts, fixes, author issues and claims are from the repair run (naive if absent).

| paper | repo | naive | repair | attempts | fixes | author issues | claims passed | first blocking |
|---|---|---|---|---|---|---|---|---|
| 94% on CIFAR-10 in 3.29 Seconds on a Single GPU | KellerJordan/cifar10-airbench | L3 | L3 | 1 | 0 | 0 | 0/1 | naive: — \| repair: — |
| Deep Graph Infomax | PetarV-/DGI | L1 | L4 | 2 | 4 | 0 | 0/1 | naive: OTHER \| repair: — |
| The Forward-Forward Algorithm: Some Preliminary Investigations | loeweX/Forward-Forward | L1 | L0 | 1 | 0 | 0 | 0/1 | naive: MISS \| repair: OTHER |
| Semi-Supervised Classification with Graph Convolutional Networks | tkipf/gcn | L0 | L4 · L5 partial (2/3 claims passed) | 5 | 5 | 2 | 2/3 | naive: ABI \| repair: ABI |
| Simplifying Graph Convolutional Networks | Tiiiger/SGC | L1 | L4 · L5 partial (2/3 claims passed) | 2 | 5 | 0 | 2/3 | naive: API \| repair: API |

## Level distribution

| mode | none | L0 | L1 | L2 | L3 | L4 | L5 |
|---|---|---|---|---|---|---|---|
| naive | 0 | 1 | 3 | 0 | 1 | 0 | 0 |
| repair | 0 | 1 | 0 | 0 | 1 | 3 | 0 |

## RQ1: naive vs repair (paired)

| threshold | naive | repair | b / c | exact McNemar p | diff [bootstrap 95% CI] |
|---|---|---|---|---|---|
| ≥ L1 | 4/5 = 80% [95% CI 38%–96%] | 4/5 = 80% [95% CI 38%–96%] | 1 / 1 | 1 | +0 pp [-60, +60] |
| ≥ L2 | 1/5 = 20% [95% CI 4%–62%] | 4/5 = 80% [95% CI 38%–96%] | 0 / 3 | 0.25 | +60 pp [+20, +100] |
| ≥ L3 | 1/5 = 20% [95% CI 4%–62%] | 4/5 = 80% [95% CI 38%–96%] | 0 / 3 | 0.25 | +60 pp [+20, +100] |
| ≥ L5 | 0/5 = 0% [95% CI 0%–43%] | 0/5 = 0% [95% CI 0%–43%] | 0 / 0 | 1 | +0 pp [+0, +0] |

b = only naive reached the level, c = only repair did. Bootstrap: 10000 resamples of repositories, seed 0.

## Failure taxonomy

**naive** (5 runs)
- runs with code (a run can have several): ABI 1, MISS 4, API 1, OTHER 1
- first blocking code: ABI 1, MISS 1, API 1, OTHER 1
- dependency rot (ABI/PIN/MISS/API/TOOL) among first blocking causes, INFRA excluded: 3/4 = 75% [95% CI 30%–95%]

**repair** (5 runs)
- runs with code (a run can have several): ABI 1, PIN 1, MISS 4, API 2, OTHER 1
- first blocking code: ABI 1, API 1, OTHER 1
- dependency rot (ABI/PIN/MISS/API/TOOL) among first blocking causes, INFRA excluded: 2/3 = 67% [95% CI 21%–94%]

## Fixes

- fix events by deterministic rules: 6; by LLM: 0 (individual changes: 14)
- changes correcting the authors' own conflicting pins: 2
- successful repairs (repair run with ≥ 1 fix reaching ≥ L2): 3; without LLM: 3/3 = 100% [95% CI 44%–100%]

Total compute (sum of run wall-clock times): 8656 s (2.40 h).

## README block

```markdown
<!-- reprolab:results:begin -->
**ReproLab results — `mini-v2`.** N = 5 repositories, 10 runs, 5 naive/repair pair(s). This is below the 30 repositories planned for the main study; all numbers are descriptive, confidence intervals are wide and no claim of statistical significance is made.

- `naive`: 1/5 repositories reached ≥ L2 (imports OK).
- `repair`: 4/5 repositories reached ≥ L2 (imports OK).
- RQ1 (≥ L2, paired, exact McNemar): p = 0.25; difference repair − naive = +60 pp [bootstrap 95% CI +20…+100].
- Fixes: 6 by deterministic rules, 0 by LLM; 2 corrected conflicting pins in the authors' own requirements.
- Compute: 2.40 h wall-clock in total.
<!-- reprolab:results:end -->
```
