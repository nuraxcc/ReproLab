# Research Protocol v1

Written 2026-11-25, before the main experiment (milestone M4). It fixes the hypotheses, metrics and
analysis in advance. Anything changed after that date is recorded in
[section 8](#8-deviations-from-the-protocol) with the date, the reason and the impact. Status: in
progress — the 5-repository pilot is done ([`results/mini-v2`](../results/mini-v2/summary.md)), the
main sample has not been run yet.

**Overall question.** Do specialised agents increase the share of ML repositories that reach each
level of the reproducibility pyramid compared with following the README — and which causes of
breakage are the most common?

## 1. Research questions and hypotheses

| ID | Question | Hypothesis H1 | Refuted if |
|---|---|---|---|
| RQ1 | Does ReproLab increase the share of repositories at levels L1–L3 over the README baseline? | ReproLab's share at L2 is higher by at least 20 pp | difference < 20 pp or p ≥ 0.05 (McNemar) |
| RQ2 | Which causes of environment breakage are the most common? | ≥ 50% of failures at L1–L2 are "dependency rot" (ABI, pin conflicts, removed APIs), not code errors | share < 50% |
| RQ3 | What share of repairs do deterministic fixers achieve without an LLM? | ≥ 60% of successful repairs need no LLM | share < 60% |
| RQ4 | How precisely does the Validator distinguish "does not reproduce" from "ran out of budget"? | precision ≥ 0.9 for the `fail` status on a labelled sample | precision < 0.9 |

## 2. Conditions (ablations)

| Condition | Contents | Purpose |
|---|---|---|
| B0 README baseline | one LLM agent prompted "install and run following the README", same Docker and attempt budget (implemented without an LLM, see section 8) | lower bound, RQ1 |
| A1 Rules only | Repo Analyzer + Env Builder with deterministic fixers | contribution of the rules (RQ3) |
| A2 Rules + LLM fixer | A1 + an LLM fixer called only when no rule produced a fix | added value of the LLM |
| A3 Full | full pipeline: Paper Parser + Runner + Validator | L3–L5 and claims (RQ4) |

Identical for all conditions: `python:<version>-slim` base image, at most 8 attempts, 30-minute
build timeout, GTX 1650 4 GB GPU, no changes to the authors' sources
([ADR-0002](adr/0002-sandbox-docker-and-uv.md)).

## 3. Sample

- **Pilot (M1):** 5 repositories from `benchmarks/reprolab-mini.yaml`, used for debugging; not
  part of the final statistics.
- **Main (M4):** ≥ 30 repositories: (a) a subset of the 44 ResearchEnvBench repositories that fits
  one GPU / CPU, for direct comparison with published numbers; (b) classic papers with claims in
  tables (CIFAR / MNIST / Cora / small GLUE).
- Inclusion criteria: public licence, dataset without registration, ≤ 2 GPU-hours, at least one
  numeric claim. The selection is fixed before any run.

## 4. Metrics

- Pyramid level L0–L5 per repository ([ADR-0003](adr/0003-metric-pyramid-and-score.md)) and the
  share of repositories at each level.
- Number of attempts, build time, image size, LLM cost (tokens).
- For claims: |Δ|, status pass / partial / fail, reason.
- Failure taxonomy (section 5), from the trace, labelled in two passes.

## 5. Failure taxonomy (v0, from the pilot)

| Code | Cause | Pilot example |
|---|---|---|
| ABI | no wheels for the Python version | gcn: `tensorflow==1.15.4` only for cp35–cp37 |
| PIN | conflicting pins in the authors' own requirements | gcn: TF 1.15.4 needs `numpy>=1.16`, `1.15.4` is pinned; `setuptools==40.6.3` < 41 |
| MISS | dependency file missing or incomplete | DGI, airbench: no requirements file |
| API | removed stdlib / library API | SGC: `fractions.gcd`, removed in Python 3.9 |
| TOOL | build tooling does not support the old environment | `pip install uv` does not work on 3.7 |
| HW | hardware requirements (CUDA, VRAM, fp16) | expected for airbench |
| DATA | dataset unavailable | — |

INFRA and OTHER were added later (section 8). The implemented classifier is `src/reprolab/taxonomy.py`.

## 6. Analysis

- RQ1: paired McNemar test on the outcome "reached L2" (B0 vs A1 / A2), with a bootstrap 95% CI
  of the difference in proportions.
- LLM conditions (B0, A2): 3 runs per repository, reported as mean and spread.
- RQ2–RQ3: proportions with Wilson 95% CIs.

Implemented in `src/reprolab/stats.py` and `src/reprolab/bench.py`.

## 7. Threats to validity

- **Selection:** we chose the repositories; partly mitigated by the ResearchEnvBench subset.
- **Training-data leakage:** well-known repositories may be in the model's training data;
  repositories are tagged as before / after 2024.
- **Hardware:** a GTX 1650 4 GB; some HW failures do not generalise.
- **PyPI drift:** the index changes over time; the run date and lockfiles are recorded.
- **Single annotator** for the taxonomy: a second pass a week later, agreement is reported.

## 8. Deviations from the protocol

| Date | Deviation | Reason | Impact |
|---|---|---|---|
| 2026-11-30 | Main sample = `benchmarks/reprolab-30.yaml`: the 5 pilot repositories (outside the statistics) + 25 new ones: 12 from ResearchEnvBench, 13 classic | selected before any run, by the criteria in section 3 | main N = 25 |
| 2026-11-30 | 10 of the 12 ResearchEnvBench repositories have **no numeric claim**, violating the inclusion criterion "has a numeric claim" | ResearchEnvBench checks only the environment build (C0–C5), not the papers' numbers; a claim is checked only for `rllm_gcn` (and a value without a regex for `lettucedetect`) | these 10 count for RQ1 / RQ2 only at L0–L3 (comparability with ResearchEnvBench) and are **excluded** from RQ4 and from L5 shares |
| 2026-11-30 | L5 rule made stricter: any unchecked claim (`not_run`) → L4 + "L5 partial" | real gcn run: 1 of 3 claims checked, the old rule gave L5 | applies to all runs; old traces are recomputed from `claim_checked` events |
| 2026-11-30 | Taxonomy codes **INFRA** (failures of ReproLab itself) and **OTHER** added | without them tool failures would be blamed on the authors | the dependency-rot share (RQ2) is computed without INFRA |
| 2026-11-30 | **Claim comparison rule (pre-registered before M4):** each command is run up to 5 times (fewer if the budget does not allow → `budget_scaled`, the claim is at most `partial`); the mean is compared; tolerance = max(claim tolerance ±0.5, the paper's std, 2 × SE of our runs). Applies to all repositories and both modes | pilot gcn: Citeseer 71.3 vs 70.3 from a single seed — one run cannot separate initialisation noise from a discrepancy. Decided by the project maintainer **before** the re-run; the single-run result (2/3 pass) is kept in the report as is | pilot single runs are not part of the M4 statistics |
| 2026-11-30 | Repeat rule refined: if the first 2 full runs give identical values for all metrics, the code is treated as deterministic (`deterministic: true`) and the remaining repeats are skipped | gcn: `seed = 123` is hard-coded in `train.py`; 5 runs gave identical numbers (std = 0), repeats add no information. The verdict does not change: with std = 0 the effective tolerance equals the base one. The seed is not replaced — that would modify the authors' sources | saves time; for deterministic repositories a discrepancy is treated as systematic, not noise |
| 2026-11-30 | 5 `naive` runs discarded ([`results/archive/mini-invalid-docker-down`](../results/archive/mini-invalid-docker-down/)) | Docker Desktop was not running — all failed with INFRA | `bench` no longer starts without Docker |
| 2026-12-01 | The `naive` baseline [`results/archive/mini`](../results/archive/mini/) (30 Nov) replaced by `results/mini-v2`: `naive` and `repair` re-run on **one code version** with the same `--build-timeout 10800` | naive airbench in `results/mini` failed on an interrupted CIFAR download (INFRA, fixed later); naive and repair would otherwise run on different code versions | RQ1 uses only `results/mini-v2`; `results/mini` is kept as history, outside the statistics |
| 2026-12-01 | Budget rule refined: `partial` only when **the training itself** was cut (the first full run hit the limit). Fewer repeats (`repeats_reduced`) do not change the verdict — a miss stays `fail` | code review: with 5 repeats and an 1800 s limit, any experiment longer than ~350 s got `budget_scaled` and `fail` was almost never given — an inflated score | applied before the `results/mini-v2` run; no counted result was produced under the old rule (pilot gcn / sgc are deterministic, nothing was cut) |
| 2026-12-01 | Condition B0 implemented **without an LLM**: `mode=naive` = deterministic README baseline (1 build attempt, no fixers, no import repair, same data preparation) | a baseline without LLM variance and cost; the LLM layer is optional and runs only on the user's key | RQ1 compares "README as is" with A1 (rules only). Conditions A2 / B0-LLM are deferred to M4 and not claimed in the pilot |
| 2026-12-01 | Bug in ReproLab: the smoke run always used the CPU sandbox, the GPU was chosen only for full runs. CUDA-only code (airbench) failed the smoke run → L2 in both modes | found while analysing run-13e17eb6 (INFRA, not the authors). Fixed: the sandbox is chosen before the smoke run, `smoke_started.gpu` is in the trace | the `results/mini-v2` run before the fix is kept as [`results/archive/mini-v2-pre-gpufix`](../results/archive/mini-v2-pre-gpufix/) (history, outside the statistics); `mini-v2` re-run in full on one code version |
| 2026-12-02 | Final `results/mini-v2` re-run in full on the code after the second review (contract v2.4: per-command repeat budget, determinism needs ≥ 2 values, a failed repeat does not block, build retried on a network error). Claim patterns added / fixed: DGI (`Average accuracy`), airbench (the `eval` line instead of the final `Mean:`), Forward-Forward (hydra argument `training.final_test=True`, accuracy compared as 100 − 1.36) | the preview run showed DGI and airbench giving `not_run` because of missing / unreachable patterns (airbench takes ~9 min per run on a GTX 1650, so `Mean:` over 25 runs never arrives), and FF repair failed on a network timeout pulling the uv helper image (INFRA). Patterns were chosen by the **output format**, not by the values; claim values from the papers were not changed | the preview is kept as [`results/archive/mini-v2-preview`](../results/archive/mini-v2-preview/summary.md) (outside the statistics). For airbench a single run (`budget_scaled`) is compared with the paper's mean of 25 runs — noted in the results |
| 2026-12-02 | The FF `repair` run in `results/mini-v2` was stopped at 10/10 and completed with `--resume` after a ReproLab bug in the fallback wheel-prefetch path was fixed | the fallback `pip download` used a 512 MB tmpfs temp directory; torch 2.4.1 (797 MB) gave `No space left on device`, 3 attempts of ~10 min per step, the run hung for over an hour (INFRA, not the authors). Fix: pip's TMPDIR on a disk directory; permanent pip errors are not retried | the fix affects only the prefetch (same wheels, same hashes); the 9 completed runs either did not use this path or failed on it deterministically (gcn: `networkx==2.2` has no wheel) — their results do not depend on the fix. airbench: the claim matched (93.98 vs 94.01) on 1 of the script's 25 runs; level L3 by the pyramid rule (L4 needs the command to complete) — the rule was not changed |
| 2026-12-03 | FF `repair` run `run-5a87776e` (L2) removed from `runs.jsonl` (moved to `runs.superseded.jsonl`) and re-run with `--resume` after a ReproLab bug in the prefetch dependency resolution was fixed | the prefetch resolved with `--only-binary`: hydra-core 1.x depends on antlr4 4.9, which exists only as an sdist, so pip silently fell back to hydra-core 0.11.3 and the smoke run failed with `main() got an unexpected keyword argument 'config_name'` — a ReproLab bug (INFRA), not the authors'. Fix: `--prefer-binary` during resolution + the offline install is constrained to the resolver's versions | the 6 builds of the other 9 runs that installed entirely from the cache were checked: all got the latest allowed versions (torch 2.15, numpy 2.4.6, scipy 1.7.3 under `<1.8`, networkx 2.6.3 under `<2.7`) — no fallbacks, so their results do not depend on the fix |
| 2026-12-03 | **Pinned commits enforced (fixed before M4).** ReproLab ignored the `commit:` field of benchmark entries and always cloned the default-branch HEAD; it now checks out exactly the pinned commit and fails the run otherwise. The 13 classic entries of `reprolab-30.yaml` are pinned to their HEAD on 2026-12-03; the 12 ResearchEnvBench entries keep REB's commits | found while preparing M4: most REB repositories have moved on since REB's snapshot, so unpinned runs would not be comparable with the published numbers, and a push by an author during the run would change the code under test | no counted result is affected: the pilot entries have no `commit:` and `results/mini-v2` stays as is. Every M4 run records the checked-out commit in its trace |
| 2026-12-03 | **M4 run parameters, fixed before the first run:** suite `benchmarks/reprolab-30.yaml`, the 25 non-pilot entries (`--only`), modes `naive,repair`, one bench run per repo × mode (per-command repeats follow the 2026-11-30 rule), `--build-timeout 10800`, no LLM (condition A1; A2 deferred), code version = git tag `m4-start` | same build timeout as `results/mini-v2` instead of the 30 minutes in section 2: the pilot used 10800 s in both modes, and keeping it makes M4 comparable with the pilot | the build budget is identical for both modes, so the RQ1 comparison is unaffected; reported with the results |

All superseded result sets are described in [results/README.md](../results/README.md).

## Sources

1. ResearchEnvBench (IJCAI-26) — https://www.ijcai.org/proceedings/2026/48
2. CORE-Bench — https://arxiv.org/html/2409.11363v1
3. PaperBench — https://arxiv.org/abs/2504.01848v3
4. Pilot traces: [`demo/runs/`](../demo/runs/) (the 10 runs of `results/mini-v2`, local paths redacted)
