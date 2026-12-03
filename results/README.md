# Benchmark results

Each directory is one result set written by `reprolab bench` (or `reprolab bench-import`):
`runs.jsonl` has one line per run (repository, mode, run id, level); `reprolab results <dir>`
writes `summary.md` / `summary.csv` / `summary.json` from it. Full traces live in `runs/`, which
is not committed; the traces of the reported set are in [`demo/runs/`](../demo/runs/). Scores inside
these traces were computed by the scorer of the version that ran them (see CHANGELOG); the reported
results use pyramid levels, which do not depend on it.

## Reported

| Set | Dates | What it is |
|---|---|---|
| [`mini-v2/`](mini-v2/summary.md) | 2026-12-02 – 2026-12-03 | **The pilot reported in the README.** ReproLab-Mini (5 repositories), one `naive` and one `repair` run each, all 10 runs on one code version. `runs.superseded.jsonl` holds the Forward-Forward `repair` run `run-5a87776e` that was replaced after a ReproLab bug fix (see [PROTOCOL.md, deviations](../docs/PROTOCOL.md#8-deviations-from-the-protocol), 2026-12-03). |

## Archive (history, not used in any statistic)

Kept so that every deviation in the protocol can be checked against the data.

| Set | Dates | What it was | Why it is not used |
|---|---|---|---|
| [`archive/pilot/`](archive/pilot/summary.md) | 2026-11-30 | 5 `repair` runs imported from existing run directories with `reprolab bench-import` (latest run per repository); some traces predate the `mode` field and ran with fewer fixers | not one pre-registered `bench` invocation; no `naive` runs, so no pairs; several runs stopped by harness problems (INFRA) |
| [`archive/mini-invalid-docker-down/`](archive/mini-invalid-docker-down/) | 2026-11-30 | 5 `naive` runs started while the Docker daemon was down: every run ended at L0 | invalid — a pure INFRA failure, kept as an example of what INFRA looks like; `bench` now refuses to start without Docker |
| [`archive/mini/`](archive/mini/) | 2026-11-30 | 5 `naive` runs (gcn L0, dgi L2, sgc L1, airbench L2, Forward-Forward L1) | naive airbench failed on an interrupted CIFAR-10 download (INFRA, fixed later), and `naive` and `repair` would have run on different code versions; replaced by `mini-v2` |
| [`archive/mini-v2-aborted/`](archive/mini-v2-aborted/) | 2026-12-01 | first attempt at `mini-v2`: interrupted after 2 of 10 runs (gcn `naive` L0, gcn `repair` L4) | incomplete; the set was started again (next row) |
| [`archive/mini-v2-pre-gpufix/`](archive/mini-v2-pre-gpufix/) | 2026-12-01 | 9 of 10 runs; the smoke run always used the CPU sandbox, so CUDA-only airbench stopped at L2 in both modes | ReproLab bug (smoke run without GPU), fixed; `mini-v2` re-run in full |
| [`archive/mini-v2-preview/`](archive/mini-v2-preview/summary.md) | 2026-12-01 | all 10 runs after the GPU fix | DGI and airbench claims were `not_run` because of missing / unreachable output patterns, and Forward-Forward `repair` failed on a network timeout pulling the uv helper image (INFRA); patterns fixed by output format (claim values unchanged) and `mini-v2` re-run in full on the reviewed code |

The reasons above are the ones logged in [docs/PROTOCOL.md](../docs/PROTOCOL.md#8-deviations-from-the-protocol).
