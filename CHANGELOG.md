# Changelog

All notable changes to this project are documented here. Format:
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/); versioning: [SemVer](https://semver.org/)
(0.x — anything may change).

## [Unreleased]

### Added
- CI job `dependency audit`: `pip-audit` over the resolved runtime dependency set (with the
  optional `llm` extra); any known vulnerability fails the build.
- `docs/media/how-it-works.gif` v2: a 35-second replay of run-a14bdf13 that shows the repository
  scan, the failing and repaired Docker builds, the training log being parsed for the metric, the
  claim check and the pyramid. Every line is taken from the recorded trace; the scene also renders
  to 1080p MP4 (`docs/media/explainer/README.md`).

### Fixed
- Benchmark `commit:` pins were ignored: every run cloned the default branch HEAD. The Repo
  Analyzer now fetches exactly the pinned commit (one shallow fetch, no HEAD download) and fails the
  run if it cannot be checked out. `reprolab-30.yaml` pins all 25 non-pilot entries.

## [0.1.0] — 2026-12-03

First public alpha. The full pipeline is wired end to end; validation on real papers is ongoing. Expect breaking changes.

### Added
- CLI: `reprolab run` (`--mode repair|naive`, `--claims-file`, `--time-limit`, `--arxiv`),
  `reprolab serve` (local live UI, loopback-only by default), `reprolab version`.
- Pipeline: Repo Analyzer (static, no LLM) → Paper Parser (claims from a user JSON file or the
  benchmark list; paper title from arXiv) → Env Builder → Experiment Runner → Results Validator → Scorer.
- Env Builder with rule-based repair: Python version from available wheels, contradictory author
  pins, transitive conflicts, stdlib APIs removed in newer Python, missing imports; `naive` mode as a README-only baseline.
- Docker sandbox: no network at run time, dropped capabilities, no secrets, time limit.
- Deterministic scoring: reproducibility pyramid L0–L5, `partial` for budget-limited runs.
- Outputs: `report.json`, self-contained `report.html`, replayable `trace.jsonl`.
- ReproLab-Mini benchmark candidates (`benchmarks/reprolab-mini.yaml`).
- Packaging (`pipx install git+https://github.com/nuraxcc/ReproLab`), Dockerfile, GitHub Action
  "ReproLab check", CI, static demo on GitHub Pages.
- Claim comparison over up to 5 repeats (mean, tolerance = max(claim, paper std, 2×SE),
  deterministic early stop); `budget_scaled` vs `repeats_reduced` (contract v2.3).
- `reprolab bench` / `results` / `bench-import`: naive vs repair with Wilson CI and exact McNemar;
  `reprolab export-fix`, `reprolab badge`.
- Data preparation step (torchvision datasets, https URLs with sha256) before offline runs.
- Optional LLM layer (claim extraction, claim→command mapping, last-resort env fixer); off without
  the user's own `ANTHROPIC_API_KEY`, never used in `naive` mode.
- Verified wheel cache: resolve in a hardened container, download on the host from allowlisted
  hosts with sha256 checks, offline rebuilds; `reprolab cache [--max-gb N]`.
- Runs delete their Docker env images when they end (`--keep-images` keeps them);
  `reprolab bench --min-free-gb` stops before a run on a nearly full disk.

### Fixed (pre-release reviews)
- Smoke runs used the CPU sandbox even with a working GPU, so CUDA-only code stopped at L2.
- `reprolab bench --suite <other yaml>` dropped claim `std`, per-claim commands, `data:` and
  `repeats:`; agents now read the suite entry itself.
- Repeats of the first command could use the whole shared budget and skip later commands.
- Claims found in different runs were treated as "deterministic"; failed or cut repeats now always
  set `repeats_reduced` with a trace event, and a failed repeat no longer marks the run as failed.
- McNemar pairs use the same repeat of both modes; one pyramid rule in report, server and results.
- A network timeout while pulling the harness's own base images failed the build (counted as the
  repository's failure); such builds are now retried and coded `INFRA`.
- Wheel prefetch fallback downloaded into the 512 MB tmpfs, so a large wheel (torch) failed with
  "No space left on device" and was retried for an hour; pip now uses a disk-backed temp dir,
  and permanent pip errors (no matching distribution) are not retried.
- Wheel prefetch resolved with `--only-binary`, so a package whose dependency is published only
  as an sdist was silently downgraded (Forward-Forward: hydra-core 1.3 needs antlr4 4.9 →
  hydra-core 0.11.3, `main() got an unexpected keyword argument 'config_name'`), and the offline
  install from the cache could do the same. Prefetch now resolves with `--prefer-binary` (sdist
  metadata is built in the hardened container, only wheels are cached) and the offline install is
  constrained to the resolved `name==version` set; if the cache lacks any of it, the cached part
  is installed first and the network fills the gaps. Known limitation: `--prefer-binary` still
  prefers an older wheel over a newer release of the same package that has only an sdist.
  The Forward-Forward `repair` run in `results/mini-v2` was re-run after this fix; the
  superseded record is kept in `results/mini-v2/runs.superseded.jsonl`.
- The resolve-only prefetch also wrote pip's temp files into the 512 MB tmpfs; pip 25.0.1
  (the newest for Python 3.8) still downloads large wheels during `--dry-run`, so CUDA torch hit
  "No space left on device" and the slow fallback ran on every attempt. Resolve now uses the
  disk-backed scratch dir too. Known limitation: the fallback `pip download` re-fetches wheels
  from the index even when the cache has the same file.
- A claim that passed on a budget-scaled run (cut by the time limit) could still lift the run to
  L5 when another command completed; such passes now count as partial (`ClaimCheck.budget_scaled`),
  in the scorer, the trace re-scoring, the server's run list and the live UI.
- The environment part of the score ranked an image whose imports fail (L1) above a working one
  (L2): it now counts only once imports work, minus 0.2 for every earlier attempt, including
  "built but imports fail" ones, so the score never decreases as the pyramid level rises.
  Recorded traces (`demo/runs/`, `results/`) keep the score computed when they ran; pyramid
  levels, which all reported results use, are unaffected.
- The HTML report showed the base tolerance while the verdict used the effective one
  (`max(tolerance, paper std, 2×SE)`); it now shows the effective tolerance, the base one when
  different, and "mean of n runs, sd" for repeated runs.
- With several commands, the first one could use the whole time budget so later commands never
  ran (their claims `not_run`); each command's first run now gets its share of what is left.
  The `experiment_finished` event no longer marks a timed-out repeat as `budget_scaled`.
- `not_run` claims now say why (no command was run, command did not complete, no pattern, metric
  not in the output) instead of always "metric not found in run output".
- `reprolab bench --repeat` help and `summary.md` say that statistics count one run per repo and
  mode; `--budget` help describes it as the overall wall-clock cap it is, not GPU-hours.
- Benchmark claims: patterns for DGI, airbench (per-run `eval` row) and Forward-Forward
  (`training.final_test=True`) so their claims are actually checked.

### Security
- `git clone` runs with git-lfs smudging and credential helpers disabled, so a repository's
  `.lfsconfig` cannot make the host fetch from an address it chooses or attach your Git
  credentials; only https and ssh repository URLs are accepted (no `http://` / `git://`).
- A local repository directory is snapshotted from its git-tracked files only, and secret-looking
  files (`.env*`, `.netrc`, keys, `gha-creds-*.json`, `.aws/`, `.ssh/`, …) are never copied into
  the image.
- Container output is bounded on the host: endless lines are broken at 64 KiB, trace log lines are
  clipped to 2000 characters, at most 5000 log events per run, and an offline run is stopped when
  its output directory grows by more than 5 GiB (`stop_reason: output_limit`).
- The lockfile export runs with memory/CPU limits and a 2 MB output cap and keeps only plain
  `name==version` lines, also in `export-fix` output.
- Host-side prefetch accepts only plain PEP 508 requirements (no direct URLs or options).
- Wheel downloads: host-only directory, no link following, hash-and-copy through one descriptor,
  size cap while downloading, OS file lock, user-owned cache directory, hash-pinned resolver pip.
- GitHub Action job summary escapes Markdown from repository output.
- Dataset cache checked against torchvision's own md5 table; XSS hardening and CSP in the demo.
- Strict JSON in traces and API (NaN/inf become `null`).

### Not yet
- Claims are extracted from the paper only with the optional LLM layer enabled.
- Benchmark results cover a 5-paper pilot; the 30-repo study (M4, `benchmarks/reprolab-30.yaml`) has not run yet.

[Unreleased]: https://github.com/nuraxcc/ReproLab/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/nuraxcc/ReproLab/releases/tag/v0.1.0
