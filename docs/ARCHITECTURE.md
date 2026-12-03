# Architecture (v0.1.0)

ReproLab takes a research repository (and optionally the paper's numbers), builds a Docker
environment for it, runs the experiment offline under a time budget and compares the printed
metrics with the paper's claims. This page describes how the 0.1.0 code is organised. The data
contract between stages (fields, trace events, server API) is in [CONTRACT-v2.md](CONTRACT-v2.md);
the security model is in [SECURITY.md](SECURITY.md); design decisions are in [adr/](adr/README.md).

```
RunInput ──► Orchestrator ──► Repo Analyzer ─► Paper Parser ─► Env Builder ─► Experiment Runner ─► Results Validator
                 │                                                  │                │
                 │                                       Docker sandbox (build: network; run: --network none)
                 └──────────────────────────► Scorer (always runs) ──► report.json · report.html · trace.jsonl
```

## Pipeline

| Stage | Code | Reads | Writes into `RunState` |
|---|---|---|---|
| Repo Analyzer | `agents/repo_analyzer.py` | git URL or local path | `repo: RepoSpec` — clone (credentials stripped), dependency files, framework, entry points, README commands |
| Paper Parser | `agents/paper_parser.py` | `RunInput.claims`, benchmark list, arXiv id | `paper: PaperSpec` — claims from the user, else from the benchmark entry for this repo, else (optional) from the LLM, else none; title from the arXiv API |
| Env Builder | `agents/env_builder.py`, `agents/env_fixers.py` | `RepoSpec` | `env: EnvSpec` — image, lockfile, every build attempt with its error and the changes made before it, `imports_ok` |
| Experiment Runner | `agents/experiment_runner.py`, `agents/data_prep.py` | `EnvSpec`, claims, command | `runs: list[RunResult]` — smoke result, completed / `budget_scaled` / `repeats_reduced`, captured values per claim |
| Results Validator | `agents/results_validator.py`, `scoring/claims.py` | claims + `RunResult`s | `claim_checks: list[ClaimCheck]` |
| Scorer | `agents/scorer.py`, `scoring/pyramid.py`, `scoring/score.py` | the whole state | `report: ReproReport` — level, `level5_partial`, score breakdown, failed stage |

The order is fixed in `default_pipeline()` (`agents/__init__.py`). In `naive` mode (the README
baseline) the Env Builder gets one attempt, no fixers and no import repair, and the LLM layer is
never used. In `repair` mode (the default) the full fixer chain runs.

### Orchestrator

`orchestrator.py` is a linear state machine ([ADR-0001](adr/0001-llm-and-orchestration.md)). For
each agent it emits `stage_started`, calls `agent.run(state, tracer)` and emits `stage_completed`.
On the first exception it records `failed_stage` / `failure_reason`, keeps any partial state the
agent attached to the exception (for example the failed build attempts), emits `stage_failed`
and stops. The Scorer then runs **always**, so every run, including a failed one, gets a report.

### `RunState` and the agent interface

`RunState` (`state.py`, Pydantic v2) is the single object passed through the pipeline:
`run_id`, `input: RunInput`, `repo`, `paper`, `env`, `runs`, `claim_checks`, `report`,
`failed_stage`, `failure_reason`. `RunInput` validates everything that comes from a user or the
HTTP API (repository URL, ≤ 20 claims, regexes with exactly one capture group, argv commands of
≤ 20 arguments, relative workdirs, time limit 60–7200 s, data items, repeats 1–10).

An agent is any object with a `name` and `run(state, tracer) -> state` (`agents/base.py`). Agents
return a new state (`model_copy`) and never mutate the input, so each one can be tested on its own
with a fake sandbox.

### Trace

`tracing.py` appends one JSON object per event to `runs/<run_id>/trace.jsonl`:
`{ts, run_id, agent, event, data}`. NaN / infinity are written as `null` (strict JSON). The trace
is the single source for the HTML report, the live UI and the static demo, which replays recorded
traces of real runs ([ADR-0004](adr/0004-demo-replays-real-traces.md)).

## Environment: sandbox and repair

**Sandbox** (`sandbox/docker.py`, [ADR-0002](adr/0002-sandbox-docker-and-uv.md),
[ADR-0005](adr/0005-sandbox-refinements.md)). The repository is copied into a snapshot without
`.git` and without secret-looking files, attached as a named BuildKit context and copied into a
generated image based on `python:<version>-slim`. Dependencies are installed with a pinned `uv`
during `docker build` — the only step with network access. Smoke and experiment runs use
`docker run --rm --network none --pull=never` as a non-root user, with `--cap-drop ALL`,
`no-new-privileges`, PID / memory / CPU limits, no host environment variables and a single
bind-mounted output directory. Inside the container the repository is a disposable writable copy;
the host clone and the authors' tracked files are never modified. Details and limits:
[SECURITY.md](SECURITY.md).

**Repair chain** (`agents/env_fixers.py`). A fixer is a function `FixContext -> Fix | None`. The
Env Builder (up to 8 attempts by default) applies one fix per attempt and never retries a
configuration that already failed. Build-log fixers, in order:

1. `downgrade_python_for_abi` — the installer lists the ABI tags that have wheels → newest such Python on the ladder (3.12 … 3.7);
2. `python_for_pinned_wheels` — no tags listed → look the pinned release up on PyPI;
3. `unpin_torch_companions` — torchvision / torchaudio pins that do not match torch;
4. `resolve_pin_conflict` — `A==x depends on B<spec>` but the authors pinned `B==v` → use A's range;
5. `relax_unavailable_pins` — `pkg==X` has no distribution for this Python → install `pkg` unpinned (for an ABI mismatch only once the Python ladder is exhausted);
6. `step_down_python` — "requires a different Python" → previous minor version.

Import-check fixers run when the image builds but imports fail: `pin_version_ceilings` (known
breakage such as `protobuf<3.20` for old `*_pb2` code or `scipy<1.8` for `eigen.arpack`),
`repair_imports` (both rules below in one rebuild), `add_missing_modules`
(`No module named X` → package from an allowlist) and `python_for_import_errors` (stdlib APIs
removed in newer Python). In `repair` mode with the LLM layer enabled, the LLM fixer is appended
last to both chains. Every fix is recorded as a `fix_applied` event with the reason; changes that
correct contradictions in the authors' own pins carry "required by".

**Wheel cache** (`sandbox/wheel_cache.py`, `sandbox/wheel_download.py`). Before a build,
ReproLab resolves the requirements in a throwaway container, downloads the wheels on the host
from an allowlist of index hosts with sha256 verification, and stores them in
`wheel-cache/{default,cpu}/`. Builds then install offline from that cache, constrained to the
versions the resolver chose, and fall back to the network only for what is missing. Writers hold
an OS file lock; `reprolab cache` shows and trims the cache.

**Datasets** declared as `data:` items are fetched by ReproLab's own script in a separate prep
container before the offline run (`agents/data_prep.py`), into a shared dataset cache with
hash checks.

## Pyramid, claims and score

All of this is deterministic code in `scoring/` — no LLM ([ADR-0003](adr/0003-metric-pyramid-and-score.md)).

### Reproducibility pyramid (`scoring/pyramid.py`)

Levels are cumulative: a level counts only if every lower level passed.

| Level | Rule in code |
|---|---|
| L0 Repository analysed | the Repo Analyzer found at least one entry point |
| L1 Dependencies resolved | at least one build attempt succeeded |
| L2 Imports work | the import check of the entry points passed |
| L3 Entry point runs | a smoke run succeeded |
| L4 Experiment completes | at least one experiment command **completed** (a run cut by the time limit does not) |
| L5 Metrics within tolerance | there is at least one claim, **every** claim is `pass`, and none of them comes from a budget-scaled run |

If some but not all claims pass (including claims that were never checked), or all pass but one
comes from a budget-scaled run, the run stays at its lower level with "L5 partial".

### Claim comparison (`scoring/claims.py`, `agents/results_validator.py`)

- No value captured → `not_run` (with the reason: metric not found, command not run, command did not complete).
- Repeated runs of a command are compared by their **mean**; by default a command runs up to 5
  times (1–10 configurable), fewer if the time budget does not allow, and repeats stop early when
  the first runs give identical values (`deterministic`).
- Effective tolerance = max(claim tolerance (default 0.5), the paper's std if given, 2 × standard error of our runs).
- |mean − paper| ≤ effective tolerance → `pass`. The check is symmetric: a better number is still a discrepancy.
- Outside the tolerance on a budget-scaled run (the first full run hit the time limit) → `partial`; otherwise → `fail`.
- Values are read from stdout with the claim's regex (exactly one capture group) and multiplied by `scale`.

### Score (`scoring/score.py`)

```
score  = 0.25 · env + 0.25 · exec + 0.5 · claims
env    = 1 − 0.2 · (build attempts − 1), floored at 0 — counted only once imports work (L2); otherwise 0
exec   = 1 at L4 or above, 0.5 at L3, otherwise 0
claims = mean over claims of: pass 1, partial 0.5, fail 0, not_run 0  (0 when there are no claims)
```

The weights are validated to sum to 1.

## Optional LLM layer

`src/reprolab/llm/` is active only with the `[llm]` extra, the user's own `ANTHROPIC_API_KEY`
and `repair` mode; otherwise the trace records `llm_disabled` and everything stays rule-based. It
can extract claims from the paper's LaTeX, propose a command and metric regex per claim, and
propose one constrained environment change after the rule-based fixers give up. Every proposal is
validated by code before use, every call is logged as `llm_call` with token counts, and the model
never decides whether a number matches. Details, costs and privacy: [LLM.md](LLM.md).

## Live server

`reprolab serve` (`server.py`) is built on the standard library (`http.server`). It serves the UI
(`demo/live.html`), the recorded runs and a JSON API: `POST /api/runs`, `POST /api/compare`
(naive then repair), `GET /api/runs`, `GET /api/runs/<id>/trace`, `…/events` (server-sent events), `…/report`, `GET /api/queue`,
`GET /api/health`, `GET /api/benchmarks`. Runs execute one at a time from a FIFO queue (≤ 10). The
server binds to loopback and requires a per-launch token for every request that starts a run;
GET endpoints are readable by anyone who can reach the port. Host allow-list, Origin check and
CSP: [SECURITY.md](SECURITY.md#live-server-reprolab-serve).

## Benchmarks and statistics

- `reprolab bench --suite benchmarks/<file>.yaml --modes naive,repair` runs every repository ×
  mode and appends to `results/<name>/runs.jsonl`; `reprolab results results/<name>/` writes
  `summary.md`, `summary.csv`, `summary.json` and the README results block (`bench.py`).
- Failure taxonomy (`taxonomy.py`): a regex classifier over the trace assigns codes ABI, PIN,
  MISS, API, TOOL, HW, DATA, NET, CODE, INFRA, OTHER; the summary reports the first blocking code
  per run. INFRA marks problems of ReproLab itself and is excluded from the dependency-rot share.
- Statistics (`stats.py`, no dependencies): Wilson intervals for proportions, exact McNemar test
  for paired naive / repair outcomes, percentile bootstrap (10 000 resamples, seed 0) for the
  paired difference. Research questions, sample and analysis plan: [PROTOCOL.md](PROTOCOL.md).
- Benchmark lists: `benchmarks/reprolab-mini.yaml` (the 5-repository pilot, also the built-in
  claim list) and `benchmarks/reprolab-30.yaml` (main sample, not run yet). Result sets:
  [results/README.md](../results/README.md).

## Repository layout

```
src/reprolab/
  cli.py            Typer CLI: run, serve, bench, bench-import, results, cache, export-fix, badge, version
  orchestrator.py   linear pipeline, Scorer always runs
  state.py          RunInput, RunState, input validation
  schemas/          RepoSpec, PaperSpec, EnvSpec, RunResult, ClaimCheck, ReproReport
  agents/           the five pipeline agents, fixers, data preparation, Scorer
  sandbox/          Docker sandbox, wheel cache and verified wheel download
  scoring/          pyramid, claim comparison, score (no LLM)
  llm/              optional LLM layer
  server.py         live UI and JSON API
  report.py         self-contained report.html
  bench.py, stats.py, taxonomy.py   benchmark runs and analysis
  fixexport.py      export-fix: files for a would-be pull request to the authors
benchmarks/         benchmark lists
demo/               live UI, concept animation, architecture page, recorded runs for GitHub Pages
results/            benchmark result sets (see results/README.md)
docs/               this page, install guide, security, LLM, FAQ, protocol, ADRs
```
