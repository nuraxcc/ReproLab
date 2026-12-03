# Contract v2 — user runs, Runner, queue

Agreed 2026-11-25. Developer reference: the data contract between pipeline stages, trace events and server API. Changes go through a PR that updates this file.

## RunInput (src/reprolab/state.py)
```python
class ClaimInput(BaseModel):
    id: str | None = None  # auto "c1", "c2"… if empty
    description: str  # "Cora test accuracy"
    metric: str  # key in RunResult.metrics, e.g. "test_accuracy"
    value: float  # number from the paper
    tolerance: float = 0.5  # absolute, same unit as value
    unit: str | None = None  # "%"
    pattern: str | None = None  # regex with ONE capture group applied to run stdout
    scale: float = 1.0  # multiply captured number (0.81 -> 81.0 with scale=100)


class RunInput(BaseModel):
    repo_url: str
    arxiv_id: str | None = None
    paper_path: str | None = None
    gpu_budget_hours: float = 2.0
    mode: Literal["repair", "naive"] = (
        "repair"  # naive = README baseline: 1 attempt, no fixers, no import repair
    )
    claims: list[ClaimInput] = []  # user-supplied claims (max 20)
    command: list[str] | None = None  # optional override of the run command
    workdir: str | None = None  # optional, relative to repo root
    time_limit_s: int = 1800  # experiment wall-clock cap (max 7200)
```

## Pipeline order (src/reprolab/agents/__init__.py)
`default_pipeline(workspace, mode)` → RepoAnalyzer → PaperParser → EnvBuilder → ExperimentRunner → ResultsValidator.
- naive mode: `EnvBuilder(sandbox, max_attempts=1, fixers=[], repair_imports=False)`.
- Paper Parser (no LLM yet): claims from `RunInput.claims` (source "user"); else from `benchmarks/reprolab-mini.yaml` entry whose `repo` matches the repo URL (source "benchmark"); else none (source "none", the run continues — L5 cannot be reached). Title: arXiv API `https://export.arxiv.org/api/query?id_list=<id>` (timeout 10 s, optional, failure is a note).
- Benchmark yaml claims may carry `pattern` and `scale` like ClaimInput.

## New trace events
| agent | event | data |
|---|---|---|
| paper_parser | paper_fetched | arxiv_id, title (or note) |
| paper_parser | claims_loaded | source: user/benchmark/none, claims: [ClaimInput dicts] |
| experiment_runner | smoke_started | command, workdir |
| experiment_runner | smoke_finished | exit_code, duration_s, stdout_tail |
| experiment_runner | experiment_started | command, workdir, time_limit_s, gpu |
| experiment_runner | experiment_log | lines: [str] (batched, ≤ 1 event/s, ≤ 20 lines) |
| experiment_runner | metric_found | claim_id, metric, value, raw, line |
| experiment_runner | experiment_finished | exit_code, duration_s, completed, budget_scaled, timed_out |

Existing events and the record shape `{ts, run_id, agent, event, data}` do not change.

## Server API additions (src/reprolab/server.py)
- `POST /api/runs` body = RunInput fields (repo_url required). Validation: URL rules as before; claims ≤ 20; pattern compiles and has exactly 1 group, ≤ 200 chars; command ≤ 20 args, each ≤ 200 chars, no shell metachar requirement (argv list, never a shell). → `202 {run_id, position}`.
- Queue: runs execute one at a time FIFO, max 10 queued → 429 `{error:"queue full"}`. `GET /api/queue` → `[{run_id, repo_url, mode, position, status: queued|running}]`.
- `POST /api/compare` body = RunInput without mode → enqueues naive then repair → `202 {naive_run_id, repair_run_id}`.
- `GET /api/runs` summary adds: `mode`, `attempts`, `author_fixes` (number of fix_applied whose change text matches "required by"), `claims_passed`, `claims_total`.
- `GET /api/runs/<id>/report` → self-contained HTML report (inline CSS, no external requests) also written to `runs/<id>/report.html` at run end.
- `GET /api/health` adds `queue_length`.

## v2.1 — data preparation and opt-in run-time network (2026-11-26)

### RunInput additions (src/reprolab/state.py)
```python
class DataItem(BaseModel):
    kind: Literal["torchvision", "url"]
    name: str | None = None  # torchvision: CIFAR10 | CIFAR100 | MNIST | FashionMNIST
    root: str = "data"  # torchvision: dataset root, relative to the repo root
    split: Literal["train", "test", "both"] = "both"
    url: str | None = None  # url: https only, public DNS host (no IP literals/localhost)
    sha256: str | None = None  # url: optional integrity check
    dest: str | None = None  # url: target directory, relative to the repo root ("data")
    extract: Literal["zip", "tar.gz", "none"] = "none"


class RunInput(BaseModel):
    ...
    data: list[DataItem] = []  # max 10
    allow_network_during_run: bool = False  # CLI: --allow-network
```
Paths: relative, no `..`, characters `[A-Za-z0-9._ +=@-]` per segment.
Benchmark yaml entries may carry `data:` (block list of flow mappings, same fields); `RunInput.data`
overrides them. `--claims-file` accepts a `data` key.

### Semantics (Experiment Runner)
1. Before the smoke run, a prep container from the built env image runs ReproLab's own script
   (`cd / && python -I -c <script> <json>` — nothing from the repository is importable) **with
   network**, writing into `<workspace>/<run_id>/data-cache/data/<n>/`.
2. Smoke and full runs mount that cache at `/workspace/out` (the sandbox has one bind mount; logs
   are written there too) and copy item `<n>` into `/workspace/repo/<root|dest>` before the command
   (writable copy inside the disposable container; the host cache is not changed by the copy).
3. Runs stay `--network none` unless `allow_network_during_run` is true.
4. Robust download (fix for run-3d6dcbb7, CIFAR-10 cut at ~96% → torchvision "File not found or
   corrupted"): the prep script fetches the dataset archives itself before calling torchvision —
   HTTP Range resume, up to 8 attempts, Content-Length and md5 (torchvision's own) / sha256 (`url`
   items) checked; then `torchvision.datasets.<name>(download=True)` only verifies and extracts.
   Prep timeout 3600 s (separate from the experiment budget). The cache survives within a run.

### Naive mode
Data preparation also runs in `mode="naive"`. It is infrastructure, not repair: it fetches exactly
the declared dataset that the README/code would download itself (`download=True`) if it had
network. It does not change the environment, the command, the code or its arguments; naive keeps
1 build attempt, no fixers, no import repair, no LLM. Without declared `data:` items naive behaves as
before (and fails offline if the code needs a download).

### New trace events
| agent | event | data |
|---|---|---|
| experiment_runner | data_prepare_started | items |
| experiment_runner | data_prepared | items, bytes, duration_s |
| experiment_runner | data_prepare_failed | error, duration_s, stderr_tail |
| experiment_runner | data_note | note (invalid benchmark data entry skipped) |
| experiment_runner | network_enabled | note (allow_network_during_run is on) |

`experiment_started` gains `network: bool`, `data: [target dirs]` and (v2 addendum) `pythonpath`.
`experiment_runner` also emits `metric_not_found {claim_id, metric, note}` when a pattern did not
match or timed out (ReDoS guard: line-wise, last 5000 lines, lines ≤ 2000 chars, 5 s per pattern).

## v2.2 LLM (optional layer, `src/reprolab/llm/`)
Proposed 2026-11-26. Everything here is a no-op when the layer is disabled.

### Construction (`agents/__init__.py`)
```python
from reprolab.llm import LLMComponents, build_llm_components

llm: LLMComponents | None = build_llm_components()  # None: no `anthropic` package or no key
```
- Build once per pipeline; pass `llm` to PaperParser, ExperimentRunner and EnvBuilder (keyword
  `llm=None` default, so existing tests keep working).
- Only in `mode == "repair"`. Naive mode never uses the LLM (it is the README baseline).
- To record *why* it is off, call `build_llm_components(tracer, agent="pipeline")` once a tracer
  exists: it emits `llm_disabled{reason}` and returns None.
- At the start of every agent's `run()`: `if llm: llm.bind(tracer)`. A new tracer resets the
  per-run budget (12 calls total, fixer 3). Runs are sequential (FIFO queue), so one shared
  instance is fine.

### Paper Parser (`agents/paper_parser.py`)
Source order becomes user → benchmark → llm → none:
```python
elif llm is not None and inp.arxiv_id:
    extraction = llm.claims.extract(inp.arxiv_id, tracer)   # never raises
    if extraction.claims:
        source, raw = "llm", extraction.claims               # ClaimInput-shaped dicts + "source"
```
- Each dict: `id, description, metric, value, tolerance (0.5), unit, pattern (None), scale (1.0),
  source ("Table 2" | "Text")`. Feed through the existing `self._claim(raw, i)`.
- `claims_loaded.source == "llm"`. `extract()` itself emits `claims_extracted` (+ `llm_call`).

### Experiment Runner (`agents/experiment_runner.py`)
When `RunInput.command is None` **and** at least one claim has no `pattern`:
```python
result = llm.mapper.propose(state.repo, state.paper.claims, tracer=tracer)  # never raises
for p in result.proposals:  # MappingProposal: claim_id, command, workdir, pattern, scale, rationale
    ...
```
- Use `p.pattern` / `p.scale` only for claims whose own `pattern` is empty; never override user
  or benchmark patterns. Use `p.command` / `p.workdir` only if the user gave no command; if
  proposals disagree on the command, run the one shared by most claims (one experiment per run).
- `state.repo.local_path` must point at the clone (used to verify scripts exist); README is read
  from there (or pass `readme_text=`).
- Proposals are already validated (argv rules = `RunInput.command`; script exists; 1 capture group;
  scale ∈ {0.01, 1, 100}). Still run them only via the sandbox argv API, never a shell.

### Env Builder fixers (`agents/env_builder.py`)
```python
fixers = [*DEFAULT_FIXERS, llm.fixer] if llm else DEFAULT_FIXERS
import_fixers = [*IMPORT_FIXERS, llm.fixer] if llm else IMPORT_FIXERS
```
- `llm.fixer` is an `LLMFixer`, a `Fixer` (`FixContext -> Fix | None`); always LAST. It never
  raises; returns None when its budget (3/run) is used or the layer is off.
- `Fix.changes` look like `"LLM fixer: pin numpy<2"` — never contain "required by", so
  `author_fixes` counting is unaffected. Consider showing "LLM fixer:" changes distinctly in the report.

### New trace events
| agent | event | data |
|---|---|---|
| any caller | llm_call | purpose (extract_claims/map_claims/fix_env), model, input_tokens, output_tokens, cache_read_tokens, cached, duration_s, attempts, ok, error (status or null) — no prompt text, no key |
| caller of build | llm_disabled | reason |
| paper_parser | claims_extracted | arxiv_id, kept, dropped, dropped_reasons[≤20], tables, note |
| experiment_runner | mapping_proposed | proposals: [MappingProposal dicts], rejected: [{claim_id, reason}], note |
| env_builder | llm_fix_proposed | proposal {action, package, spec, python_version, rationale} (strings ≤200), accepted, info |

Report / server: `reprolab.llm.summarize_llm_usage(events)` → `{calls, input_tokens,
output_tokens, cache_read_tokens, models}` for a cost line in the report / run summary.

## v2.3 — budget semantics (2026-12-01, after code review)
- `RunResult.budget_scaled` = the training itself was cut: the **first** full run hit the time
  limit. Metrics it printed before the cut are kept; outside tolerance → `partial`, not `fail`.
- `RunResult.repeats_reduced` (new) = fewer repeats than requested because of the budget or a
  timed-out repeat (a deterministic early stop is recorded as `deterministic`). Training was
  complete, so the verdict is unchanged: a miss stays `fail`.
- The validator reads `run.metrics` (keyed by metric name) only for legacy results without
  `claim_values`; a claim without its own value is `not_run`, never a neighbour's number.
- Non-finite captured values (`nan`, `inf`) → `metric_not_found` (note "non-finite value");
  traces and API responses are strict JSON (non-finite floats become `null`).
- A smoke-run timeout counts as success only with a full smoke window (≥ 30 s) and some output.

## v2.4 — repeats and suites (2026-12-02, after the second code review)
- Commands share one time budget. After a command's first full run, its repeats may use only
  its share of what is left: `left / (commands not yet started + 1)`, so later commands still get
  their first run.
- `deterministic` = every claim that was found has ≥ 2 values and they are all identical (values
  from different runs never count as "two identical runs").
- A failed repeat after at least one complete run sets `repeats_reduced` and emits
  `repeats_reduced{reason}`; the verdict of the complete runs stands.
- Smoke runs use the GPU sandbox when the GPU probe passes (CUDA-only code no longer fails smoke
  on CPU); `smoke_started.gpu` records it.
- `reprolab bench --suite X` passes `X` to Paper Parser and Experiment Runner as
  `benchmarks_path`: the whole entry (claims with `std`, per-claim `command`/`workdir`, `data:`,
  `repeats:`) applies, exactly as for the bundled ReproLab-Mini. `ClaimInput` gains `std`.
- Pairs for McNemar use the same repeat number of `naive` and `repair`.
- Server summary, HTML report and `reprolab results` share one pyramid rule
  (`taxonomy.effective_level`).
- After a run ends its Docker env images are deleted (`--keep-images` keeps them).
- A docker build that fails on a transient network error (registry or index timeout, DNS) is
  rebuilt up to 2 times **within the same attempt** (`build_retried{number, retry, reason,
  error}`), also in `naive` mode: it is infrastructure, not repair. Dependency errors are never
  retried this way. The taxonomy codes a failed pull of ReproLab's own base images as `INFRA`.

## v2.5 — pre-release reviews (2026-12-03)
- `ClaimCheck.budget_scaled` (new, also in `claim_checked`): the value came from a budget-scaled
  run. Such a PASS never gives L5: the run stays L4 with `level5_partial`. The pyramid,
  `taxonomy.effective_level`, the server summary (`claims_scaled`, new) and the live UI apply it.
- Score `env` = 1 − 0.2 × (attempts before the working one) once `imports_ok`, otherwise 0;
  attempts whose image built but failed the imports check count as failed.
- `not_run` reasons: `no command was run for this claim (time budget or command limit)`,
  `its command did not complete`, `no pattern or metric to read the value from the output`,
  `metric not found in run output`.
- A command's **first** full run gets `left / (commands not yet started)` of the shared budget
  (not all of it), so every command gets a first run. `experiment_finished.budget_scaled`
  matches `RunResult` (only a timed-out first run).
- Output limits: a line without `\n` is broken at 64 KiB; `experiment_log` lines are clipped to
  2000 characters; at most 5000 `experiment_log` events per run, then one
  `log_truncated{note}` event (the full log stays in the run directory). An offline run whose output directory grows by more than 5 GiB is
  stopped: `experiment_finished.stop_reason = "output_limit"` (counted like a timeout).
- A local repository directory is copied from its git-tracked files (or the whole directory
  if it is not a git work tree), never secret-looking files; the build trace gets
  `build_progress{phase: "local_snapshot", mode, files?, skipped_secret}`.
- Repository URLs: https or ssh only.