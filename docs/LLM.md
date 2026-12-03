# Optional LLM layer

ReproLab works fully without an LLM. If you want help where the rules run out, install the extra and
set **your own** Anthropic API key:

```bash
pip install "reprolab[llm]"
export ANTHROPIC_API_KEY=...        # or put it in .env (see .env.example)
export REPROLAB_LLM_MODEL=...       # optional, default: claude-sonnet-5-5
```

Without the package or the key the layer is disabled, and the trace says why (`llm_disabled`
event with a reason). Nothing else changes.

## What it does

| Component | When it runs | What the model does | What code checks afterwards |
|---|---|---|---|
| Claim extractor (`reprolab.llm.claims`) | No claims were given and an arXiv id is set | Reads tables (`tabular` + captions) and sentences with numbers from the paper's LaTeX source; returns claims `{description, metric, value, unit, source, dataset, setting}` | The value must be printed literally in the cited table (or in the excerpt for "Text" claims); otherwise the claim is dropped and counted (`claims_extracted.dropped`). `pattern` stays empty: there is no run log yet. |
| Command mapper (`reprolab.llm.mapping`) | Claims exist but there is no command / metric regex | Proposes per claim: argv, workdir, regex with one capture group, scale, a one-line rationale | argv validated like `RunInput.command`; must be `python [-u] <existing .py>` or `python -m <existing module>` inside the repo; regex compiles with exactly 1 group, ≤ 200 chars; scale ∈ {0.01, 1, 100} |
| Env fixer (`reprolab.llm.fixer`) | Last in the fixer chain, after every rule-based fixer returned nothing | Proposes ONE change: pin / unpin a required package, add a well-known package, or change Python version | Package names and specifiers use the rule-based fixers' grammar; `add` only from the `py_imports` allowlist; Python only from `PYTHON_LADDER`; anything else is rejected |

Numbers are compared by code, never by the model ([ADR-0003](adr/0003-metric-pyramid-and-score.md)). The model only extracts and proposes.

## Cost

Every call is recorded in the trace as an `llm_call` event: `purpose`, `model`, `input_tokens`,
`output_tokens`, `cache_read_tokens`, `cached`, `duration_s`, `attempts`, `ok`. No prompt text and
no key. `reprolab.llm.summarize_llm_usage(trace_events)` adds them up.

Upper bounds per run, derived from the input caps in code (≈ 4 characters per token) — these are
estimates, not measurements:

| Purpose | Calls | Input tokens | Output tokens |
|---|---|---|---|
| `extract_claims` (excerpt ≤ 40 000 chars) | 1 | ≤ ~10 500 | ≤ 3 000 (typically far less) |
| `map_claims` (README ≤ 8 000 chars + argparse + claims) | 1 | ~3 000–4 500 | ≤ 2 000 |
| `fix_env` (error tail ≤ 6 000 chars + requirements) | ≤ 3 | ~2 500 each | ≤ 600 each |

Worst case ≈ 22 000 input and ≈ 7 000 output tokens per run; a typical run uses well under half.
Multiply by the current price of your model on <https://www.anthropic.com/pricing> (for example, at
3 USD / 15 USD per million input / output tokens the worst case is about 0.17 USD). The system
prompts are sent with prompt caching enabled, which only helps when they exceed the provider's
minimum cacheable length. Hard limits: 12 calls per run in total, 3 for the fixer.

## Privacy: what leaves your machine

Sent to the Anthropic API, and only when the layer is enabled:
- excerpts of the paper's LaTeX: tables with captions and sentences containing numbers (comments
  stripped), capped at 40 000 characters;
- up to 8 000 characters of the repository README, the list of entrypoints and README commands,
  and the argparse options of up to 3 entrypoints (flags, defaults, choices, help — read with `ast`,
  never executed);
- the claim list (description, metric, value, unit);
- for the fixer: the last 6 000 characters of the build or import error (BuildKit prefixes and
  control characters removed) and the generated requirements list.

Never sent: the repository's source code wholesale, your API keys or tokens, environment variables,
your file paths beyond repository-relative names.

The arXiv LaTeX source is downloaded from `https://arxiv.org/e-print/<id>` (≤ 20 MB) and unpacked
in memory: only regular `.tex` / `.bbl` members are read, nothing is written to disk, archive paths
are never used, decompressed size is capped.

## Failure behaviour

Every LLM step is best-effort. Network errors, 429 / 5xx after 3 retries with exponential backoff,
a rejected key (401/403 disables the layer for the run), invalid or out-of-policy output: all become
a note in the trace and the pipeline continues exactly as it would without the LLM.

## For developers

`build_llm_components()` returns `LLMComponents | None`; integration points are specified in
[CONTRACT-v2.md](CONTRACT-v2.md), section "v2.2 LLM". Tests use `ScriptedTransport` (canned tool
outputs), no network. A live smoke test runs only with `ANTHROPIC_API_KEY` and `REPROLAB_LLM_LIVE=1`:

```bash
REPROLAB_LLM_LIVE=1 pytest tests/test_llm_claims.py -k live -s
```
