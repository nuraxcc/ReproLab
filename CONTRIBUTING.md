# Contributing to ReproLab

Thanks for your interest! Bug reports, papers that fail to reproduce, benchmark entries and code are
all welcome. By participating you agree to the [Code of Conduct](CODE_OF_CONDUCT.md).

## Development setup

Requirements: Python 3.12+, git, Docker (only for real runs; unit tests do not need it).

```bash
git clone https://github.com/nuraxcc/ReproLab && cd ReproLab
python -m venv .venv
source .venv/bin/activate            # Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

## Checks (the same as CI)

```bash
ruff check .
ruff format --check .      # `ruff format .` to fix
mypy src tests             # strict
pytest
```

- Unit tests must not need Docker, network or a GPU: use the fake sandbox / monkeypatching like the
  existing tests. A test that really needs a Docker daemon gets `@pytest.mark.docker` (CI deselects it).
- A change to repair logic should come with a test built from the **real** failing output
  (see `tests/test_env_repair.py` for examples taken from gcn, DGI, SGC).

## Code style

- ruff (line length 100) and mypy strict, Pydantic v2 models for data passed between agents.
- An agent is an object with `name` and `run(state, tracer) -> state` (`src/reprolab/agents/base.py`).
- Project rules, please keep them:
  - never modify the authors' sources of a checked repository — only auxiliary files;
  - repository code runs only in Docker, without network after dependency installation, without secrets;
  - numbers are compared by code, never by an LLM;
  - a run cut short by the budget is `partial`, not `fail`;
  - simulated demo data is always labelled `simulated`.
- Commit messages: [Conventional Commits](https://www.conventionalcommits.org/), e.g.
  `fix(env): keep tensorflow pin when downgrading python`.

## Adding a benchmark entry

Benchmark: `benchmarks/reprolab-mini.yaml`, list `selected:`. The file is read by a small line-based
parser, so keep the existing layout: two-space indent, one claim per line as a flow mapping.

```yaml
  - id: sgc
    repo: https://github.com/Tiiiger/SGC
    license: MIT
    paper: {title: "Simplifying Graph Convolutional Networks", arxiv: "1902.07153"}
    role: repair-light            # repair = expected to need fixes; control = should build as is
    known_pins: ["networkx==1.11"]
    command: ["python", "citation.py", "--dataset", "cora", "--tuned"]
    dataset: Cora (bundled)
    claims:
      - {id: sgc_cora, metric: test_accuracy, value: 81.0, unit: "%", source: "Table 2", pattern: "Test Accuracy: ([0-9.]+)", scale: 100}
```

Checklist:
- The repository has an OSI license that allows running it, and data is bundled or freely downloadable.
- `value` and `source` come from the paper (table/figure), not from a re-run.
- `pattern` is a regex with **exactly one** capture group, ≤ 200 characters, matched against stdout
  lines. Take it from the real output of the script. Test it:

  ```bash
  python -c "import re; print(re.search(r'Test Accuracy: ([0-9.]+)', 'Validation Accuracy: 0.7940 Test Accuracy: 0.8100').group(1))"
  ```

- `scale` converts the printed number to the paper's unit (`0.8100` × 100 → `81.0`).
- Mention the hardware and run time you observed in the PR description.

## Pull requests

- One logical change per PR; fill in the PR template.
- Update `CHANGELOG.md` (section "Unreleased") and docs when behaviour changes.
- Never commit secrets, `.env`, `runs/`, `workspace/` or model checkpoints.

## Security issues

Do not open a public issue; see [docs/SECURITY.md](docs/SECURITY.md#reporting-a-vulnerability).
