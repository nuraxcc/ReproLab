# ReproLab

[![CI](https://github.com/nuraxcc/ReproLab/actions/workflows/ci.yml/badge.svg)](https://github.com/nuraxcc/ReproLab/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python 3.12 | 3.13](https://img.shields.io/badge/python-3.12%20%7C%203.13-blue.svg)](pyproject.toml)
[![Live demo](https://img.shields.io/badge/live%20demo-GitHub%20Pages-brightgreen.svg)](https://nuraxcc.github.io/ReproLab/)

**Point it at an ML paper's repository — get a sandboxed run and a claim-by-claim reproducibility report.**

![How ReproLab works on tkipf/gcn, replayed from a recorded run: the repository is scanned and the paper claims collected, the Docker build fails four times and is repaired by rules, the training log is parsed for the metric, the numbers are checked against the paper and placed on the pyramid, then the 5-paper pilot results](docs/media/how-it-works.gif)

<sub>Every number in this animation comes from a recorded run (`run-a14bdf13`, tkipf/gcn, `repair` mode)
and from [`results/mini-v2`](results/mini-v2/summary.md). Source: [`docs/media/explainer`](docs/media/explainer/).</sub>

ReproLab takes a research repository (and optionally the paper's numbers), builds a Docker environment
for it, repairs the dependency hell that old repos are famous for, runs the experiment under a time
budget with the network switched off, and compares the metrics it prints with what the paper claims.

## Try it in 30 seconds

Open the **[live demo](https://nuraxcc.github.io/ReproLab/)** in your browser — nothing to install.
It replays recorded traces of real runs: the environment build, each automatic repair with its
reason, the experiment log and the final claim table. (The static demo cannot start new runs; for
that, install ReproLab below.)

![The live UI replaying run-a14bdf13 (tkipf/gcn, repair) at 16× speed](docs/media/demo.gif)

## What it does

- **Builds the environment** — detects the Python version and dependencies, builds a Docker image,
  and in `repair` mode fixes typical failures (Python version vs. available wheels, contradictory pins, removed stdlib APIs)
  without touching the authors' code. `naive` mode follows the README once, as a baseline.
- **Runs the experiment** in a sandbox: no network, no secrets, dropped capabilities, time limit.
- **Checks claims** — extracts numbers from stdout with your regex and compares them with the paper
  in code, not with an LLM.
- **Reports** a reproducibility level from L0 (repo analysed) to L5 (metrics within tolerance), a
  score, a self-contained `report.html` and a replayable `trace.jsonl`.
- **Live UI** — `reprolab serve` shows the build, repairs and experiment log in real time.

## Quickstart

Requires [Docker](https://docs.docker.com/get-started/get-docker/) and Python 3.12+ with
[pipx](https://pipx.pypa.io/). Full guide for Windows/macOS/Linux: [docs/INSTALL.md](docs/INSTALL.md).

```bash
pipx install git+https://github.com/nuraxcc/ReproLab
reprolab run --repo https://github.com/Tiiiger/SGC --arxiv 1902.07153
reprolab serve        # prints http://127.0.0.1:8765/?token=… (open exactly that URL)
```

The first run downloads several GB (base images and wheels; CUDA builds add ~2.5 GB of `nvidia-*`
wheels and a ~9 GB image) and takes a while; later runs build offline from the wheel cache. See
[disk space](docs/INSTALL.md#9-disk-space).

## Reproduce your own paper

1. Write a claims file with the numbers from your paper and a regex that finds them in the output:

   ```json
   {
     "claims": [
       {"description": "Cora test accuracy", "metric": "test_accuracy", "value": 81.0,
        "tolerance": 0.5, "unit": "%", "pattern": "Test Accuracy:\\s*([0-9.]+)", "scale": 100}
     ],
     "command": ["python", "citation.py", "--dataset", "cora", "--tuned"]
   }
   ```

2. Run it locally:

   ```bash
   reprolab run --repo https://github.com/<you>/<your-paper-repo> --claims-file claims.json
   ```

3. Or add the GitHub Action to your repository and get the report as a build artifact:

   ```yaml
   - uses: actions/checkout@v7
     with:
       persist-credentials: false   # the repository's code must not see the git token
   - uses: nuraxcc/ReproLab@v0.1.0
     with:
       claims-file: claims.json
       time-limit: "3000"
   ```

   GitHub-hosted runners have Docker but **no GPU** — see the limits in
   [docs/INSTALL.md](docs/INSTALL.md#6-github-action).

Field reference and the full SGC example: [docs/INSTALL.md#5-claims-file](docs/INSTALL.md#5-claims-file).

## Results

Benchmark: ReproLab-Mini (`benchmarks/reprolab-mini.yaml`), one `naive` and one `repair` run per
repository, on a single consumer machine (Windows 11 + WSL 2, NVIDIA GTX 1650 4 GB). Raw data:
[`results/mini-v2/`](results/mini-v2/) (`runs.jsonl`, `summary.md`); the 10 traces (local paths
redacted) are in [`demo/runs/`](demo/runs/) and replay in the [live demo](https://nuraxcc.github.io/ReproLab/).

| Paper | Repository | naive | repair | Claims within tolerance (repair) |
|---|---|---|---|---|
| GCN (Kipf & Welling, 2017) | [tkipf/gcn](https://github.com/tkipf/gcn) | L0 | L4 | 2/3 — Cora 81.6 vs 81.5, Pubmed 78.6 vs 79.0; Citeseer 71.3 vs 70.3 ✗ |
| SGC (Wu et al., 2019) | [Tiiiger/SGC](https://github.com/Tiiiger/SGC) | L1 | L4 | 2/3 — Cora 81.0 vs 81.0, Pubmed 78.9 vs 78.9; Citeseer 71.2 vs 71.9 ✗ |
| DGI (Veličković et al., 2019) | [PetarV-/DGI](https://github.com/PetarV-/DGI) | L1 | L4 | 0/1 — Cora 81.69 vs 82.3 (mean of 5, off by 0.61 > 0.6) ✗ |
| Forward-Forward (Hinton, 2022) | [loeweX/Forward-Forward](https://github.com/loeweX/Forward-Forward) | L1 | **L5** | 1/1 — MNIST 98.52 vs 98.64 |
| airbench (Jordan, 2024) | [KellerJordan/cifar10-airbench](https://github.com/KellerJordan/cifar10-airbench) | L3 | L3 | 1/1 — CIFAR-10 93.98 vs 94.01, see note |

The block below is generated by `reprolab results`. **RQ1** is the study's primary question: the
share of repositories that reach at least L2 (dependencies installed and imports work), `naive`
vs `repair` on the same repositories ([protocol](docs/PROTOCOL.md)).

<!-- reprolab:results:begin -->
**ReproLab results — `mini-v2`.** N = 5 repositories, 10 runs, 5 naive/repair pair(s). This is below the 30 repositories planned for the main study; all numbers are descriptive, confidence intervals are wide and no claim of statistical significance is made.

- `naive`: 1/5 repositories reached ≥ L2 (imports OK).
- `repair`: 5/5 repositories reached ≥ L2 (imports OK).
- RQ1 (≥ L2, paired, exact McNemar): p = 0.125; difference repair − naive = +80 pp [bootstrap 95% CI +40…+100].
- Fixes: 8 by deterministic rules, 0 by LLM; 2 corrected conflicting pins in the authors' own requirements.
- Compute: 6.36 h wall-clock in total.
<!-- reprolab:results:end -->

Notes, so the table is not read as more than it is:

- **N = 5.** This is a pilot, not the study. The 30-repository benchmark is defined
  (`benchmarks/reprolab-30.yaml`) but not run yet.
- **No LLM was used.** Every repair above is a deterministic rule; `naive` follows the README once.
- **airbench is L3, not L5, on purpose.** The paper reports the mean of 25 runs; the time budget
  on a GTX 1650 allowed 1 of 25 (`budget_scaled`), so the command did not complete. The single
  value matches, but a cut run is `partial` by the pyramid rule (L4 needs a completed command).
- **Small misses are reported as misses.** Citeseer and DGI are 0.6–1.0 pp off with the default
  tolerance (0.5 pp, or the paper's std where given); a different seed or GPU may move them either way.
- One run (Forward-Forward `repair`) was re-run after a bug in ReproLab itself was fixed; the
  superseded run is kept in `results/mini-v2/runs.superseded.jsonl` and the reason is in the
  [CHANGELOG](CHANGELOG.md) and the [protocol's deviations log](docs/PROTOCOL.md#8-deviations-from-the-protocol).
- Earlier, superseded result sets are kept in `results/archive/` and described in
  [results/README.md](results/README.md).

## Architecture

![ReproLab architecture](docs/media/architecture.png)

Pipeline: Repo Analyzer → Paper Parser → Env Builder → Experiment Runner → Results Validator →
Scorer. Details: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Status

Early alpha (v0.1). Honest state of the milestones:

| Milestone | Scope | Status |
|---|---|---|
| M0 Foundation | schemas, orchestrator, scoring, JSONL tracing, CLI | done |
| M1 Env | Repo Analyzer, Env Builder with deterministic repair, Docker sandbox, wheel cache | done; validated on 5 real repositories |
| M2 Paper | claims from a JSON file or the benchmark list; optional LLM extraction from arXiv LaTeX | file/benchmark: done; LLM extraction: implemented, not yet validated live |
| M3 End-to-end | experiment runner with repeats, validator, report, live UI, naive vs repair | done; 5-repository pilot: one L5, three L4, one L3 in `repair` |
| M4 Study | 30-repository benchmark, failure taxonomy, statistics | protocol and tooling done; full run pending |

Expect breaking changes in the CLI and the report format.

## Known limitations

- **The LLM layer is optional and off by default.** Repairs are rule-based first; with your own
  `ANTHROPIC_API_KEY` an LLM can extract claims, map them to commands and propose one last-resort
  fix. It runs on your key only and has not yet been validated on the full benchmark.
  See [docs/LLM.md](docs/LLM.md).
- **Claims come from you by default.** Provide them in a JSON file (or the repository is in the
  benchmark list); LLM extraction is opt-in. Without claims a run can reach L4 at most.
- **Metrics come from stdout** via your regex; results written only to files or W&B are not read yet.
- **Python + pip only.** Dependencies come from `requirements*.txt`, `environment.yml` (translated
  to pip; conda-only packages such as `cudatoolkit` are dropped), `setup.py`, `pyproject.toml` or
  imports. Non-Python stacks are not supported.
- **GPU**: CUDA experiments need an NVIDIA GPU on Linux or Windows/WSL 2; GitHub runners and macOS
  have none. Long trainings are cut by the time limit and reported as `partial`.
- **Datasets** behind a login or a manual download cannot be fetched (network is off at run time).
- **Docker is not a VM** — see [Security](#security).

More questions: [docs/FAQ.md](docs/FAQ.md).

## Security

ReproLab executes untrusted code. It does so only in Docker, without network at run time. The live
server binds to loopback and requires a per-launch token for every request that starts a run;
GET endpoints (run list, traces, reports) are readable by anyone who can reach the port.
Read [docs/SECURITY.md](docs/SECURITY.md) before running it on a shared machine.

## Contributing

Bug reports, papers that fail to reproduce and benchmark entries are welcome: see
[CONTRIBUTING.md](CONTRIBUTING.md) and the
["Reproduce my paper"](https://github.com/nuraxcc/ReproLab/issues/new?template=reproduce_my_paper.yml)
issue template. Changes: [CHANGELOG.md](CHANGELOG.md). Citing: [CITATION.cff](CITATION.cff).

```bash
pip install -e ".[dev]"
ruff check . && ruff format --check . && mypy src tests && pytest
```

## License

[MIT](LICENSE) © ReproLab contributors
