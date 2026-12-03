# FAQ

- [Is this an LLM agent?](#is-this-an-llm-agent)
- [Why not just `pip install -r requirements.txt`?](#why-not-just-pip-install--r-requirementstxt)
- [Does it run on Windows / macOS?](#does-it-run-on-windows--macos)
- [Do I need a GPU?](#do-i-need-a-gpu)
- [Is it safe to run untrusted repositories?](#is-it-safe-to-run-untrusted-repositories)
- [How is this different from PaperBench / CORE-Bench / ResearchEnvBench?](#how-is-this-different-from-paperbench--core-bench--researchenvbench)
- [How do I add my paper?](#how-do-i-add-my-paper)

## Is this an LLM agent?

**The core is not, and that is deliberate. An LLM layer is optional and runs on your own key.**
The pipeline in v0.1 is rule-based: a static Repo Analyzer, an Env Builder with a chain of
deterministic repair fixers (Python version from available wheels, resolving contradictory pins,
stdlib APIs removed in newer Python, missing imports), an Experiment Runner and a Results Validator.
Every fix is logged in the trace with the reason it was applied. All of this works without any API key.

If you install the extra (`pip install "reprolab[llm]"`) and set **your own** `ANTHROPIC_API_KEY`
(environment or `.env`), Claude helps in three narrow places: extracting claims from the paper's
LaTeX tables when you gave none, proposing a run command and metric regex when the README is not
enough, and proposing one constrained change (pin / unpin / add a well-known package / Python
version) after the rule-based fixers give up. Every proposal is validated by code before use, and
every call is logged with its token counts. Metric comparison stays in code either way: an LLM
never decides whether a number matches the paper. Details, costs and privacy: [LLM.md](LLM.md).

## Why not just `pip install -r requirements.txt`?

Because for older papers that usually does not work, and the failure is rarely the paper's fault
alone. Example: [tkipf/gcn](https://github.com/tkipf/gcn) (GCN, Kipf & Welling 2017), one of the
most cited GNN repositories. Its setup has four separate problems:

1. `tensorflow==1.15.4` only has wheels for CPython 3.5–3.7, so on any modern Python the install
   fails immediately. ReproLab reads the available wheels and picks Python 3.7.
2. The authors' pins contradict each other: `tensorflow==1.15.4` requires `numpy>=1.16,<1.19`, but
   `numpy==1.15.4` is pinned.
3. A second contradiction, through a transitive dependency: `tensorflow==1.15.4` → `tensorboard 1.15`
   → `setuptools>=41`, while `setuptools==40.6.3` is pinned.
4. The code imports `scipy.sparse.linalg.eigen.arpack`, a module path that newer SciPy releases
   removed — so "just upgrade everything" is not an escape route either; the authors' `scipy==1.1.0`
   pin has to be kept.

A human untangles this in an afternoon of trial and error. ReproLab's repair chain handles 1–3
automatically (the tests in `tests/test_env_repair.py` replay the real resolver output from gcn) and
keeps the remaining pins, which avoids 4. In the recorded run (`run-a14bdf13`) it needed one more
step at import time: capping `protobuf<3.20`, because TensorFlow 1.x's generated `*_pb2` code
predates protobuf 4. It never edits the authors' code (fixes go into auxiliary constraint files), and the report shows each fix
— including which ones were *required by* the authors' own pins. `--mode naive` runs the plain
README path once, so you can see the difference.

## Does it run on Windows / macOS?

Yes. ReproLab itself is a Python 3.12+ CLI; the papers' code always runs in Linux containers.

- **Windows 10/11**: Docker Desktop with the WSL 2 backend. Developed and tested on Windows 11.
- **macOS**: Docker Desktop. On Apple Silicon, old repositories with x86-only wheels may need
  emulation and run slowly; there is no CUDA on macOS.
- **Linux**: Docker Engine. CI runs on Ubuntu.

See [INSTALL.md](INSTALL.md).

## Do I need a GPU?

No for installing and for the environment levels (L0–L3: analyse, install, import, smoke test) —
those run on CPU. For L4–L5 it depends on the paper: small experiments (GCN/SGC on Cora, for example)
finish on CPU; CUDA-only training code needs an NVIDIA GPU with the NVIDIA Container Toolkit (Linux)
or Docker Desktop + WSL 2 (Windows). GitHub-hosted runners have no GPU. A run cut short by the time
limit is reported as `partial`, not `fail`.

## Is it safe to run untrusted repositories?

Safer than running them directly, but not risk-free. Repository code runs only in Docker, with no
network during the experiment, dropped capabilities, no secrets passed in, and only one output
directory mounted. However, the dependency install step needs network access, and Docker is not a
virtual machine. For code you really distrust, use a dedicated VM. The local web server binds to
`127.0.0.1` and requires a per-launch token for every request that starts a run; GET endpoints
(run list, traces, reports) are readable by anyone who can reach the port. Details: [SECURITY.md](SECURITY.md).

## How is this different from PaperBench / CORE-Bench / ResearchEnvBench?

They are benchmarks for evaluating agents; ReproLab is a tool you run on a paper.

- **PaperBench** (OpenAI, 2025) asks an agent to re-implement a paper **from scratch**. ReproLab
  runs the **authors' own code** — cheaper and closer to what a reader actually wants to know.
- **CORE-Bench** (2024) asks agents to reproduce results from a repository. ReproLab adds an explicit
  claim-by-claim comparison with the paper's numbers and a report of where they diverge.
- **ResearchEnvBench** (IJCAI-26) focuses on building environments for research code, with a pyramid
  of runtime checks. ReproLab goes past the environment: it runs the experiment and compares results.
  Like ResearchEnvBench, it never modifies the authors' sources.

How ReproLab itself is built: [ARCHITECTURE.md](ARCHITECTURE.md).

## How do I add my paper?

- **Just run it**: `reprolab run --repo <url> --claims-file claims.json` (format in
  [INSTALL.md](INSTALL.md#5-claims-file)), or add the GitHub Action to your repository.
- **Ask us to try it**: open a
  ["Reproduce my paper" issue](https://github.com/nuraxcc/ReproLab/issues/new?template=reproduce_my_paper.yml).
- **Add it to the benchmark**: a pull request with an entry in `benchmarks/reprolab-mini.yaml`, see
  [CONTRIBUTING.md](../CONTRIBUTING.md#adding-a-benchmark-entry).
