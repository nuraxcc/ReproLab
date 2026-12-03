# Installing and running ReproLab

ReproLab runs the code of a paper's repository inside Docker containers on **your** machine.
You need two things: Docker and Python 3.12+ (installed through `pipx`).

> Read [SECURITY.md](SECURITY.md) first: ReproLab executes code you did not write.

- [1. Prerequisites](#1-prerequisites)
- [2. Install ReproLab](#2-install-reprolab)
- [3. Run a check from the CLI](#3-run-a-check-from-the-cli)
- [4. Live UI (`reprolab serve`)](#4-live-ui-reprolab-serve)
- [5. Claims file](#5-claims-file)
- [6. GitHub Action](#6-github-action)
- [7. Benchmarks and results](#7-benchmarks-and-results)
- [8. Wheel cache](#8-wheel-cache)
- [9. Disk space](#9-disk-space)
- [10. Docker image of ReproLab itself](#10-docker-image-of-reprolab-itself)
- [11. Developer install](#11-developer-install)

## 1. Prerequisites

| | Windows 10/11 | macOS (Intel / Apple Silicon) | Linux |
|---|---|---|---|
| Docker | [Docker Desktop](https://docs.docker.com/desktop/setup/install/windows-install/) with the WSL 2 backend | [Docker Desktop](https://docs.docker.com/desktop/setup/install/mac-install/) | [Docker Engine](https://docs.docker.com/engine/install/) + your user in the `docker` group, or Docker Desktop |
| Python 3.12+ | `winget install Python.Python.3.12` | `brew install python@3.12` | distro package or [python.org](https://www.python.org/downloads/) |
| pipx | `py -m pip install --user pipx` then `py -m pipx ensurepath` | `brew install pipx` then `pipx ensurepath` | `python3 -m pip install --user pipx` then `pipx ensurepath` (or the distro package) |
| git | `winget install Git.Git` | `xcode-select --install` | distro package |

Check Docker before the first run (the BuildKit `buildx` plugin is required):

```bash
docker info
docker buildx version
```

GPU: a run asks for `--gpus all` only when the experiment needs it. That works on Linux with the
[NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)
and on Windows with Docker Desktop + WSL 2 + a recent NVIDIA driver. macOS has no CUDA: CPU-only runs.

## 2. Install ReproLab

ReproLab is not on PyPI yet; install straight from git:

```bash
pipx install git+https://github.com/nuraxcc/ReproLab
reprolab version
```

Pin a tag or commit for reproducible setups: `pipx install git+https://github.com/nuraxcc/ReproLab@v0.1.0`.
Upgrade: `pipx upgrade reprolab` (or `pipx reinstall reprolab` for git installs). Remove: `pipx uninstall reprolab`.

Optional API keys go into environment variables (never into files you commit), see `.env.example`:
`ANTHROPIC_API_KEY` (and optionally `REPROLAB_LLM_MODEL`) for the optional LLM layer. Host variables are **not** passed into sandbox containers.

## 3. Run a check from the CLI

```bash
reprolab run --repo https://github.com/Tiiiger/SGC --arxiv 1902.07153
```

Options (`reprolab run --help` is authoritative):

| Option | Default | Meaning |
|---|---|---|
| `--repo` | required | https git URL (github.com, gitlab.com, huggingface.co) or a local path |
| `--arxiv` | — | arXiv id; used for the paper title |
| `--mode` | `repair` | `repair` fixes the environment automatically; `naive` = follow the README once, no fixes (baseline) |
| `--claims-file` | — | JSON file with the numbers to check, see [section 5](#5-claims-file) |
| `--time-limit` | `1800` | experiment wall-clock limit, seconds (max 7200) |
| `--out` | `runs` | output directory |

Output goes to `runs/<run_id>/`: `report.json`, `report.html` (self-contained, open in a browser) and
`trace.jsonl` (every step, replayable in the UI). The CLI prints the reproducibility level (L0–L5)
and the score:

| Level | Meaning |
|---|---|
| L0 | repository analysed |
| L1 | dependencies installed |
| L2 | imports work |
| L3 | entry point runs (smoke test) |
| L4 | experiment completes |
| L5 | metrics within tolerance of the paper |

A run cut short by the time limit is reported as `partial`, not `fail`.

## 4. Live UI (`reprolab serve`)

```bash
reprolab serve            # prints http://127.0.0.1:8765/?token=<random>
```

Open the URL, paste a repository URL (and claims), watch the build and the experiment live, compare
`naive` vs `repair`. Runs are executed one at a time (queue of up to 10).

Open exactly the printed URL: the `?token=` part is a per-launch secret that the UI sends with
every request that starts a run (header `X-ReproLab-Token`); without it the server answers `403`.
A new token is generated on every start. The server listens on loopback only; `--host 0.0.0.0` is
refused unless you also pass `--allow-remote`, and even then only the `Host` names `localhost`,
`127.0.0.1`, `[::1]` (on the server port) plus those given with `--allowed-host name[:port]` are
accepted. Container limits for the paper's code: `--memory` (default `8g`) and `--cpus` (default:
CPU count − 1), the same options exist on `reprolab run`. See [SECURITY.md](SECURITY.md).

## 5. Claims file

A claim is one number from the paper that ReproLab should find in the experiment output and compare.
Without a claims file ReproLab uses the built-in benchmark list (`benchmarks/reprolab-mini.yaml`) if
the repository is in it, otherwise the run still goes up to L4 but cannot reach L5.

Format: JSON object (UTF-8), up to 20 claims.

```json
{
  "claims": [
    {
      "id": "sgc_cora",
      "description": "SGC test accuracy on Cora (Table 2)",
      "metric": "test_accuracy",
      "value": 81.0,
      "tolerance": 0.5,
      "unit": "%",
      "pattern": "Test Accuracy:\\s*([0-9.]+)",
      "scale": 100
    }
  ],
  "command": ["python", "citation.py", "--dataset", "cora", "--tuned"],
  "workdir": null
}
```

| Field | Required | Meaning |
|---|---|---|
| `claims[].description` | yes | human-readable name |
| `claims[].metric` | yes | metric key, e.g. `test_accuracy` |
| `claims[].value` | yes | number reported in the paper |
| `claims[].tolerance` | no (0.5) | allowed absolute difference, same unit as `value` |
| `claims[].unit` | no | e.g. `%` |
| `claims[].pattern` | no | regex with **exactly one** capture group, applied to stdout lines (≤ 200 chars) |
| `claims[].scale` | no (1.0) | multiply the captured number (SGC prints `0.8100` → `scale: 100` → `81.0`) |
| `claims[].id` | no | auto `c1`, `c2`, … |
| `command` | no | argv list (never a shell string) to run instead of the detected entry point |
| `workdir` | no | directory relative to the repository root |

In the example the paper (Wu et al., 2019, Table 2) reports 81.0 % on Cora and the script prints a
fraction, hence `scale: 100`. Check your repository's real output line before writing `pattern`.

## 6. GitHub Action

Add a workflow to the repository of **your** paper:

```yaml
name: Reproducibility
on: [workflow_dispatch]
permissions:
  contents: read
jobs:
  reprolab:
    runs-on: ubuntu-24.04
    timeout-minutes: 120
    steps:
      - uses: actions/checkout@v7
        with:
          persist-credentials: false      # untrusted code must not see the git token
      - uses: nuraxcc/ReproLab@v0.1.0     # pin a tag or a commit SHA
        with:
          repo: .
          claims-file: reprolab-claims.json
          mode: repair
          time-limit: "3000"
```

The action installs ReproLab, runs the check, writes a job summary (level, score, claim table) and
uploads `report.html`, `report.json` and `trace.jsonl` as the artifact `reprolab-<run id>`.
Outputs: `run-id`, `level`, `score`, `run-dir`. Set `fail-on-error: "false"` to keep the job green
when the CLI fails.

Limits of GitHub-hosted runners:
- **No GPU.** CUDA-only experiments stop at L3/L4 or must be scaled down via `command`.
- 4 vCPU / 16 GB RAM / ~14 GB free disk on public-repo `ubuntu-24.04` runners (less for private
  repositories on the free plan); large CUDA images may not fit.
- Job time limit is 6 h; keep `time-limit` well below the job's `timeout-minutes`.
- Datasets that need a login or a manual download cannot be fetched.
- Use `workflow_dispatch` or a schedule rather than every push: a run takes minutes to hours.

> **Security.** The action builds and runs the repository's code. Never trigger it from
> `pull_request_target`, and do not run it on pull requests from forks (or with `issue_comment` /
> `workflow_run` that check out fork code): a fork PR would run attacker code with your
> repository's token and secrets. Keep `permissions: contents: read` and
> `persist-credentials: false` in the job that runs ReproLab; anything that needs write access
> (such as the badge below) goes into a separate job.

### Badge

`reprolab badge <run_id>` writes a [shields.io endpoint](https://shields.io/badges/endpoint-badge)
JSON (default `runs/<run_id>/badge.json`):

```json
{"schemaVersion": 1, "label": "reproducibility", "message": "L2 · env ok", "color": "yellow"}
```

Colors: L0 red, L1 orange, L2 yellow, L3 yellowgreen, L4 green, L5 brightgreen; "L5 partial ·
k/n claims checked" (green) when some but not all claims were checked and passed. Publish the
file from the workflow, e.g. to a `badges` branch, and point shields.io at its raw URL. Keep the
job that runs untrusted code read-only and publish from a separate job that only receives the
badge file as an artifact:

```yaml
jobs:
  reprolab:
    runs-on: ubuntu-24.04
    permissions:
      contents: read
    outputs:
      run-id: ${{ steps.reprolab.outputs.run-id }}
    steps:
      - uses: actions/checkout@v7
        with:
          persist-credentials: false
      - uses: nuraxcc/ReproLab@v0.1.0
        id: reprolab
        with: {repo: ., mode: repair}
      - name: Make badge
        if: always() && steps.reprolab.outputs.run-id != ''
        shell: bash
        env:
          RUN_ID: ${{ steps.reprolab.outputs.run-id }}
        run: reprolab badge "$RUN_ID" --out "$RUNNER_TEMP/badge/reproducibility.json"
      - uses: actions/upload-artifact@v7
        if: always() && steps.reprolab.outputs.run-id != ''
        with:
          name: reproducibility-badge
          path: ${{ runner.temp }}/badge/reproducibility.json
  publish-badge:
    needs: reprolab
    if: always() && needs.reprolab.outputs.run-id != ''
    runs-on: ubuntu-24.04
    permissions:
      contents: write                     # only this job can push; it runs no repository code
    steps:
      - uses: actions/download-artifact@v8
        with:
          name: reproducibility-badge
          path: ${{ runner.temp }}/badge
      - uses: actions/checkout@v7
        with:
          ref: badges                     # create the orphan `badges` branch once by hand
      - name: Publish badge
        shell: bash
        run: |
          set -euo pipefail
          # only the badge JSON from the artifact; nothing from the first job is executed
          cp "$RUNNER_TEMP/badge/reproducibility.json" reproducibility.json
          git add reproducibility.json
          git -c user.name=github-actions -c user.email=github-actions@users.noreply.github.com \
            commit -m "chore: update reproducibility badge" || exit 0
          git push origin HEAD:badges
```

Only `publish-badge` gets `contents: write`. README:

```markdown
![reproducibility](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/<owner>/<repo>/badges/reproducibility.json)
```

## 7. Benchmarks and results

`reprolab bench --suite benchmarks/<file>.yaml --modes naive,repair --repeat 1 --out results/<name>/`
runs every repo × mode sequentially (`--only id,id`, `--resume` to skip finished pairs) and
appends to `results/<name>/runs.jsonl`. `reprolab results results/<name>/` writes `summary.md`,
`summary.csv`, `summary.json`. Commit `runs.jsonl` and the summaries; `runs/`, `results/*/raw/`
and logs are git-ignored. `reprolab bench-import --out results/<name>/` builds `runs.jsonl` from
existing finished runs (latest per repo and mode) for ad-hoc sets.
`reprolab export-fix <run_id> --out fixes/<repo>/` writes the files of a would-be author PR; it
never opens the PR.

## 8. Wheel cache

Verified wheels are cached next to the workspace in `wheel-cache/{default,cpu}/` (CUDA builds
need ~2.5 GB of nvidia-* wheels once, then build offline). `reprolab cache` prints the size per
variant; `reprolab cache --max-gb 10` deletes the least recently used wheels until each variant
fits. Writers hold a lock file, so two runs on one machine do not corrupt the cache.

## 9. Disk space

Each run builds its own env image (a CUDA image is ~9 GB). `reprolab run`, `reprolab bench` and
the server delete a run's images when it ends — the report and trace do not need them, and the
image is rebuilt offline from the wheel cache. Pass `--keep-images` to inspect an environment by
hand. `reprolab bench` stops before a run if the workspace disk has less than `--min-free-gb`
(default 15) free; nothing is recorded for that pair, so `--resume` runs it later. On Windows,
Docker Desktop keeps its data in a virtual disk that does not shrink by itself: space freed with
`docker image prune` / `docker builder prune` is reused by Docker, but returning it to Windows
needs Docker Desktop → Troubleshoot → Clean / Purge data (or compacting the disk).

## 10. Docker image of ReproLab itself

Mainly for Linux servers. On Windows/macOS prefer pipx: it is simpler and does not need the socket
mount. Build locally (nothing is published):

```bash
docker build -t reprolab:local .
```

ReproLab inside the container starts sandbox containers through the **host** Docker daemon, so the
socket is mounted. Sandbox bind mounts are resolved by the host daemon, therefore the data directory
must be mounted at the **same absolute path** inside and outside the container:

```bash
DATA="$HOME/reprolab-data"; mkdir -p "$DATA"
docker run --rm -it \
  -v /var/run/docker.sock:/var/run/docker.sock \
  --group-add "$(stat -c %g /var/run/docker.sock)" \
  -v "$DATA:$DATA" -w "$DATA" \
  -p 127.0.0.1:8765:8765 \
  reprolab:local
```

- The image runs `reprolab serve --host 0.0.0.0 --allow-remote` (needed inside the container), and
  `-p 127.0.0.1:8765:8765` keeps the port reachable **only from the host**. Never use `-p 8765:8765`
  without the `127.0.0.1:` prefix — that publishes the server on all interfaces.
- Open the URL with `?token=...` from the container log (`docker logs <container>`); the token
  changes on every container start.
- The browser's `Host` must be allowed. With `-p 127.0.0.1:8765:8765` the default list works. If you
  publish another host port (e.g. `-p 127.0.0.1:9000:8765`) or use a host name, append the matching
  value: `... reprolab:local serve --host 0.0.0.0 --allow-remote --allowed-host localhost:9000
  --allowed-host 127.0.0.1:9000`.
- `--group-add` gives the unprivileged `reprolab` user access to the socket. On Docker Desktop the
  socket belongs to group `0`: use `--group-add 0`.
- CLI mode: append arguments, e.g. `... reprolab:local run --repo https://github.com/Tiiiger/SGC`.
- Security trade-off of the socket mount: see [SECURITY.md](SECURITY.md#docker-socket-mount).

## 11. Developer install

```bash
git clone https://github.com/nuraxcc/ReproLab && cd ReproLab
python -m venv .venv
source .venv/bin/activate            # Windows: .\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
ruff check . && ruff format --check . && mypy src tests && pytest
```

### Installed mode vs. source checkout

The wheel ships the UI and the benchmark list as package data under `reprolab/_data/`
(`demo/*.html`, `benchmarks/*.yaml`, see `[tool.hatch.build.targets.wheel.force-include]` in
`pyproject.toml`). Editable installs do not copy them, so the code looks in `reprolab/_data/` first
and falls back to the repository root. When adding a new file to `demo/` that the server must serve,
add it to `force-include` as well.
