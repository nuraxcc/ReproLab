# Security model

ReproLab downloads a third-party repository and **executes its code**. Treat every repository as
untrusted, including those of well-known authors: a malicious or simply careless `setup.py`,
`requirements.txt` or training script runs on your machine's Docker daemon.

## What ReproLab does to contain that code

| Measure | Details |
|---|---|
| Docker only | Repository code (install scripts, imports check, experiment) never runs on the host, only in sandbox containers built by ReproLab. |
| No network at run time | Network is available while dependencies are installed (`docker build`). The smoke test and the experiment run with `--network none`. |
| Reduced privileges | Sandbox containers run with `--cap-drop ALL`, `--security-opt no-new-privileges`, `--rm`, `--pull=never`, a PID limit (4096) and memory/CPU limits — by default `--memory 8g` and `--cpus <CPU count − 1>` (change with `reprolab run/serve --memory/--cpus`). Swap is capped too: `--memory-swap` is set equal to `--memory`, so a container cannot use swap beyond its memory limit. |
| No secrets inside | `ANTHROPIC_API_KEY` and all other host variables (tokens, cloud credentials) are not passed to sandbox containers. |
| Single output mount | Only a dedicated per-run output directory is bind-mounted; your home directory and the ReproLab source are not. |
| Authors' code is not modified | Fixes are applied through auxiliary files (pins, constraints), never by patching the authors' sources. |
| Clone without host-side hooks | The only step on the host that touches the repository is `git clone` (https or ssh only; no `http://` / `git://`). It runs with git-lfs smudging off (`filter.lfs.*` emptied, `GIT_LFS_SKIP_SMUDGE=1`), credential helpers cleared and prompts disabled, `protocol.file`/`protocol.ext` off and no submodules: a repository's `.lfsconfig` cannot make your machine fetch from an address it chooses or attach your Git credentials. LFS files stay pointers. |
| Local directories without secrets | `--repo <local dir>` copies only git-tracked files (the whole directory if it is not a git work tree), and never secret-looking files (`.env*`, `.netrc`, `*.pem`, `*.key`, SSH keys, `gha-creds-*.json`, `.aws/`, `.ssh/`, `.git-credentials`, `.pypirc`, `.docker/config.json`), even when committed. |
| Bounded output on the host | Lines without a newline are broken at 64 KiB, trace log lines are clipped to 2000 characters and capped at 5000 events per run; an offline run whose output directory grows by more than 5 GiB is stopped (`stop_reason: output_limit`). The lockfile export runs with the same memory/CPU limits, a 2 MB output cap, and keeps only `name==version` lines. |
| Commands are argv lists | Custom commands are passed as argument lists, never through a shell. |
| Data without author network | Datasets declared as `data:` (benchmark list or `RunInput.data`) are downloaded by ReproLab's own script in a separate prep container (`python -I`, cwd `/`, the repository is not importable). `url` items: https only, public DNS hosts (no IP literals / `localhost`), optional `sha256`, archive members checked against path traversal and links. |
| Wheel prefetch: pip never runs on the host | Before a build, ReproLab fills a shared wheel cache. Only requirement lines that match a strict PEP 508 grammar `name[extras] specifiers [; marker]` are considered: no URL / `@` / `://` / `git+`, no paths, no `${VAR}`, no inline or global options, no line breaks; everything else is installed only inside the build container. **Resolve:** `pip install --dry-run --prefer-binary --report` runs in a throwaway `python:X.Y-slim` container (`--read-only`, `--cap-drop ALL`, `no-new-privileges`, user `nobody`, memory/PID limits, no host environment). `--prefer-binary` rather than `--only-binary`: with wheels only, pip silently backtracks a package whose dependency is published only as an sdist to an old release, so the metadata hooks of such index sdists run inside this container and in the fallback `pip download` container (as they would in the build). Their staging and scratch dirs are host directories without a size cap, so such code can fill the host disk before the build starts (no worse than the build itself, but earlier); everything they write is treated as untrusted and only verified wheels leave staging. `--prefer-binary` still picks an older wheel over a newer sdist-only release of the same package; the network install would pick the newer one; the newer resolver pip it uses is installed with `--require-hashes` from sha256 values pinned in the source. **Download on the host:** the report is untrusted data — only https URLs on `files.pythonhosted.org` / `download.pytorch.org` / `download-r2.pytorch.org` (redirects too), wheel file names without path parts, a sha256 for every file, a 4 GiB size cap enforced while downloading, and a free-space floor. Files are written into a host-only directory (not the container's staging dir) and opened without following links. **Ingest:** each file is opened once (`O_NOFOLLOW`), hashed and copied through the same descriptor, and accepted only if its sha256 matches both the report and the index (PyPI JSON API / PyTorch index). The cache directory must belong to the current user; writers hold an OS file lock (released by the kernel if a run dies). |
| Shared dataset cache: trusted hashes | The prep container runs inside the env image, i.e. with the repository's attacker-chosen dependencies installed, **and with network**. Its `manifest.json` is therefore untrusted: torchvision files are copied into the host-wide cache only if the host recomputes an md5 that matches a constant table taken from torchvision's source (CIFAR10, CIFAR100, MNIST, FashionMNIST), and cache indexes are re-checked against that table on every read. `url` items are shared only under the `sha256` the user declared. |

### `--allow-network` / `allow_network_during_run`

Off by default. When on, the smoke run and the experiment run **with network access**: the
repository code can download anything, exfiltrate whatever is inside the container and reach
services on your network. Use it only for repositories you trust, and prefer declaring `data:`
items instead. The run trace records it (`network_enabled` event, `experiment_started.network`).
Over HTTP the field is accepted like any other `RunInput` field (token-protected `POST`).

## What it does NOT protect against

- **Install-time network.** During `docker build` the code can download anything and talk to the
  internet. Do not run ReproLab inside a network that trusts its own hosts (corporate LAN with
  open internal services) unless you accept that.
- **Container escapes.** Docker is not a VM. A kernel or runtime vulnerability can break out.
  For hostile code use a dedicated VM or machine.
- **Resource abuse.** A repository can mine crypto on your GPU within the time limit, or fill the
  disk during `docker build` (layers, build cache), during data preparation or a run with
  `--allow-network` (the 5 GiB output limit applies to offline runs only), or inside the
  container's own writable layer. Run images are deleted after each run; use
  `docker system df` / `docker builder prune` for the build cache.
- **Cross-run influence through the wheel cache.** Builds install offline from the shared cache,
  constrained to the versions the prefetch resolver chose for this run; when the resolve-only
  path fails, those versions come from what the fallback download fetched. A wheel another run
  put there is used only at the same version (always a genuine index wheel with a verified hash,
  never a modified file). Clear the cache (`reprolab cache --max-gb 0`) before a run that must
  not touch it at all.
- **Tag-pinned base images.** `python:X.Y-slim`, the uv image and the Docker CLI image are pinned
  by tag, not digest; a re-pushed tag changes the build environment.
- **Code from installed dependencies in the data prep container.** `python -I` keeps the
  repository off `sys.path`, but `.pth` files of packages installed during the build still run
  there, with network. Datasets that reach the shared cache are verified by hash (see above).
- **Paths in traces.** `trace.jsonl` / reports contain host paths (workspace, local repository).
  Review them before sharing; `scripts/export_demo_runs.py` shows how the demo traces were redacted.
- **Malicious results.** The report shows what the code printed. A repository can print fake numbers;
  L5 means "the output matched the paper", not "the paper is correct".

## Optional LLM layer (your own API key)

Disabled unless the `[llm]` extra is installed **and** you set your own `ANTHROPIC_API_KEY`
(environment or `.env`). Details in [LLM.md](LLM.md).

- **The key** is read from the environment / `.env` and handed only to the Anthropic SDK client on
  the host. It is never written to traces, reports, logs or exception messages, and never passed
  into sandbox containers (same rule as above). Errors from the API are recorded as a status code
  only, without the provider's message text.
- **What leaves your machine:** excerpts of the paper's LaTeX (tables with captions, sentences with
  numbers), up to ~8 KB of the README, the entrypoints' argparse options (flags, defaults, choices,
  help, extracted statically with `ast`), the claim list, and for the fixer the last ~6 KB of the
  build/import error plus the generated requirements list. The repository's code is never sent
  wholesale.
- **LLM output is untrusted data.** Proposed commands are argv lists validated like
  `RunInput.command` (≤ 20 args, ≤ 200 chars, no NUL), must start with `python` and point to a
  `.py` file (or, with `-m`, a module whose `.py` / `__main__.py`) that exists inside the repository; regexes must compile with exactly one capture group
  (≤ 200 chars); scale is one of 0.01 / 1 / 100. The fixer may only pin / unpin a package already in
  the requirements, add a package from the well-known allowlist (`py_imports`), or switch Python
  within the ladder; specifiers use the same grammar as the rule-based fixers. Nothing the model
  writes is run through a shell.
- **Prompt injection.** Paper and README text may contain instructions aimed at the model. The
  validation above bounds the damage to "a wrong command among existing scripts" or "a wrong pin",
  both of which still run only inside the sandbox. Extracted claim values must literally appear in
  the cited table, otherwise they are dropped.
- **Cost control:** at most 12 calls per run (the fixer at most 3), every call logged as `llm_call`
  with token counts.

## Live server (`reprolab serve`)

- Binds `127.0.0.1` by default. Non-loopback bind addresses are refused unless `--allow-remote`.
- **Per-launch token.** At start-up the server generates a random token
  (`secrets.token_urlsafe(24)`) and prints `http://127.0.0.1:<port>/?token=<token>`. Every `POST`
  (`/api/runs`, `/api/compare`) must carry it in the `X-ReproLab-Token` header, otherwise `403`.
  The browser UI reads it from `?token=`. Treat the printed URL like a password; the token is
  redacted from the server's access log. `--no-token` disables the check — tests/dev only.
  `GET` endpoints (run list, traces, reports) need no token: anyone who can reach the port can read
  them.
- **Host allow-list (DNS rebinding).** The `Host` header of *every* request must be one of
  `localhost`, `127.0.0.1`, `[::1]` on the server port, or a value given with `--allowed-host`
  (`name` or `name:port`, repeatable). This check is on **also with `--allow-remote`**: the bind
  address and the allowed host names are separate settings.
- **Origin check (CSRF).** `POST`s with an `Origin` that is not built from the allowed-host list are
  rejected. The list is never derived from the request's own `Host`.
- HTML pages are served with a strict `Content-Security-Policy` (`default-src 'none'`;
  scripts/styles only from the server itself plus inline, images from the server and `data:`,
  `connect-src 'self'`, `frame-ancestors 'none'`, `base-uri 'none'`, `form-action 'none'`; no
  third-party origins, so external fonts such as Google Fonts are not loaded) and
  `X-Frame-Options: DENY`; the report endpoint uses `default-src 'none'`.
- Other limits: repository URLs only from `github.com`, `gitlab.com`, `huggingface.co`; request
  bodies ≤ 64 KB; queue ≤ 10 runs; ≤ 32 concurrent event streams (`503` above); 30 s socket timeout.
- The token is not a substitute for real authentication on a shared network. Use `--allow-remote`
  only inside a container whose port is published on `127.0.0.1` (see below) or behind your own
  authenticating reverse proxy (then add its host name with `--allowed-host`).

## Docker socket mount

The ReproLab Docker image needs `-v /var/run/docker.sock:/var/run/docker.sock` to start sandboxes.

**Access to the Docker socket is equivalent to root on the host.** Anything that controls the
ReproLab container (a bug in ReproLab, or anyone who can reach its port and knows the token) can start a
privileged container, mount `/` of the host and take it over. The sandbox restrictions above apply
to the paper's code, not to ReproLab itself.

Mitigations if you use the image anyway:
- publish the port only on loopback: `-p 127.0.0.1:8765:8765`, never `-p 8765:8765`;
- run it on a dedicated VM / machine without other secrets;
- consider [rootless Docker](https://docs.docker.com/engine/security/rootless/) for the daemon;
- prefer `pipx install` on workstations — it needs no socket mount (ReproLab then runs as your user,
  which on Linux typically means membership in the `docker` group, with the same root-equivalence).

## Why there is no public hosted runner (yet)

A public "paste a GitHub URL, we reproduce it" service would execute arbitrary code from anyone on
our infrastructure. Before offering that we would need, at minimum: per-run VMs (Firecracker/gVisor)
instead of plain containers, egress filtering during the install phase, authentication with quotas
and abuse handling, GPU isolation between tenants, and a cost model. None of that exists today, so
ReproLab is local-first: you run it on hardware you control, and the GitHub Action runs it on
GitHub's ephemeral runners under your own account.

## Reporting a vulnerability

Please do not open a public issue. Use GitHub's private vulnerability reporting
("Security" tab → "Report a vulnerability") on `https://github.com/nuraxcc/ReproLab`.
