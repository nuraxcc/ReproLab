# ADR-0005: Sandbox refinements — git-free snapshot, writable container copy, pinned uv

- **Status:** accepted (refines [ADR-0002](0002-sandbox-docker-and-uv.md), does not replace it)
- **Date:** 2026-11-25

## Context

A code review of the environment milestone found problems that ADR-0002 did not address directly:

- A token from the clone URL reached the container through `.git/config` (the `origin` entry), and
  also the trace and the report.
- The repository inside the container was not writable: authors' scripts that write checkpoints
  and logs next to themselves would fail for reasons unrelated to reproducibility.
- The uv version was not pinned and `docker run` could silently pull an image from the network, so
  a build attempt was not repeatable.

ADR-0002's rule "authors' sources are not modified" still holds: it is about the host clone and
the tracked files.

Options considered:

| Option | Pros | Cons |
|---|---|---|
| Copy the repository as is (with `.git`) | simple | `.git/config` with the remote and metadata ends up in the image |
| Snapshot without `.git` as a named build context, copied into the image with `--chown reprolab` | no remote leak; scripts can write next to themselves; host untouched | the tree is copied on every run |
| Read-only repository, writes only to `/workspace/out` | stricter isolation | authors' scripts that write next to themselves fail |

## Decision

- **Snapshot without `.git`.** The repository is copied once per run into
  `<workspace>/<run_id>/build/repo-snapshot/` (`shutil.copytree`, `symlinks=True`, `.git` ignored);
  all build attempts use it. It is passed as `docker build --build-context repo=<snapshot>` and
  copied with `COPY --from=repo --chown=reprolab:reprolab . /workspace/repo`.
- **Writable disposable copy.** Inside the container the repository belongs to the user `reprolab`
  (uid 1000). This is a deliberate departure from a read-only repository; the host clone does not
  change.
- **Output** goes through a bind mount `--mount type=bind,source=<out_dir>,target=/workspace/out`.
  Paths containing `,` or `"` are rejected because `--mount` parses its value as CSV.
- **Repeatable builds:** a pinned uv version (constant `UV_VERSION`), `docker run --pull=never`, and
  a `docker buildx version` check (named build contexts need buildx).
- **Secrets:** URLs with credentials are redacted (`reprolab.security.redact_url`); after cloning,
  `origin` is rewritten with the clean URL; no host environment variables are passed into the
  container.

## Consequences

- **Positive:** tokens and remotes do not reach the image, trace or report; authors' scripts work
  normally; build attempts are repeatable.
- **Negative / risks:** `copytree` on every run (cost grows with repository size); on Windows,
  symlinks may not copy without the right privileges, in which case the build fails with
  "failed to snapshot the repository". At the time of the decision this had not yet been verified
  on a real Docker Desktop.
- **Follow-up:** verify build-context paths, process-tree termination and `--mount` on Windows with
  Docker Desktop; measure the snapshot cost on real repositories.

## Note on the 0.1.0 implementation

The pilot ran on Windows 11 with Docker Desktop (WSL 2). The snapshot also skips secret-looking
files (`.env`, keys, credential files; see `SECRET_NAME_PATTERNS` in `sandbox/docker.py`), and uv
is taken from a pinned image (`ghcr.io/astral-sh/uv`, `UV_VERSION`).
