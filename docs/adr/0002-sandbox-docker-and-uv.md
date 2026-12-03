# ADR-0002: Sandbox — Docker and uv, authors' sources untouched

- **Status:** accepted (refined by [ADR-0005](0005-sandbox-refinements.md))
- **Date:** 2026-11-25

## Context

The system executes untrusted code from repositories. It needs isolation, a repeatable dependency
install with fast retry loops, and honesty: if a repository is "fixed" by editing its sources, the
word "reproduced" loses its meaning. The ResearchEnvBench protocol does not allow modifying sources
either.

Options considered:

| Option | Pros | Cons |
|---|---|---|
| Docker + uv | isolation, CPU/GPU/RAM/time limits, fast resolve, convenient for retries | needs Docker, and the NVIDIA Container Toolkit for GPUs |
| conda | familiar in ML, manages native dependencies | slow resolve, weak isolation from the host |
| plain venv | simple | no isolation of third-party code, no limits |

## Decision

Docker + uv. Network is switched off after the dependencies are installed; there are no secrets
inside the container; resource limits apply. The Env Builder may create auxiliary files
(Dockerfile, lockfile, run configuration) but never changes tracked files of the authors'
repository.

## Consequences

- **Positive:** safety, repeatability, consistency with the ResearchEnvBench protocol.
- **Negative / risks:** repositories that need network at run time or unusual system dependencies
  will fail; Docker with a GPU needs setup on Windows.
- **Follow-up:** implement `src/reprolab/sandbox/`; check automatically that tracked files are
  unchanged; test that network is off.

## Note on the 0.1.0 implementation

Implemented in `src/reprolab/sandbox/docker.py`. Datasets that the code would download at run time
can be declared as `data:` items and are fetched by ReproLab's own script before the offline run
(see [CONTRACT-v2.md](../CONTRACT-v2.md), v2.1). The current security model is described in
[SECURITY.md](../SECURITY.md).
