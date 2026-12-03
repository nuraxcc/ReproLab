# syntax=docker/dockerfile:1
# ReproLab itself in a container (the papers' code still runs in separate sandbox containers).
#
# Build:  docker build -t reprolab:local .
# Run:    see docs/INSTALL.md, "Docker image". The container drives the HOST Docker daemon
#         through the mounted socket — read docs/SECURITY.md before using it.

# Base images are literal (not ARG) so Dependabot can update them.
# --- build the wheel ---------------------------------------------------------------------
FROM python:3.12-slim-trixie AS build
WORKDIR /src
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
COPY demo ./demo
COPY benchmarks ./benchmarks
RUN pip wheel --no-cache-dir --wheel-dir /wheels .

# --- docker CLI + buildx (static binaries from the official image) ----------------------
FROM docker:29.10.1-cli AS dockercli

# --- runtime -----------------------------------------------------------------------------
FROM python:3.12-slim-trixie
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

RUN apt-get update \
    && apt-get install -y --no-install-recommends git ca-certificates \
    && rm -rf /var/lib/apt/lists/*

COPY --from=dockercli /usr/local/bin/docker /usr/local/bin/docker
COPY --from=dockercli /usr/local/libexec/docker/cli-plugins/docker-buildx /usr/local/libexec/docker/cli-plugins/docker-buildx

COPY --from=build /wheels /wheels
RUN pip install --no-cache-dir /wheels/*.whl && rm -rf /wheels

# Unprivileged user. Socket access is granted at run time with `--group-add <socket gid>`;
# note that access to the Docker socket is root-equivalent on the host anyway.
RUN useradd --create-home --uid 10001 reprolab
USER reprolab

# runs/ and workspace/ are created relative to the working directory. Mount a host directory
# at the SAME absolute path and pass it via -w, so the sandbox bind mounts resolve on the host.
WORKDIR /home/reprolab
EXPOSE 8765

ENTRYPOINT ["reprolab"]
# --allow-remote is needed only because 0.0.0.0 is the container side; publish the port on the
# host as 127.0.0.1:8765:8765 so it stays loopback-only.
CMD ["serve", "--host", "0.0.0.0", "--port", "8765", "--allow-remote"]
