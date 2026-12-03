"""Command line interface: `reprolab run --repo ... --arxiv ...`."""

import json
import os
import re
import secrets
import shutil
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Any

import typer
from pydantic import ValidationError

from reprolab import __version__
from reprolab.orchestrator import Orchestrator
from reprolab.report import write_report
from reprolab.state import RunInput, RunState
from reprolab.tracing import Tracer

app = typer.Typer(help="ReproLab — autonomous ML research reproduction.", no_args_is_help=True)


DEFAULT_MEMORY = "8g"
DEFAULT_CPUS = float(max(1, (os.cpu_count() or 2) - 1))
_MEMORY_RE = re.compile(r"^[1-9][0-9]*(\.[0-9]+)?[bkmg]?$", re.IGNORECASE)


def _memory(value: str) -> str:
    if not _MEMORY_RE.match(value.strip()):
        raise typer.BadParameter("expected a Docker size like 8g, 512m")
    return value.strip().lower()


MemoryOption = Annotated[
    str,
    typer.Option(help="Container memory limit (docker --memory).", callback=_memory),
]
CpusOption = Annotated[
    float, typer.Option(help="Container CPU limit (docker --cpus).", min=0.1, max=1024)
]


class Mode(StrEnum):
    repair = "repair"
    naive = "naive"


CLAIMS_FILE_KEYS = ("claims", "command", "workdir", "data")


def load_claims_file(path: Path) -> dict[str, Any]:
    """claims.json: a list of ClaimInput objects, or {"claims": [...], "command": [...],
    "workdir": "..."} (all keys optional). Values are validated by RunInput."""
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise typer.BadParameter(f"cannot read {path}: {exc}", param_hint="--claims-file") from exc
    if isinstance(raw, list):
        return {"claims": raw}
    if isinstance(raw, dict):
        unknown = sorted(set(raw) - set(CLAIMS_FILE_KEYS))
        if unknown:
            raise typer.BadParameter(
                f"unknown keys: {', '.join(unknown)}", param_hint="--claims-file"
            )
        return {k: raw[k] for k in CLAIMS_FILE_KEYS if raw.get(k) is not None}
    raise typer.BadParameter(
        'expected a JSON list of claims or {"claims": [...]}', param_hint="--claims-file"
    )


def free_disk_gb(path: Path) -> float | None:
    """Free space of the disk holding `path` (its nearest existing parent), None if unknown."""
    probe = path.resolve()
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    try:
        return shutil.disk_usage(probe).free / 1024**3
    except OSError:
        return None


def execute_run(
    run_input: RunInput,
    *,
    out: Path,
    workspace: Path,
    memory: str,
    cpus: float,
    build_timeout: float = 3600.0,
    keep_images: bool = False,
    benchmarks_path: Path | None = None,
) -> tuple[RunState, Path, Path]:
    """The pipeline behind `reprolab run` (also used by `reprolab bench`).

    Writes trace.jsonl, report.json (if a report was produced) and report.html into
    `out/<run_id>/`. Raises RuntimeError if the pipeline cannot be built (bad limits/mode).
    """
    from reprolab.agents.env_builder import EnvBuilder
    from reprolab.sandbox.docker import remove_run_images
    from reprolab.server import build_agents

    suite: dict[str, Any] = {} if benchmarks_path is None else {"benchmarks_path": benchmarks_path}
    agents = build_agents(workspace, run_input.mode, memory=memory, cpus=cpus, **suite)
    for agent in agents:
        if isinstance(agent, EnvBuilder):
            agent.build_timeout_s = build_timeout
    state = RunState(input=run_input)
    run_dir = out / state.run_id
    tracer = Tracer(state.run_id, run_dir / "trace.jsonl")
    try:
        state = Orchestrator(agents).run(state, tracer)
        if state.report is not None:
            (run_dir / "report.json").write_text(
                state.report.model_dump_json(indent=2), encoding="utf-8"
            )
    finally:
        # HTML-отчёт пишем всегда, даже если оркестратор упал (по частичному trace);
        # сбой самого отчёта не должен скрыть исходную ошибку или потерять готовый результат
        html_path = run_dir / "report.html"
        try:
            html_path = write_report(run_dir)
        except Exception as exc:  # noqa: BLE001
            typer.echo(f"warning: HTML report not written: {type(exc).__name__}: {exc}", err=True)
        if not keep_images:
            # образ отчёту не нужен (пересобирается из кэша колёс), CUDA-образ ~9 ГБ
            remove_run_images(state.run_id)
    return state, run_dir, html_path


@app.command()
def run(
    repo: Annotated[
        str, typer.Option(help="Git URL of the paper's repository, or a local directory.")
    ],
    arxiv: Annotated[str | None, typer.Option(help="arXiv id, e.g. 1512.03385.")] = None,
    budget: Annotated[
        float,
        typer.Option(
            help="Overall wall-clock cap in hours for all experiment runs (GPU or CPU); "
            "the tighter of this and --time-limit applies."
        ),
    ] = 2.0,
    mode: Annotated[
        Mode, typer.Option(help="repair = full environment repair; naive = README baseline.")
    ] = Mode.repair,
    claims_file: Annotated[
        Path | None,
        typer.Option(help="JSON with claims (and optional command/workdir) to check."),
    ] = None,
    time_limit: Annotated[
        int, typer.Option(help="Experiment wall-clock cap, seconds.", min=60, max=7200)
    ] = 1800,
    out: Annotated[Path, typer.Option(help="Directory for traces and reports.")] = Path("runs"),
    workspace: Annotated[Path, typer.Option(help="Workspace for clones and builds.")] = Path(
        "workspace"
    ),
    memory: MemoryOption = DEFAULT_MEMORY,
    cpus: CpusOption = DEFAULT_CPUS,
    build_timeout: Annotated[
        int,
        typer.Option(help="Per-build timeout, seconds (incl. wheel prefetch).", min=60, max=21600),
    ] = 3600,
    repeats: Annotated[
        int | None,
        typer.Option(help="Full runs per command (1-10; default: benchmark or 5).", min=1, max=10),
    ] = None,
    keep_images: Annotated[
        bool,
        typer.Option(
            "--keep-images", help="Keep the run's Docker env images (deleted by default)."
        ),
    ] = False,
    allow_network: Annotated[
        bool,
        typer.Option(
            "--allow-network",
            help="Give the repository code network access during the run (trusted repos only).",
        ),
    ] = False,
) -> None:
    """Run the reproduction pipeline and write trace.jsonl, report.json and report.html.

    Exit code 0 whenever the pipeline completes (even if a stage failed — see the report);
    non-zero only for invalid input or internal errors.
    """
    # URL-правила сервера здесь не применяются: CLI может анализировать локальный каталог
    extra = load_claims_file(claims_file) if claims_file is not None else {}
    try:
        run_input = RunInput(
            repo_url=repo,
            arxiv_id=arxiv,
            gpu_budget_hours=budget,
            mode=mode.value,
            time_limit_s=time_limit,
            allow_network_during_run=allow_network,
            repeats=repeats,
            **extra,
        )
    except ValidationError as exc:
        typer.echo(f"invalid input: {exc}", err=True)
        raise typer.Exit(code=2) from None
    try:
        state, run_dir, html_path = execute_run(
            run_input,
            out=out,
            workspace=workspace,
            memory=memory,
            cpus=cpus,
            build_timeout=build_timeout,
            keep_images=keep_images,
        )
    except RuntimeError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=2) from None
    if state.report is None:
        typer.echo(f"internal error: no report produced; see {html_path}", err=True)
        raise typer.Exit(code=1)
    level = state.report.level_reached
    typer.echo(f"run:    {state.run_id}")
    typer.echo(f"mode:   {run_input.mode}")
    typer.echo(f"level:  {'none' if level is None else f'L{int(level)}'}")
    typer.echo(f"score:  {state.report.score.total:.2f}")
    if state.failed_stage:
        typer.echo(f"failed: {state.failed_stage} — {state.failure_reason}")
    typer.echo(f"output: {run_dir}")
    typer.echo(f"report: {html_path}")


@app.command()
def serve(
    port: Annotated[int, typer.Option(help="Port to listen on.", min=0, max=65535)] = 8765,
    host: Annotated[str, typer.Option(help="Interface to bind (loopback by default).")] = (
        "127.0.0.1"
    ),
    runs_dir: Annotated[Path, typer.Option(help="Directory for traces and reports.")] = Path(
        "runs"
    ),
    workspace: Annotated[Path, typer.Option(help="Workspace for clones and builds.")] = Path(
        "workspace"
    ),
    allow_remote: Annotated[
        bool, typer.Option(help="Allow binding a non-loopback host (token is still required).")
    ] = False,
    allowed_host: Annotated[
        list[str] | None,
        typer.Option(
            help="Extra Host value the browser uses (name or name:port), repeatable. "
            "localhost, 127.0.0.1 and [::1] on the server port are always allowed."
        ),
    ] = None,
    no_token: Annotated[
        bool, typer.Option(help="Disable the per-launch POST token (tests/dev only!).")
    ] = False,
    memory: MemoryOption = DEFAULT_MEMORY,
    cpus: CpusOption = DEFAULT_CPUS,
) -> None:
    """Start the local live server: browser UI starts runs and watches traces in real time."""
    from reprolab.server import is_loopback_host, make_server

    if not is_loopback_host(host):
        if not allow_remote:
            typer.echo(
                f"Refusing to bind non-loopback host {host!r}: the server has no authentication. "
                "Pass --allow-remote if you really mean it.",
                err=True,
            )
            raise typer.Exit(code=2)
        typer.echo(
            f"WARNING: binding {host!r}. Anyone who can reach this port can start runs "
            "of arbitrary repositories on this machine.",
            err=True,
        )
    token = None if no_token else secrets.token_urlsafe(24)
    try:
        server = make_server(
            host,
            port,
            runs_dir=runs_dir,
            workspace=workspace,
            allow_remote=allow_remote,
            allowed_hosts=allowed_host or (),
            token=token,
            memory=memory,
            cpus=cpus,
        )
    except ValueError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=2) from None
    # на 0.0.0.0 / :: браузер ходит через loopback
    shown = "127.0.0.1" if host in ("0.0.0.0", "::", "") else host
    shown = f"[{shown}]" if ":" in shown else shown
    query = f"?token={token}" if token else ""
    typer.echo(f"ReproLab live server: http://{shown}:{server.port}/{query}  (Ctrl+C to stop)")
    if token is None:
        typer.echo("WARNING: --no-token: any local page or process can start runs.", err=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        typer.echo("stopping")
    finally:
        server.server_close()


@app.command()
def version() -> None:
    """Print the version."""
    typer.echo(__version__)


@app.command()
def cache(
    workspace: Annotated[Path, typer.Option(help="Workspace whose wheel cache to use.")] = Path(
        "workspace"
    ),
    max_gb: Annotated[
        float | None,
        typer.Option(
            help="Delete least recently used wheels until each variant fits. "
            "Do not run it while a build or bench is running.",
            min=0,
        ),
    ] = None,
) -> None:
    """Show the wheel cache size per variant; with --max-gb, prune it."""
    from reprolab.sandbox.wheel_cache import WheelCache

    root = WheelCache(workspace.resolve().parent / "wheel-cache")
    for name in ("default", "cpu"):
        variant = root.variant(name)
        if max_gb is not None:
            removed = variant.prune(int(max_gb * 1024**3))
            if removed:
                typer.echo(f"{name}: removed {len(removed)} wheels")
        size = variant.size_bytes() if variant.wheels.is_dir() else 0
        typer.echo(f"{name}: {size / 1024**3:.2f} GB in {variant.wheels}")


_RUN_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")


def _run_dir(runs_dir: Path, run_id: str) -> Path:
    # run_id идёт в путь — только безопасное имя каталога, без '..' и разделителей
    if not _RUN_ID_RE.match(run_id) or ".." in run_id:
        raise typer.BadParameter(f"invalid run id: {run_id!r}", param_hint="RUN_ID")
    run_dir = runs_dir / run_id
    if not (run_dir / "trace.jsonl").is_file() and not (run_dir / "report.json").is_file():
        typer.echo(f"run not found: {run_dir}", err=True)
        raise typer.Exit(code=2)
    return run_dir


@app.command()
def bench(
    suite: Annotated[Path, typer.Option(help="Benchmark yaml (benchmarks/<file>.yaml).")],
    out: Annotated[Path, typer.Option(help="Results directory, e.g. results/<name>/.")],
    modes: Annotated[str, typer.Option(help="Comma-separated: naive,repair.")] = "naive,repair",
    repeat: Annotated[
        int,
        typer.Option(
            help="Runs per repo x mode. Statistics count one run per repo x mode (the lowest "
            "repeat finished in both modes); extra runs stay in runs.jsonl.",
            min=1,
            max=10,
        ),
    ] = 1,
    only: Annotated[str | None, typer.Option(help="Comma-separated suite ids to run.")] = None,
    resume: Annotated[bool, typer.Option(help="Skip (repo, mode, repeat) already done.")] = False,
    runs_dir: Annotated[Path, typer.Option(help="Directory for run traces.")] = Path("runs"),
    workspace: Annotated[Path, typer.Option(help="Workspace for clones and builds.")] = Path(
        "workspace"
    ),
    memory: MemoryOption = DEFAULT_MEMORY,
    cpus: CpusOption = DEFAULT_CPUS,
    skip_docker_check: Annotated[
        bool, typer.Option(help="Do not require a running Docker daemon (tests only).")
    ] = False,
    build_timeout: Annotated[
        int,
        typer.Option(
            help="Per-build timeout, seconds, same for every mode (incl. wheel prefetch).",
            min=60,
            max=21600,
        ),
    ] = 3600,
    keep_images: Annotated[
        bool,
        typer.Option(
            "--keep-images", help="Keep each run's Docker env images (deleted by default)."
        ),
    ] = False,
    min_free_gb: Annotated[
        float,
        typer.Option(
            help="Stop before a run if the workspace disk has less free space (GB); "
            "resume later with --resume.",
            min=0,
        ),
    ] = 15.0,
) -> None:
    """Run every suite repo x mode sequentially; records runs in <out>/runs.jsonl."""
    from reprolab.bench import BenchAborted, load_suite, run_suite

    mode_list = [m.strip() for m in modes.split(",") if m.strip()]
    bad = [m for m in mode_list if m not in ("naive", "repair")]
    if not mode_list or bad or len(set(mode_list)) != len(mode_list):
        raise typer.BadParameter("expected a list of naive/repair", param_hint="--modes")
    try:
        entries = load_suite(suite)
    except (OSError, ValueError) as exc:
        raise typer.BadParameter(str(exc), param_hint="--suite") from None
    if only:
        wanted = {x.strip() for x in only.split(",") if x.strip()}
        unknown = wanted - {e.id for e in entries}
        if unknown:
            raise typer.BadParameter(
                f"unknown ids: {', '.join(sorted(unknown))}", param_hint="--only"
            )
        entries = [e for e in entries if e.id in wanted]
    if not skip_docker_check:
        from reprolab.sandbox import DockerSandbox

        # без Docker каждый прогон упадёт на env_builder и испортит результаты ложными L0
        if not DockerSandbox().available():
            typer.echo(
                "Docker is not available: start Docker Desktop (or the daemon) and retry. "
                "No runs were recorded.",
                err=True,
            )
            raise typer.Exit(code=2)
    # агенты читают запись репо прямо из этого suite (claims со std и своими командами,
    # data:, repeats:) — тем же кодом, что и для встроенного ReproLab-Mini
    suite_path = suite.resolve()

    def run_fn(run_input: RunInput) -> tuple[str, Path, int | None]:
        from reprolab.sandbox import DockerSandbox

        # Docker мог упасть посреди bench: такие прогоны — сбой стенда, а не результат.
        # Пишем их как error, чтобы --resume их повторил, а не засчитал как L0
        if not skip_docker_check and not DockerSandbox().available():
            raise RuntimeError("Docker is not available (stopped during the bench)")
        # CUDA-сборка занимает ~10 ГБ: на заполненном диске прогон упал бы как INFRA
        free_gb = free_disk_gb(workspace)
        if free_gb is not None and free_gb < min_free_gb:
            raise BenchAborted(
                f"only {free_gb:.1f} GB free on the workspace disk (< {min_free_gb:g} GB); "
                "free space, then rerun with --resume"
            )
        state, run_dir, _html = execute_run(
            run_input,
            out=runs_dir,
            workspace=workspace,
            memory=memory,
            cpus=cpus,
            build_timeout=build_timeout,
            keep_images=keep_images,
            benchmarks_path=suite_path,
        )
        if state.report is None:
            raise RuntimeError(f"no report produced for {state.run_id}")
        if not skip_docker_check and not DockerSandbox().available():
            # Docker пропал во время прогона — его уровень ничего не говорит о репозитории
            exc = RuntimeError(f"Docker stopped during {state.run_id}; retry with --resume")
            exc.run_dir = run_dir  # type: ignore[attr-defined]
            raise exc
        level = state.report.level_reached
        return state.run_id, run_dir, None if level is None else int(level)

    try:
        records = run_suite(
            entries,
            mode_list,
            repeat,
            out,
            run_fn,
            resume=resume,
            echo=typer.echo,
        )
    except ValueError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=2) from None
    errors = sum(1 for r in records if r.get("status") != "finished")
    typer.echo(
        f"done: {len(records)} run(s), {errors} internal error(s); next: reprolab results {out}"
    )


@app.command("bench-import")
def bench_import(
    out: Annotated[Path, typer.Option(help="Results directory to create, e.g. results/pilot/.")],
    runs_dir: Annotated[Path, typer.Option(help="Existing run directories.")] = Path("runs"),
    suite: Annotated[
        Path | None, typer.Option(help="Benchmark yaml used to map repo URLs to ids.")
    ] = None,
) -> None:
    """Build runs.jsonl from existing finished runs (latest per repo and mode)."""
    from reprolab.agents.paper_parser import default_benchmarks_path
    from reprolab.bench import RUNS_FILE, import_runs, load_suite

    if (out / RUNS_FILE).exists():
        typer.echo(f"{out / RUNS_FILE} already exists", err=True)
        raise typer.Exit(code=2)
    suite_path = suite or default_benchmarks_path()
    entries = load_suite(suite_path) if suite_path.is_file() else []
    records = import_runs(runs_dir, out, entries)
    typer.echo(f"imported {len(records)} run(s) into {out / RUNS_FILE}")


@app.command()
def results(
    results_dir: Annotated[Path, typer.Argument(help="Results directory with runs.jsonl.")],
    seed: Annotated[int, typer.Option(help="Bootstrap seed.")] = 0,
) -> None:
    """Write summary.md, summary.csv and summary.json for a results directory."""
    from reprolab.bench import RUNS_FILE, write_results

    if not (results_dir / RUNS_FILE).is_file():
        typer.echo(f"no {RUNS_FILE} in {results_dir}", err=True)
        raise typer.Exit(code=2)
    res = write_results(results_dir, seed=seed)
    typer.echo(f"{res['n_repos']} repo(s), {res['n_runs']} run(s) -> {results_dir / 'summary.md'}")


@app.command("export-fix")
def export_fix_cmd(
    run_id: Annotated[str, typer.Argument(help="Run id, e.g. run-94b8dfa7.")],
    out: Annotated[Path, typer.Option(help="Output directory, e.g. fixes/<repo>/.")],
    runs_dir: Annotated[Path, typer.Option(help="Directory with run traces.")] = Path("runs"),
    root: Annotated[
        Path | None, typer.Option(help="Directory the run was started from (lockfile paths).")
    ] = None,
) -> None:
    """Write the files an author PR would contain. Never opens a PR itself."""
    from reprolab.fixexport import ExportError, export_fix

    run_dir = _run_dir(runs_dir, run_id)
    try:
        files = export_fix(run_dir, out, roots=[root or Path.cwd()])
    except ExportError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=2) from None
    for path in files:
        typer.echo(f"wrote {path}")
    typer.echo("Review PR_BODY.md; opening the pull request is up to you.")


@app.command()
def badge(
    run_id: Annotated[str, typer.Argument(help="Run id, e.g. run-94b8dfa7.")],
    out: Annotated[
        Path | None, typer.Option(help="Output JSON file (default: <run dir>/badge.json).")
    ] = None,
    runs_dir: Annotated[Path, typer.Option(help="Directory with run traces.")] = Path("runs"),
) -> None:
    """Write a shields.io endpoint badge JSON for a run."""
    from reprolab.fixexport import ExportError, badge_for_run

    run_dir = _run_dir(runs_dir, run_id)
    try:
        payload = badge_for_run(run_dir)
    except ExportError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=2) from None
    target = out or run_dir / "badge.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, ensure_ascii=False) + "\n", encoding="utf-8")
    typer.echo(f"{payload['message']} -> {target}")


if __name__ == "__main__":
    app()
