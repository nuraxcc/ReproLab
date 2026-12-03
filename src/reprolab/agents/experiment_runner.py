"""Experiment Runner: smoke run, then the full experiment in the sandbox; metrics from stdout.

Command choice (contract v2): `RunInput.command` -> the benchmark entry's command (preferring
the RepoSpec command with the same argv, it carries the README workdir) -> `RepoSpec.commands[0]`.

Execution: the command runs in the built image without network. Output goes to a file in a
dedicated host directory bind-mounted to `/workspace/out` (`runs/<id>/out/`), so a background
thread can stream it into the trace as batched `experiment_log` events and the full log is
kept as `runs/<id>/experiment.log`. The command is wrapped in `sh -c` only to `cd` and
redirect; the argv itself is passed as positional parameters, never interpolated into a shell.

Smoke run = the same command with a short timeout: exit 0 or "still running at the timeout"
(a training job that started fine) counts as smoke_ok (L3). Full run: completed = exit 0 (L4),
timed_out -> budget_scaled (the validator treats such claims as partial, not fail).

Metrics: for every claim with a `pattern`, the last line-wise match in the output times `scale`
(user-supplied regexes run in a killable subprocess with a timeout, see `find_last_match`).
"""

import json
import math
import os
import posixpath
import re
import shlex
import stat
import subprocess
import sys
import threading
import time
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, BinaryIO

from reprolab.agents.data_prep import (
    DataPrepError,
    copy_in_commands,
    data_items,
    prepare_data,
    shared_cache_dir,
    target_dir,
)
from reprolab.agents.paper_parser import find_benchmark_entry
from reprolab.sandbox import ExecResult, Sandbox
from reprolab.sandbox.base import tail
from reprolab.schemas import Claim, RunCommand, RunResult
from reprolab.state import RunState
from reprolab.tracing import Tracer

if TYPE_CHECKING:  # reprolab.llm импортирует reprolab.agents — без цикла на рантайме
    from reprolab.llm import LLMComponents

CONTAINER_OUT = "/workspace/out"
CONTAINER_REPO = "/workspace/repo"
SMOKE_TIMEOUT_S = 60.0
# smoke-таймаут засчитывается как успех, только если окно было не короче этого
SMOKE_MIN_OK_S = 30.0
GPU_PROBE_TIMEOUT_S = 60.0
LOG_BATCH_LINES = 20
LOG_INTERVAL_S = 1.0
# метрики ищем в последних мегабайтах лога: итоговые числа печатаются в конце
METRICS_SCAN_BYTES = 4_000_000
STDOUT_TAIL_CHARS = 2000
# разные команды для разных claims (cora/citeseer/pubmed) — не больше стольких прогонов
MAX_JOBS = 6
# меньше этого остатка бюджета следующую команду не запускаем
MIN_JOB_TIME_S = 10.0
# Research Protocol: каждая команда повторяется, сравнивается среднее
DEFAULT_REPEATS = 5
MAX_REPEATS = 10
# защита от ReDoS: паттерн применяется построчно к хвосту вывода, с лимитом времени
MATCH_MAX_LINES = 5000
MATCH_MAX_LINE_CHARS = 2000
MATCH_TIMEOUT_S = 5.0
# сколько лога эксперимента сохраняем в runs/<id>/experiment.log
LOG_MAX_BYTES = 20_000_000
# защита хоста от вывода контейнера: в трассу идёт ограниченная выжимка, полный лог — на диске
LOG_PARTIAL_MAX_BYTES = 64 * 1024
LOG_LINE_MAX_CHARS = 2000
LOG_MAX_EVENTS = 5000
LOG_LINE_TRUNCATED = " [reprolab: line truncated]"


class ExperimentError(RuntimeError):
    """Run failed; `state` carries the partial result (orchestrator keeps it)."""

    def __init__(self, message: str, state: RunState) -> None:
        super().__init__(message)
        self.state = state


@dataclass(frozen=True)
class Selected:
    command: list[str]
    workdir: str | None
    source: str


@dataclass
class Job:
    """One distinct command and the claims it should reproduce."""

    command: list[str]
    workdir: str | None
    source: str
    claims: list[Claim] = field(default_factory=list)


@dataclass
class _LogBudget:
    """`experiment_log` events left for the whole run (shared by all streamers)."""

    events_left: int = LOG_MAX_EVENTS
    truncated: bool = False


@dataclass(frozen=True)
class _JobContext:
    image: str
    out_dir: Path
    run_dir: Path
    network: bool
    setup: list[str]
    data: list[str]
    deadline: float
    repeats: int = 1
    jobs: int = 1  # сколько команд делят бюджет
    log_budget: _LogBudget = field(default_factory=_LogBudget)


def is_deterministic(values: dict[str, list[float]]) -> bool:
    """True if every claim that was found has >= 2 values and they are all identical.

    A claim seen in only one run proves nothing (values from different runs must not count
    as "two identical runs").
    """
    filled = [v for v in values.values() if v]
    return bool(filled) and all(len(v) >= 2 and len(set(v)) == 1 for v in filled)


def resolve_repeats(state: RunState, benchmark: dict[str, Any] | None) -> int:
    """RunInput.repeats, else the benchmark entry's `repeats:`, else DEFAULT_REPEATS (1..10)."""
    value: Any = state.input.repeats
    if value is None and benchmark is not None:
        value = benchmark.get("repeats")
    if not isinstance(value, int) or isinstance(value, bool):
        value = DEFAULT_REPEATS
    return int(min(max(value, 1), MAX_REPEATS))


def plan_jobs(default: Selected | None, claims: Sequence[Claim]) -> tuple[list[Job], list[str]]:
    """Group claims by command: a claim's own command, else the default one.

    Each distinct (command, workdir) runs once. The default job is kept only if some claim uses
    it or there is nothing else to run. Returns (jobs, ids of claims over the MAX_JOBS cap).
    """
    jobs: dict[tuple[tuple[str, ...], str | None], Job] = {}
    default_key = None
    if default is not None:
        default_key = (tuple(default.command), default.workdir)
        jobs[default_key] = Job(list(default.command), default.workdir, default.source)
    skipped: list[str] = []
    for claim in claims:
        if claim.command:
            key = (tuple(claim.command), claim.workdir)
        elif default_key is not None:
            key = default_key
        else:
            continue
        job = jobs.get(key)
        if job is None:
            if len(jobs) >= MAX_JOBS:
                skipped.append(claim.id)
                continue
            job = jobs[key] = Job(list(key[0]), claim.workdir, "claim")
        job.claims.append(claim)
    result = list(jobs.values())
    if default_key is not None and len(result) > 1 and not jobs[default_key].claims:
        result = [job for job in result if job is not jobs[default_key]]
    return result, skipped


def container_pythonpath(workdir: str | None) -> list[str]:
    """Import roots for authors' packages that README installs via `setup.py install`.

    We never run packaging steps on the author's code, so `from gcn.utils import *` only works
    if the repo root (and `src/`, and the workdir) are on PYTHONPATH.
    """
    paths = [CONTAINER_REPO, f"{CONTAINER_REPO}/src"]
    if workdir:
        joined = posixpath.normpath(posixpath.join(CONTAINER_REPO, workdir.replace("\\", "/")))
        if joined.startswith(f"{CONTAINER_REPO}/") and joined not in paths:
            paths.append(joined)
    return paths


def wrap_command(
    argv: Sequence[str],
    workdir: str | None,
    log_file: str | None,
    *,
    pythonpath: Sequence[str] = (),
    setup: Sequence[str] = (),
) -> list[str]:
    """`sh -c` wrapper: PYTHONPATH, optional `cd <workdir>`, redirect; argv stays argv."""
    if not argv:
        raise ValueError("empty command")
    script = 'exec "$@"'
    if log_file is not None:
        script += f" > {shlex.quote(log_file)} 2>&1"
    if workdir:
        script = f"cd {shlex.quote(workdir)} && {script}"
    # setup — уже экранированные фрагменты (копирование данных), выполняются из корня репо
    for fragment in reversed(setup):
        script = f"{fragment} && {script}"
    if pythonpath:
        value = shlex.quote(":".join(pythonpath))
        script = f'export PYTHONPATH={value}"${{PYTHONPATH:+:$PYTHONPATH}}" && {script}'
    return ["sh", "-c", script, "sh", *argv]


def select_command(state: RunState, benchmark: dict[str, Any] | None) -> Selected | None:
    inp = state.input
    if inp.command:
        return Selected(list(inp.command), inp.workdir, "user")
    repo_commands: list[RunCommand] = state.repo.commands if state.repo else []
    bench_cmd = benchmark.get("command") if benchmark else None
    if isinstance(bench_cmd, list) and bench_cmd and all(isinstance(a, str) for a in bench_cmd):
        bench_workdir = benchmark.get("workdir") if benchmark else None
        for rc in repo_commands:
            if rc.command == bench_cmd:
                return Selected(list(rc.command), rc.workdir or _str(bench_workdir), "benchmark")
        return Selected(list(bench_cmd), _str(bench_workdir), "benchmark")
    if repo_commands:
        return Selected(list(repo_commands[0].command), repo_commands[0].workdir, "repo")
    return None


# Паттерны claims приходят от пользователя: катастрофический backtracking (`(a+)+$`) в `re`
# нельзя прервать изнутри процесса (движок держит GIL), поэтому поиск идёт в отдельном
# изолированном интерпретаторе, который убивается по таймауту.
_MATCH_SCRIPT = """
import json, re, sys
req = json.load(sys.stdin)
regex = re.compile(req["pattern"])
for line in reversed(req["lines"]):
    found = None
    for found in regex.finditer(line):
        pass
    if found is not None:
        json.dump({"raw": found.group(1), "line": line}, sys.stdout)
        break
"""


@dataclass(frozen=True)
class PatternMatch:
    raw: str | None = None
    line: str | None = None
    error: str | None = None


def candidate_lines(text: str) -> list[str]:
    """Last `MATCH_MAX_LINES` lines of output, without lines longer than `MATCH_MAX_LINE_CHARS`."""
    # splitlines режет и по CR (прогресс-бары tqdm)
    lines = text.splitlines()[-MATCH_MAX_LINES:]
    return [line for line in lines if line.strip() and len(line) <= MATCH_MAX_LINE_CHARS]


def find_last_match(
    pattern: str, lines: Sequence[str], timeout_s: float = MATCH_TIMEOUT_S
) -> PatternMatch:
    """Last line-wise match of `pattern` (group 1), computed in a killable subprocess."""
    try:
        regex = re.compile(pattern)
    except re.error as exc:
        return PatternMatch(error=f"invalid pattern: {exc.msg}")
    if regex.groups != 1:
        return PatternMatch(error=f"pattern must have exactly 1 group, got {regex.groups}")
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-S", "-c", _MATCH_SCRIPT],
            input=json.dumps({"pattern": pattern, "lines": list(lines)}),
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=timeout_s,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return PatternMatch(error=f"pattern matching timed out after {timeout_s:g}s")
    except OSError as exc:
        return PatternMatch(error=f"pattern matcher failed to start: {exc}")
    if proc.returncode != 0:
        return PatternMatch(error=f"pattern matcher failed: {_last_line(proc.stderr)}")
    if not proc.stdout.strip():
        return PatternMatch()
    data = json.loads(proc.stdout)
    return PatternMatch(raw=data.get("raw"), line=data.get("line"))


def summarize(values: Sequence[float]) -> dict[str, float | int | None]:
    """n, mean, sample std (n-1) and standard error; std/se are None for a single value."""
    n = len(values)
    mean = sum(values) / n
    if n < 2:
        return {"n": n, "mean": round(mean, 6), "std": None, "se": None}
    std = math.sqrt(sum((v - mean) ** 2 for v in values) / (n - 1))
    return {
        "n": n,
        "mean": round(mean, 6),
        "std": round(std, 6),
        "se": round(std / math.sqrt(n), 6),
    }


def extract_metrics(
    text: str,
    claims: Sequence[Claim],
    tracer: Tracer | None = None,
    agent: str = "",
    timeout_s: float = MATCH_TIMEOUT_S,
) -> dict[str, float]:
    """Last match of each claim pattern, multiplied by `scale`, keyed by the claim metric."""
    by_claim = extract_claim_values(text, claims, tracer, agent, timeout_s=timeout_s)
    return {c.metric: by_claim[c.id] for c in claims if c.metric and c.id in by_claim}


def extract_claim_values(
    text: str,
    claims: Sequence[Claim],
    tracer: Tracer | None = None,
    agent: str = "",
    *,
    timeout_s: float = MATCH_TIMEOUT_S,
    repeat: int | None = None,
) -> dict[str, float]:
    """Last match of each claim pattern × `scale`, keyed by claim id."""
    metrics: dict[str, float] = {}
    extra = {} if repeat is None else {"repeat": repeat}
    lines = candidate_lines(text)
    for claim in claims:
        if not claim.pattern or not claim.metric:
            continue
        found = find_last_match(claim.pattern, lines, timeout_s)
        value: float | None = None
        note = found.error
        if found.raw is not None:
            try:
                value = round(float(found.raw) * claim.scale, 6)
            except ValueError:
                note = f"captured text is not a number: {found.raw[:100]!r}"
            if value is not None and not math.isfinite(value):
                # nan/inf не сравнить с числом статьи, а в JSON это невалидный литерал
                value, note = None, f"non-finite value: {found.raw[:100]!r}"
        if value is None:
            if tracer is not None:
                tracer.emit(
                    agent,
                    "metric_not_found",
                    claim_id=claim.id,
                    metric=claim.metric,
                    note=note or "pattern did not match the run output",
                    **extra,
                )
            continue
        metrics[claim.id] = value
        if tracer is not None:
            tracer.emit(
                agent,
                "metric_found",
                claim_id=claim.id,
                metric=claim.metric,
                value=value,
                raw=found.raw,
                line=(found.line or "").strip()[:500],
                **extra,
            )
    return metrics


class _LogStreamer:
    """Background thread: new lines of a growing log file -> `experiment_log` events."""

    def __init__(
        self, path: Path, tracer: Tracer, agent: str, budget: _LogBudget | None = None
    ) -> None:
        self.path = path
        self.tracer = tracer
        self.agent = agent
        self.budget = budget if budget is not None else _LogBudget()
        self._offset = 0
        self._partial = b""
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def __enter__(self) -> "_LogStreamer":
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._stop.set()
        self._thread.join(timeout=10)
        self._flush(final=True)

    def _loop(self) -> None:
        while not self._stop.wait(LOG_INTERVAL_S):
            self._flush(final=False)

    def _flush(self, final: bool) -> None:
        if self.budget.truncated:
            return  # лимит событий исчерпан: файл дальше не читаем
        f = open_container_file(self.path)
        if f is None:
            return
        try:
            with f:
                f.seek(self._offset)
                chunk = f.read(1_000_000)
        except OSError:
            return
        self._offset += len(chunk)
        data = self._partial + chunk
        # tqdm и прогресс-бары пишут через \r — считаем это концом строки
        parts = data.replace(b"\r", b"\n").split(b"\n")
        self._partial = b"" if final else parts.pop()
        if len(self._partial) > LOG_PARTIAL_MAX_BYTES:
            # строка без конца растёт бесконечно — принудительно обрываем её
            parts.append(self._partial)
            self._partial = b""
        lines = [_clip_line(p.decode("utf-8", errors="replace")) for p in parts if p.strip()]
        if not lines:
            return
        if self.budget.events_left <= 0:
            self.budget.truncated = True
            self.tracer.emit(
                self.agent,
                "log_truncated",
                note=f"more than {LOG_MAX_EVENTS} experiment_log events; "
                "the full log is in the run directory",
            )
            return
        self.budget.events_left -= 1
        self.tracer.emit(self.agent, "experiment_log", lines=lines[-LOG_BATCH_LINES:])


class ExperimentRunner:
    name = "experiment_runner"

    def __init__(
        self,
        sandbox: Sandbox,
        *,
        gpu_sandbox: Sandbox | None = None,
        smoke_timeout_s: float = SMOKE_TIMEOUT_S,
        runs_dir: Path | None = None,
        workspace: Path = Path("workspace"),
        benchmarks_path: Path | None = None,
        llm: "LLMComponents | None" = None,
    ) -> None:
        self.sandbox = sandbox
        # необязательный LLM-слой (v2.2): только дополняет pattern/команды, не переопределяет
        self.llm = llm
        # тот же sandbox, но с `--gpus all`; используется, если проба GPU прошла
        self.gpu_sandbox = gpu_sandbox
        self.smoke_timeout_s = smoke_timeout_s
        self.runs_dir = runs_dir
        self.workspace = workspace
        self.benchmarks_path = benchmarks_path

    def run(self, state: RunState, tracer: Tracer) -> RunState:
        if self.llm is not None:
            self.llm.bind(tracer)
        env = state.env
        if env is None or not env.image:
            raise ValueError("EnvSpec.image is missing: the environment was not built")
        if not env.imports_ok:
            raise RuntimeError("environment incomplete: entrypoint imports fail (L2 not reached)")

        benchmark = find_benchmark_entry(state.input.repo_url, self.benchmarks_path)
        default = select_command(state, benchmark)
        state, default = self._apply_llm_mapping(state, default, tracer)
        claims = state.paper.claims if state.paper else []
        jobs, skipped = plan_jobs(default, claims)
        if not jobs:
            raise ValueError("no run command: none given, none in the benchmark list or README")
        for claim_id in skipped:
            tracer.emit(
                self.name,
                "claim_skipped",
                claim_id=claim_id,
                note=f"more than {MAX_JOBS} distinct commands; this claim is not run",
            )

        run_dir = self._run_dir(state, tracer)
        items, data_notes = data_items(state, benchmark)
        # с данными каталог /workspace/out — это кэш данных (в sandbox один bind mount)
        out_dir = self._cache_dir(state) if items else run_dir / "out"
        run_dir.mkdir(parents=True, exist_ok=True)
        out_dir.mkdir(parents=True, exist_ok=True)
        # пользователь контейнера (uid 1000) может не совпадать с uid хоста (CI: 1001)
        out_dir.chmod(0o777)
        network = state.input.allow_network_during_run
        if network:
            tracer.emit(
                self.name,
                "network_enabled",
                note="allow_network_during_run: the repository code runs WITH network access",
            )
        for note in data_notes:
            tracer.emit(self.name, "data_note", note=note)
        if items:
            try:
                prepare_data(
                    self.sandbox,
                    env.image,
                    items,
                    out_dir,
                    tracer,
                    self.name,
                    shared=shared_cache_dir(self.workspace),
                )
            except DataPrepError as exc:
                raise ExperimentError(str(exc), state) from None

        # один бюджет времени на все команды, по очереди
        budget = min(float(state.input.time_limit_s), state.input.gpu_budget_hours * 3600)
        deadline = time.monotonic() + budget
        ctx = _JobContext(
            image=env.image,
            out_dir=out_dir,
            run_dir=run_dir,
            network=network,
            setup=copy_in_commands(items),
            data=[target_dir(item) for item in items],
            deadline=deadline,
            repeats=resolve_repeats(state, benchmark),
            jobs=len(jobs),
        )
        results: list[RunResult] = []
        errors: list[str] = []
        for index, job in enumerate(jobs):
            remaining = deadline - time.monotonic()
            if remaining < MIN_JOB_TIME_S:
                tracer.emit(
                    self.name,
                    "experiment_skipped",
                    job=index,
                    command=job.command,
                    claim_ids=[c.id for c in job.claims],
                    note=f"time budget exhausted ({budget:.0f}s shared by {len(jobs)} commands)",
                )
                continue
            result, error = self._run_job(index, job, ctx, tracer)
            results.append(result)
            if error:
                errors.append(error)

        updated = state.model_copy(update={"runs": [*state.runs, *results]})
        if not any(r.smoke_ok for r in results):
            raise ExperimentError(errors[0] if errors else "no command was run", updated)
        if not any(r.completed or r.budget_scaled for r in results):
            raise ExperimentError(errors[-1] if errors else "no command completed", updated)
        return updated

    def _run_job(
        self, index: int, job: "Job", ctx: "_JobContext", tracer: Tracer
    ) -> tuple[RunResult, str | None]:
        """One smoke run, then up to `ctx.repeats` full runs of one distinct command.

        If the first full run's duration × remaining repeats does not fit into the shared
        budget, only as many repeats as fit are run (min 1) and the job is repeats_reduced
        (training itself is complete, so a miss stays a fail). Only a first full run cut by
        the time limit is budget_scaled; its printed metrics are kept and judged as partial.
        Returns (result, error or None).
        """
        suffix = "" if index == 0 else f"-{index + 1}"
        claim_ids = [c.id for c in job.claims]
        pythonpath = container_pythonpath(job.workdir)
        result = RunResult(command=job.command, repeats_requested=ctx.repeats)

        def wrapped(log_name: str) -> list[str]:
            return wrap_command(
                job.command,
                job.workdir,
                f"{CONTAINER_OUT}/{log_name}",
                pythonpath=pythonpath,
                setup=ctx.setup,
            )

        # GPU выбирается до smoke: код, требующий CUDA, иначе падает уже на smoke (INFRA, не автор)
        sandbox, gpu = self._pick_sandbox(ctx.image)

        # --- smoke ---
        tracer.emit(
            self.name,
            "smoke_started",
            command=job.command,
            workdir=job.workdir,
            source=job.source,
            job=index,
            claim_ids=claim_ids,
            gpu=gpu,
        )
        smoke_name = f"smoke{suffix}.log"
        smoke_timeout = min(self.smoke_timeout_s, max(1.0, ctx.deadline - time.monotonic()))
        smoke = sandbox.exec(
            ctx.image,
            wrapped(smoke_name),
            timeout=smoke_timeout,
            network=ctx.network,
            out_dir=ctx.out_dir,
        )
        smoke_text = _output(ctx.out_dir / smoke_name, smoke)
        # таймаут smoke = «код работает дольше smoke-окна» — это успех, только если окно было
        # полным (не урезано остатком бюджета) и программа что-то напечатала; иначе холодный
        # старт контейнера или долгие импорты дали бы L3 без единой строки вывода
        full_window = smoke_timeout >= min(self.smoke_timeout_s, SMOKE_MIN_OK_S)
        smoke_ok = smoke.exit_code == 0 or (
            smoke.timed_out and full_window and bool(smoke_text.strip())
        )
        tracer.emit(
            self.name,
            "smoke_finished",
            exit_code=None if smoke.timed_out else smoke.exit_code,
            duration_s=round(smoke.duration_s, 2),
            timed_out=smoke.timed_out,
            ok=smoke_ok,
            stdout_tail=tail(smoke_text, STDOUT_TAIL_CHARS),
            job=index,
        )
        result = result.model_copy(update={"smoke_ok": smoke_ok, "exit_code": smoke.exit_code})
        if not smoke_ok:
            return result, (
                f"smoke run failed with exit code {smoke.exit_code}: {_last_line(smoke_text)}"
            )

        # --- full runs (repeats) ---
        planned = ctx.repeats
        values: dict[str, list[float]] = {c.id: [] for c in job.claims}
        completed_runs = 0
        budget_scaled = False
        repeats_reduced = False
        deterministic = False
        gpu_seconds = 0.0
        last_exit: int | None = None
        error: str | None = None
        log_paths: list[str] = []
        repeat = 0
        while repeat < planned:
            remaining = ctx.deadline - time.monotonic()
            if repeat > 0 and remaining < MIN_JOB_TIME_S:
                repeats_reduced = True
                tracer.emit(
                    self.name,
                    "repeats_reduced",
                    job=index,
                    requested=ctx.repeats,
                    planned=completed_runs,
                    reason="time budget exhausted",
                )
                break
            if repeat == 0:
                # первый прогон берёт только свою долю: иначе первая команда съест весь бюджет,
                # а следующие не запустятся (их claims станут not_run вместо partial)
                share = remaining / max(1, ctx.jobs - index)
                time_limit = max(1.0, max(share, min(remaining, MIN_JOB_TIME_S)))
            else:
                time_limit = max(1.0, remaining)
            tracer.emit(
                self.name,
                "experiment_started",
                command=job.command,
                workdir=job.workdir,
                time_limit_s=round(time_limit, 1),
                gpu=gpu,
                pythonpath=":".join(pythonpath),
                network=ctx.network,
                data=ctx.data,
                job=index,
                claim_ids=claim_ids,
                repeat=repeat,
                repeats=planned,
            )
            log_name = (
                f"experiment{suffix}.log"
                if repeat == 0
                else f"experiment{suffix}-r{repeat + 1}.log"
            )
            log_path = ctx.out_dir / log_name
            log_path.unlink(missing_ok=True)
            with _LogStreamer(log_path, tracer, self.name, ctx.log_budget):
                full = sandbox.exec(
                    ctx.image,
                    wrapped(log_name),
                    timeout=time_limit,
                    network=ctx.network,
                    out_dir=ctx.out_dir,
                )
            text = _output(log_path, full)
            final_log = ctx.run_dir / log_name
            if not copy_log(log_path, final_log):
                final_log.write_text(text, encoding="utf-8")
            log_paths.append(str(final_log))
            gpu_seconds += full.duration_s if gpu else 0.0
            if completed_runs == 0:
                # итоговый код — от полного прогона; упавший повтор виден в его событии
                last_exit = full.exit_code
            completed = full.exit_code == 0 and not full.timed_out
            # первый прогон упёрся в лимит: берём то, что он успел напечатать (budget_scaled ->
            # вне допуска будет partial); при обрыве повтора значения не смешиваем с полными
            partial_ok = full.timed_out and completed_runs == 0
            found = (
                extract_claim_values(text, job.claims, tracer, self.name, repeat=repeat)
                if completed or partial_ok
                else {}
            )
            stop = {"stop_reason": full.stop_reason} if full.stop_reason == "output_limit" else {}
            tracer.emit(
                self.name,
                "experiment_finished",
                exit_code=None if full.timed_out else full.exit_code,
                duration_s=round(full.duration_s, 2),
                completed=completed,
                # как в RunResult: урезан только первый прогон, оборванный повтор — нет
                budget_scaled=partial_ok,
                timed_out=full.timed_out,
                metrics={c.metric: found[c.id] for c in job.claims if c.id in found and c.metric},
                log_path=str(final_log),
                job=index,
                repeat=repeat,
                **stop,
            )
            if full.timed_out:
                if partial_ok:
                    budget_scaled = True
                    for claim_id, value in found.items():
                        values[claim_id].append(value)
                else:
                    # полные прогоны уже есть — потерян только повтор
                    repeats_reduced = True
                    tracer.emit(
                        self.name,
                        "repeats_reduced",
                        job=index,
                        requested=ctx.repeats,
                        planned=completed_runs,
                        reason=f"repeat {repeat + 1} hit the time limit",
                    )
                break
            if not completed:
                error = f"experiment exited with code {full.exit_code}: {_last_line(text)}"
                if completed_runs > 0:
                    # упал повтор, полные прогоны уже есть: повторов меньше — это помечается
                    repeats_reduced = True
                    tracer.emit(
                        self.name,
                        "repeats_reduced",
                        job=index,
                        requested=ctx.repeats,
                        planned=completed_runs,
                        reason=f"repeat {repeat + 1} exited with code {full.exit_code}",
                    )
                break
            completed_runs += 1
            for claim_id, value in found.items():
                values[claim_id].append(value)
            if repeat == 0 and planned > 1:
                # сколько повторов влезает в долю бюджета этой команды: остаток делится
                # поровну с ещё не запущенными командами, иначе их первый прогон не влезет
                left = (ctx.deadline - time.monotonic()) / max(1, ctx.jobs - index)
                fit = int(left // max(full.duration_s, 0.001))
                if 1 + fit < planned:
                    planned = max(1, 1 + fit)
                    repeats_reduced = True
                    tracer.emit(
                        self.name,
                        "repeats_reduced",
                        job=index,
                        requested=ctx.repeats,
                        planned=planned,
                        first_run_s=round(full.duration_s, 2),
                        remaining_s=round(left, 1),
                    )
            if completed_runs == 2 and is_deterministic(values):
                # Research Protocol: 2 одинаковых прогона -> код детерминирован (фикс. seed),
                # дальнейшие повторы ничего не добавляют; вердикт и допуск не меняются
                deterministic = True
                if planned > 2:
                    tracer.emit(
                        self.name,
                        "repeats_reduced",
                        job=index,
                        requested=ctx.repeats,
                        planned=2,
                        reason="deterministic",
                    )
                    planned = 2
            repeat += 1

        summaries: dict[str, float] = {}
        for claim in job.claims:
            claim_values = values.get(claim.id) or []
            if not claim_values:
                continue
            stats = summarize(claim_values)
            tracer.emit(
                self.name,
                "metric_summary",
                claim_id=claim.id,
                values=claim_values,
                deterministic=deterministic,
                **stats,
            )
            if claim.metric:
                summaries[claim.metric] = float(stats["mean"] or 0.0)

        result = result.model_copy(
            update={
                "claim_ids": [c.id for c in job.claims if c.pattern and c.metric],
                "exit_code": last_exit,
                "completed": completed_runs > 0,
                "budget_scaled": budget_scaled,
                "repeats_reduced": repeats_reduced,
                "gpu_hours": gpu_seconds / 3600,
                "metrics": summaries,
                "claim_values": {k: v for k, v in values.items() if v},
                "repeats_done": completed_runs,
                "deterministic": deterministic,
                "log_path": log_paths[0] if log_paths else None,
            }
        )
        if completed_runs > 0:
            error = None  # часть повторов прошла — результат есть
        return result, error

    def _apply_llm_mapping(
        self, state: RunState, default: Selected | None, tracer: Tracer
    ) -> tuple[RunState, Selected | None]:
        """Optional LLM: fill missing patterns and, without a user command, missing commands.

        Never overrides user/benchmark patterns or commands (contract v2.2).
        """
        if self.llm is None or state.paper is None or state.repo is None:
            return state, default
        if state.input.command is not None:
            return state, default
        claims = state.paper.claims
        if not any(not c.pattern for c in claims) and default is not None:
            return state, default
        mapping = self.llm.mapper.propose(state.repo, claims, tracer=tracer)
        by_id = {p.claim_id: p for p in mapping.proposals}
        updated: list[Claim] = []
        for claim in claims:
            proposal = by_id.get(claim.id)
            if proposal is None or claim.pattern:
                updated.append(claim)
                continue
            changes: dict[str, Any] = {"pattern": proposal.pattern, "scale": proposal.scale}
            # своя команда claim или команда из benchmark/пользователя важнее предложения LLM
            if not claim.command and (default is None or default.source == "repo"):
                changes.update(command=list(proposal.command), workdir=proposal.workdir)
            updated.append(claim.model_copy(update=changes))
        if default is None and mapping.proposals:
            commands = Counter(
                (tuple(p.command), p.workdir) for p in mapping.proposals
            ).most_common(1)
            (command, workdir), _count = commands[0]
            default = Selected(list(command), workdir, "llm")
        paper = state.paper.model_copy(update={"claims": updated})
        return state.model_copy(update={"paper": paper}), default

    def _cache_dir(self, state: RunState) -> Path:
        return self.workspace / state.run_id / "data-cache"

    def _run_dir(self, state: RunState, tracer: Tracer) -> Path:
        if self.runs_dir is not None:
            return self.runs_dir / state.run_id
        if tracer.path is not None:
            return tracer.path.parent
        return self.workspace / state.run_id

    def _pick_sandbox(self, image: str) -> tuple[Sandbox, bool]:
        """GPU sandbox if `docker run --gpus all <image> true` works on this machine."""
        if self.gpu_sandbox is None:
            return self.sandbox, False
        probe = self.gpu_sandbox.exec(image, ["true"], timeout=GPU_PROBE_TIMEOUT_S, network=False)
        if probe.exit_code == 0 and not probe.timed_out:
            return self.gpu_sandbox, True
        return self.sandbox, False


def open_container_file(path: Path) -> BinaryIO | None:
    """Open a file the container wrote into the bind-mounted out dir, or None if it is unsafe.

    The container controls that directory: it may replace a log with a symlink to a host file
    (e.g. ~/.ssh/id_rsa). Only regular files inside the out dir are read, links are not
    followed (O_NOFOLLOW where available; on Windows an explicit symlink/resolve check).
    """
    try:
        if path.is_symlink():
            return None
        root = path.parent.resolve()
        if not path.resolve().is_relative_to(root):
            return None
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0))
    except OSError:
        return None
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            os.close(fd)
            return None
        return os.fdopen(fd, "rb")
    except OSError:
        os.close(fd)
        return None


def copy_log(source: Path, target: Path, limit: int = LOG_MAX_BYTES) -> bool:
    """Copy at most `limit` bytes of a container log via a safe fd; True if copied."""
    f = open_container_file(source)
    if f is None:
        return False
    with f, target.open("wb") as out:
        remaining = limit
        while remaining > 0:
            chunk = f.read(min(1_000_000, remaining))
            if not chunk:
                break
            out.write(chunk)
            remaining -= len(chunk)
        if f.read(1):
            out.write(f"\n[reprolab: log truncated at {limit} bytes]\n".encode())
    return True


def _output(log_path: Path, result: ExecResult) -> str:
    """Program output: the redirected log file, plus whatever reached stdout/stderr."""
    text = ""
    f = open_container_file(log_path)
    if f is not None:
        with f:
            f.seek(0, 2)
            size = f.tell()
            f.seek(max(0, size - METRICS_SCAN_BYTES))
            text = f.read().decode("utf-8", errors="replace")
    extra = "\n".join(s for s in (result.stdout_tail, result.stderr_tail) if s.strip())
    return f"{text}\n{extra}" if text and extra else text or extra


def _clip_line(line: str) -> str:
    if len(line) <= LOG_LINE_MAX_CHARS:
        return line
    return line[:LOG_LINE_MAX_CHARS] + LOG_LINE_TRUNCATED


def _last_line(text: str) -> str:
    lines = [line for line in text.strip().splitlines() if line.strip()]
    return lines[-1][:300] if lines else ""


def _str(value: Any) -> str | None:
    return str(value) if isinstance(value, str) and value else None
