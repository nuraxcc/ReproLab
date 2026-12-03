import os
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import IO, Any

import pytest

from reprolab.agents.env_builder import (
    DOCKER_MISSING,
    EnvBuilder,
    EnvBuildError,
    choose_python_version,
    collect_requirements,
    entrypoint_imports,
    import_check_script,
    resolve_python_version,
)
from reprolab.agents.env_fixers import (
    DEFAULT_FIXERS,
    FixContext,
    downgrade_python_for_abi,
    parse_requirement,
    previous_python,
    relax_unavailable_pins,
    step_down_python,
    strip_buildkit_prefixes,
    unpin_torch_companions,
)
from reprolab.sandbox import BuildRequest, BuildResult, DockerSandbox, ExecResult
from reprolab.sandbox import docker as docker_mod
from reprolab.sandbox.docker import (
    UV_VERSION,
    build_command,
    image_tag,
    render_dockerfile,
    run_command,
)
from reprolab.schemas import RepoSpec
from reprolab.state import RunInput, RunState
from reprolab.tracing import Tracer

# --- realistic installer errors -------------------------------------------------------------

UV_NO_WHEEL = """\
  × No solution found when resolving dependencies:
  ╰─▶ Because torch==1.4.0 has no wheels with a matching Python ABI tag (e.g., `cp311`), we can
      conclude that torch==1.4.0 cannot be used.
      And because you require torch==1.4.0, we can conclude that your requirements are
      unsatisfiable.

      hint: You require CPython 3.11 (`cp311`), but we only found wheels for `torch` (v1.4.0)
      with the following Python ABI tags: `cp36m`, `cp37m`, `cp38`
"""

PIP_NO_DIST = (
    "ERROR: Could not find a version that satisfies the requirement tensorflow==1.15.5 "
    "(from versions: 2.12.0, 2.13.0)\n"
    "ERROR: No matching distribution found for tensorflow==1.15.5\n"
)

PIP_DIFFERENT_PYTHON = """\
ERROR: Package 'oldlib' requires a different Python: 3.11.9 not in '<3.10,>=3.6'
"""

UV_REQUIRES_PYTHON = """\
  × No solution found when resolving dependencies:
  ╰─▶ Because the current Python version (3.12.7) does not satisfy Python>=3.6,<3.12 and
      numba==0.56.4 depends on Python>=3.6,<3.12, we can conclude that numba==0.56.4 cannot be used.
"""

PIP_TORCH_CONFLICT = """\
ERROR: Cannot install torch==1.8.0 and torchvision==0.5.0 because these package versions have \
conflicting dependencies.

The conflict is caused by:
    The user requested torch==1.8.0
    torchvision 0.5.0 depends on torch==1.4.0

ERROR: ResolutionImpossible
"""

UNKNOWN_ERROR = "error: failed to solve: process did not complete successfully: exit code: 137"


def buildkit(step: int, text: str, ts: float = 3.1) -> str:
    """Wrap installer output the way `docker build --progress=plain` prints it."""
    lines = [f"#{step} [4/7] RUN uv pip install --system -r /opt/reprolab/requirements.txt"]
    lines += [f"#{step} {ts:.3f} {line}" for line in text.splitlines()]
    lines.append(f"#{step} ERROR: process did not complete successfully: exit code: 1")
    lines += ["------", " > [4/7] RUN uv pip install --system -r /opt/reprolab/requirements.txt:"]
    lines += [f"{ts:.3f} {line}" for line in text.splitlines()[-3:]]
    lines += [
        "------",
        "Dockerfile:5",
        ">>> RUN uv pip install --system -r /opt/reprolab/requirements.txt",
        'ERROR: failed to solve: process "/bin/sh -c uv pip install --system -r '
        '/opt/reprolab/requirements.txt" did not complete successfully: exit code: 1',
    ]
    return "\n".join(lines) + "\n"


BK_UV_NO_WHEEL = buildkit(8, UV_NO_WHEEL)
# та же ошибка, когда уже стоит python 3.8 (например, нет колеса под платформу)
BK_UV_NO_WHEEL_38 = buildkit(
    8,
    UV_NO_WHEEL.replace("`cp311`), we can", "`cp38`), we can").replace(
        "CPython 3.11 (`cp311`)", "CPython 3.8 (`cp38`)"
    ),
)
# на 3.7 ниже спускаться некуда: остаётся ослабить пин
BK_UV_NO_WHEEL_37 = buildkit(
    8,
    UV_NO_WHEEL.replace("`cp311`), we can", "`cp37m`), we can")
    .replace("CPython 3.11 (`cp311`)", "CPython 3.7 (`cp37m`)")
    .replace("`cp36m`, `cp37m`, `cp38`", "`cp27mu`, `cp35m`"),
)
BK_PIP_NO_DIST = buildkit(9, PIP_NO_DIST, ts=12.5)
BK_UV_REQUIRES_PYTHON = buildkit(7, UV_REQUIRES_PYTHON)
BK_TORCH_CONFLICT = buildkit(8, PIP_TORCH_CONFLICT)


# --- fakes ------------------------------------------------------------------------------------


class FakeSandbox:
    """Scripted sandbox: each build() pops the next scripted result."""

    def __init__(
        self,
        builds: Sequence[BuildResult],
        exec_result: ExecResult | None = None,
        available: bool = True,
    ) -> None:
        self.builds = list(builds)
        self.exec_result = exec_result or ExecResult(exit_code=0)
        self._available = available
        self.requests: list[BuildRequest] = []
        self.execs: list[tuple[str, list[str], bool]] = []

    def available(self) -> bool:
        return self._available

    def build(self, spec: BuildRequest) -> BuildResult:
        self.requests.append(spec)
        return self.builds.pop(0)

    def exec(
        self,
        env_id: str,
        cmd: list[str],
        timeout: float,
        network: bool = False,
        out_dir: Path | None = None,
    ) -> ExecResult:
        self.execs.append((env_id, cmd, network))
        return self.exec_result


def fail(error: str) -> BuildResult:
    return BuildResult(succeeded=False, stderr_tail=error)


def ok(env_id: str = "reprolab-env:run-test-a2") -> BuildResult:
    return BuildResult(succeeded=True, env_id=env_id, lockfile="lock.txt")


@pytest.fixture
def resnet_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "resnet-cifar10"
    (repo / "models").mkdir(parents=True)
    (repo / "models" / "__init__.py").write_text("", encoding="utf-8")
    (repo / "utils.py").write_text("", encoding="utf-8")
    (repo / "requirements.txt").write_text(
        "# training deps\ntorch==1.4.0\ntorchvision==0.5.0  # vision\nnumpy\n-e .\n",
        encoding="utf-8",
    )
    (repo / "trainer.py").write_text(
        "import os, sys\n"
        "import argparse\n"
        "import torch\n"
        "import torch.nn as nn\n"
        "from torchvision import datasets\n"
        "import numpy as np\n"
        "from models import resnet\n"
        "import utils\n"
        "from . import helpers\n"
        "try:\n"
        "    import wandb\n"
        "except ImportError:\n"
        "    wandb = None\n",
        encoding="utf-8",
    )
    return repo


def make_state(repo: Path, python_version: str | None = "3.11") -> RunState:
    return RunState(
        run_id="run-test",
        input=RunInput(repo_url="https://example.com/resnet-cifar10.git"),
        repo=RepoSpec(
            url="https://example.com/resnet-cifar10.git",
            entrypoints=["trainer.py"],
            dependency_files=["requirements.txt"],
            python_version=python_version,
            local_path=str(repo),
        ),
    )


def events(tracer: Tracer) -> list[str]:
    return [e["event"] for e in tracer.events]


# --- EnvBuilder -------------------------------------------------------------------------------


def test_demo_story_downgrade_python_then_imports_ok(resnet_repo: Path) -> None:
    sandbox = FakeSandbox([fail(BK_UV_NO_WHEEL), ok()])
    tracer = Tracer("t")

    state = EnvBuilder(sandbox).run(make_state(resnet_repo), tracer)

    env = state.env
    assert env is not None
    assert env.succeeded and env.retries == 1 and env.imports_ok
    assert env.image == "reprolab-env:run-test-a2"
    first, second = env.attempts
    assert not first.succeeded and first.error is not None and "torch==1.4.0" in first.error
    # префиксы BuildKit в отчёт не попадают
    assert "#8 3.100" not in first.error
    # авторский пин сохраняется: сначала меняем только python (cp38 есть у torch 1.4.0)
    assert second.python_version == "3.8"
    assert second.changes and "python 3.11 -> 3.8" in second.changes[0]
    reqs = ("torch==1.4.0", "torchvision==0.5.0", "numpy")
    assert sandbox.requests[0].requirements == reqs
    assert sandbox.requests[1].requirements == reqs
    assert sandbox.requests[1].python_version == "3.8"
    assert sandbox.requests[1].repo_path == resnet_repo

    env_id, cmd, network = sandbox.execs[0]
    assert env_id == env.image and network is False
    assert cmd[:2] == ["python", "-c"]
    assert "['numpy', 'torch', 'torchvision']" in cmd[2]

    ev = events(tracer)
    assert ev == [
        "requirements_parsed",
        "python_resolved",
        "attempt_started",
        "torch_variant",
        "attempt_failed",
        "fix_applied",
        "attempt_started",
        "env_ready",
        "imports_checked",
        # фаза 2: локальные модули точки входа (models.resnet, utils)
        "local_imports_checked",
    ]
    parsed = tracer.events[0]["data"]
    assert any("-e ." in n for n in parsed["notes"])


def test_demo_story_relaxes_pin_when_downgrade_is_not_enough(resnet_repo: Path) -> None:
    # пин ослабляется только на нижней ступени лестницы (3.7), до этого меняется лишь python
    sandbox = FakeSandbox(
        [fail(BK_UV_NO_WHEEL), fail(BK_UV_NO_WHEEL_38), fail(BK_UV_NO_WHEEL_37), ok()]
    )
    state = EnvBuilder(sandbox).run(make_state(resnet_repo), Tracer("t"))

    assert [r.python_version for r in sandbox.requests] == ["3.11", "3.8", "3.7", "3.7"]
    assert sandbox.requests[2].requirements == ("torch==1.4.0", "torchvision==0.5.0", "numpy")
    assert sandbox.requests[3].requirements == ("torch", "torchvision==0.5.0", "numpy")
    assert state.env is not None and state.env.retries == 3
    assert "torch==1.4.0 -> torch" in state.env.attempts[3].changes[0]


def test_python_step_down(resnet_repo: Path) -> None:
    sandbox = FakeSandbox([fail(PIP_DIFFERENT_PYTHON), fail(BK_UV_REQUIRES_PYTHON), ok()])
    state = EnvBuilder(sandbox).run(make_state(resnet_repo, "3.11"), Tracer("t"))

    assert [r.python_version for r in sandbox.requests] == ["3.11", "3.10", "3.9"]
    assert state.env is not None and state.env.retries == 2
    assert state.env.attempts[1].changes == [
        "python 3.11 -> 3.10: a dependency does not support this version"
    ]


def test_max_attempts_exhausted_keeps_attempts(resnet_repo: Path) -> None:
    sandbox = FakeSandbox([fail(PIP_DIFFERENT_PYTHON)] * 3)
    tracer = Tracer("t")

    with pytest.raises(EnvBuildError) as info:
        EnvBuilder(sandbox, max_attempts=3).run(make_state(resnet_repo, "3.12"), tracer)

    env = info.value.state.env
    assert env is not None and not env.succeeded and len(env.attempts) == 3
    assert "after 3 attempt(s)" in str(info.value)
    assert "attempts_exhausted" in events(tracer)
    assert sandbox.execs == []


def test_no_applicable_fix_stops_early(resnet_repo: Path) -> None:
    sandbox = FakeSandbox([fail(UNKNOWN_ERROR)])
    tracer = Tracer("t")
    with pytest.raises(EnvBuildError, match="exit code: 137"):
        EnvBuilder(sandbox).run(make_state(resnet_repo), tracer)
    assert len(sandbox.requests) == 1
    assert "no_fix_found" in events(tracer)


def test_same_configuration_not_retried(resnet_repo: Path) -> None:
    # фиксер предлагает уже упавшую конфигурацию — цикл должен остановиться
    def stubborn(ctx: FixContext) -> Any:
        from reprolab.agents.env_fixers import Fix

        return Fix(ctx.requirements, ctx.python_version, ("noop",))

    sandbox = FakeSandbox([fail(UNKNOWN_ERROR)])
    with pytest.raises(EnvBuildError):
        EnvBuilder(sandbox, fixers=[stubborn]).run(make_state(resnet_repo), Tracer("t"))
    assert len(sandbox.requests) == 1


def test_imports_failed(resnet_repo: Path) -> None:
    sandbox = FakeSandbox(
        [ok()],
        exec_result=ExecResult(exit_code=1, stdout_tail="torch: ImportError: libcuda.so\n"),
    )
    tracer = Tracer("t")
    state = EnvBuilder(sandbox).run(make_state(resnet_repo), tracer)
    assert state.env is not None and state.env.succeeded and not state.env.imports_ok
    checked = [e for e in tracer.events if e["event"] == "imports_checked"]
    assert checked[-1]["data"]["failed"] == ["torch: ImportError: libcuda.so"]
    # нативная библиотека: ни пакет, ни другой python не помогут — новых сборок нет
    assert len(sandbox.requests) == 1
    assert events(tracer)[-2:] == ["no_fix_found", "env_incomplete"]


def test_sandbox_unavailable(resnet_repo: Path) -> None:
    sandbox = FakeSandbox([], available=False)
    with pytest.raises(RuntimeError, match="Docker is not available"):
        EnvBuilder(sandbox).run(make_state(resnet_repo), Tracer("t"))
    assert "Docker Desktop" in DOCKER_MISSING


def test_missing_repo_path() -> None:
    state = RunState(input=RunInput(repo_url="x"), repo=RepoSpec(url="x"))
    with pytest.raises(ValueError, match="local_path"):
        EnvBuilder(FakeSandbox([])).run(state, Tracer("t"))


# --- requirements / imports parsing ---------------------------------------------------------


def test_collect_requirements_includes_one_level(tmp_path: Path) -> None:
    (tmp_path / "requirements.txt").write_text(
        "-r requirements-base.txt\n"
        "--extra-index-url https://download.pytorch.org/whl/cu118\n"
        "scipy>=1.5 ; python_version >= '3.8'\n"
        "-c constraints.txt\n"
        "--trusted-host example.com\n"
        "-r ../outside.txt\n",
        encoding="utf-8",
    )
    (tmp_path / "requirements-base.txt").write_text(
        "numpy==1.21.0\n-r requirements-deep.txt\n", encoding="utf-8"
    )
    lines, files, notes = collect_requirements(tmp_path, [])
    assert files == ["requirements.txt"]
    assert lines == (
        "numpy==1.21.0",
        "--extra-index-url https://download.pytorch.org/whl/cu118",
        "scipy>=1.5 ; python_version >= '3.8'",
    )
    joined = "\n".join(notes)
    assert "nested include ignored" in joined
    assert "constraints file ignored" in joined
    assert "unsupported option skipped: --trusted-host" in joined
    assert "included file not found: ../outside.txt" in joined


def test_collect_requirements_notes_unhandled_files(tmp_path: Path) -> None:
    lines, files, notes = collect_requirements(tmp_path, ["setup.py", "requirements.txt"])
    assert lines == () and files == ["requirements.txt"]
    assert "dependency file not handled yet: setup.py" in notes
    assert "requirements file not found: requirements.txt" in notes


def test_collect_requirements_selects_main_file(tmp_path: Path) -> None:
    for rel, body in {
        "requirements.txt": "numpy\n",
        "requirements-dev.txt": "pytest\n",
        "docs/requirements.txt": "sphinx\n",
        "examples/requirements.txt": "gradio\n",
    }.items():
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text(body, encoding="utf-8")
    deps = ["docs/requirements.txt", "examples/requirements.txt", "requirements-dev.txt"]
    lines, files, notes = collect_requirements(tmp_path, [*deps, "requirements.txt"])
    assert files == ["requirements.txt"] and lines == ("numpy",)
    for rel in deps:
        assert f"requirements file not installed (not the main one): {rel}" in notes


def test_collect_requirements_dir_layout_and_glob_fallback(tmp_path: Path) -> None:
    (tmp_path / "requirements").mkdir()
    (tmp_path / "requirements" / "base.txt").write_text("torch\n", encoding="utf-8")
    (tmp_path / "requirements" / "test.txt").write_text("pytest\n", encoding="utf-8")
    # dependency_files без requirements -> выбор через поиск по файловой системе
    lines, files, notes = collect_requirements(tmp_path, ["setup.py"])
    assert files == ["requirements/base.txt"] and lines == ("torch",)
    assert "requirements file not installed (not the main one): requirements/test.txt" in notes
    lines2, files2, _ = collect_requirements(
        tmp_path, ["requirements/base.txt", "requirements/test.txt"]
    )
    assert files2 == ["requirements/base.txt"] and lines2 == ("torch",)


def test_collect_requirements_skips_local_paths(tmp_path: Path) -> None:
    (tmp_path / "requirements.txt").write_text(
        ".\n./third_party/lib\nfile:///tmp/x.whl\nmylib @ file:///opt/mylib\n"
        "-f ./wheels\n--find-links https://data.pyg.org/whl/torch-2.0.0.html\n"
        "git+https://github.com/o/r.git@v1#egg=r\nnumpy\n",
        encoding="utf-8",
    )
    lines, _, notes = collect_requirements(tmp_path, ["requirements.txt"])
    assert lines == (
        "--find-links https://data.pyg.org/whl/torch-2.0.0.html",
        "git+https://github.com/o/r.git@v1#egg=r",
        "numpy",
    )
    assert sum("local path requirement skipped" in n for n in notes) == 5


def test_entrypoint_imports_filters_stdlib_local_optional(resnet_repo: Path) -> None:
    modules, notes = entrypoint_imports(
        resnet_repo, ["trainer.py --epochs 1", "missing.py", "-m x"]
    )
    assert modules == ["numpy", "torch", "torchvision"]
    assert any("entrypoint not found" in n for n in notes)
    assert any("not a .py file" in n for n in notes)


def test_entrypoint_python2_syntax_is_noted(tmp_path: Path) -> None:
    (tmp_path / "old.py").write_text('print "hello"\n', encoding="utf-8")
    modules, notes = entrypoint_imports(tmp_path, ["old.py"])
    assert modules == [] and "cannot parse old.py" in notes[0]


def test_entrypoint_imports_skip_type_checking(tmp_path: Path) -> None:
    (tmp_path / "main.py").write_text(
        "import typing\nfrom typing import TYPE_CHECKING\nimport numpy\n"
        "if TYPE_CHECKING:\n    import pandas\n"
        "if typing.TYPE_CHECKING:\n    from polars import DataFrame\n"
        "else:\n    import scipy\n",
        encoding="utf-8",
    )
    modules, _ = entrypoint_imports(tmp_path, ["main.py"])
    assert modules == ["numpy", "scipy"]


def test_import_check_script_runs_locally() -> None:
    script = import_check_script(["json", "definitely_missing_module_xyz"])
    proc = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, timeout=30, check=False
    )
    assert proc.returncode == 1
    assert proc.stdout.strip().startswith("definitely_missing_module_xyz: ModuleNotFoundError")
    with pytest.raises(ValueError):
        import_check_script(["os; rm -rf"])


@pytest.mark.parametrize(
    ("declared", "expected"),
    [
        (None, "3.11"),
        ("3.8.10", "3.8"),
        (">=3.8", "3.11"),
        (">=3.12", "3.12"),
        ("py3", "3.11"),
        (">=3.8,<3.11", "3.10"),
        ("<3.11,>=3.8", "3.10"),
        ("~=3.8.1", "3.8"),
        (">3.11", "3.12"),
        ("==3.9.*", "3.9"),
        (">=3.6", "3.11"),
        ("<=3.10", "3.10"),
        (">=3.9,!=3.11", "3.10"),
        ("^3.8", "3.11"),
        ("3.10.4", "3.10"),
    ],
)
def test_resolve_python_version(declared: str | None, expected: str) -> None:
    assert resolve_python_version(declared, "3.11") == expected


@pytest.mark.parametrize("declared", ["3.6", "==3.6.*", "<3.7", ">=2.7,<3.7"])
def test_python_below_37_is_clamped(declared: str) -> None:
    version, note = choose_python_version(declared, "3.11")
    assert version == "3.7" and note is not None and "clamped to 3.7" in note


@pytest.mark.parametrize("declared", ["3.7", "==3.7.*", "<3.8"])
def test_python_37_is_on_the_ladder(declared: str) -> None:
    assert choose_python_version(declared, "3.11") == ("3.7", None)


def test_python_unsatisfiable_or_unparsable_falls_back_with_note() -> None:
    assert choose_python_version(">=4", "3.11")[0] == "3.11"
    assert choose_python_version(">=4", "3.11")[1] is not None
    assert choose_python_version("py3", "3.11")[1] is not None
    assert choose_python_version(">=3.8", "3.11")[1] is None


# --- fixers -----------------------------------------------------------------------------------


def test_strip_buildkit_prefixes() -> None:
    text = "#8 [3/6] RUN uv pip install\n#8 3.100   × No solution\n0.512 tail line\nplain\n"
    assert strip_buildkit_prefixes(text) == (
        "[3/6] RUN uv pip install\n  × No solution\ntail line\nplain\n"
    )


def test_downgrade_python_for_abi_picks_highest_listed_tag() -> None:
    reqs = ("torch==1.4.0", "numpy==1.18.0")
    fix = downgrade_python_for_abi(FixContext(BK_UV_NO_WHEEL, reqs, "3.11"))
    assert fix is not None
    assert fix.python_version == "3.8" and fix.requirements == reqs
    # на 3.8: cp37m есть, 3.7 — нижняя ступень лестницы
    fix38 = downgrade_python_for_abi(FixContext(BK_UV_NO_WHEEL_38, reqs, "3.8"))
    assert fix38 is not None and fix38.python_version == "3.7"
    # на 3.7: cp35m/cp27mu старше лестницы — уступаем relax_unavailable_pins
    assert downgrade_python_for_abi(FixContext(BK_UV_NO_WHEEL_37, reqs, "3.7")) is None
    assert downgrade_python_for_abi(FixContext(BK_PIP_NO_DIST, reqs, "3.11")) is None


def test_downgrade_before_relax_in_default_order() -> None:
    names = [f.__name__ for f in DEFAULT_FIXERS]
    assert names.index("downgrade_python_for_abi") < names.index("relax_unavailable_pins")


def test_relax_uv_no_wheel() -> None:
    reqs = ("torch==1.4.0", "numpy==1.18.0")
    fix = relax_unavailable_pins(FixContext(BK_UV_NO_WHEEL_37, reqs, "3.7"))
    assert fix is not None
    assert fix.requirements == ("torch", "numpy==1.18.0")
    assert fix.python_version == "3.7"


def test_relax_never_fires_on_abi_mismatch_while_older_python_exists() -> None:
    reqs = ("torch==1.4.0", "numpy==1.18.0")
    assert relax_unavailable_pins(FixContext(BK_UV_NO_WHEEL, reqs, "3.11")) is None
    assert relax_unavailable_pins(FixContext(BK_UV_NO_WHEEL_38, reqs, "3.8")) is None


def test_relax_pip_no_distribution_keeps_extras_and_marker() -> None:
    reqs = ("tensorflow[and-cuda]==1.15.5 ; sys_platform == 'linux'",)
    fix = relax_unavailable_pins(FixContext(BK_PIP_NO_DIST, reqs, "3.11"))
    assert fix is not None
    assert fix.requirements == ("tensorflow[and-cuda] ; sys_platform == 'linux'",)


def test_relax_ignores_unpinned_and_unrelated() -> None:
    assert relax_unavailable_pins(FixContext(BK_PIP_NO_DIST, ("tensorflow>=1.15",), "3.11")) is None
    assert relax_unavailable_pins(FixContext(PIP_DIFFERENT_PYTHON, ("a==1",), "3.11")) is None


def test_step_down_python_texts() -> None:
    for error in (PIP_DIFFERENT_PYTHON, BK_UV_REQUIRES_PYTHON):
        fix = step_down_python(FixContext(error, ("x",), "3.12"))
        assert fix is not None and fix.python_version == "3.11"
    assert step_down_python(FixContext(PIP_DIFFERENT_PYTHON, (), "3.7")) is None
    # ABI-ошибка теперь тоже распознаётся как несовместимость с python
    abi = step_down_python(FixContext(BK_UV_NO_WHEEL, (), "3.11"))
    assert abi is not None and abi.python_version == "3.10"
    assert step_down_python(FixContext(BK_PIP_NO_DIST, (), "3.11")) is None
    assert previous_python("3.13") == "3.12"
    assert previous_python("3.7") is None


def test_unpin_torch_companions_from_conflict() -> None:
    reqs = ("torch==1.8.0", "torchvision==0.5.0", "torchaudio==0.8.0")
    fix = unpin_torch_companions(FixContext(BK_TORCH_CONFLICT, reqs, "3.9"))
    assert fix is not None
    # torchaudio 0.8 соответствует torch 1.8 и в ошибке не упомянут — не трогаем
    assert fix.requirements == ("torch==1.8.0", "torchvision", "torchaudio==0.8.0")


def test_unpin_torch_companions_by_table_and_noop() -> None:
    error = "Because torchvision==0.15.2 depends on torch==2.0.1 and you require torch==2.1.0 ..."
    reqs = ("torch==2.1.0", "torchvision==0.15.2")
    fix = unpin_torch_companions(FixContext(error, reqs, "3.11"))
    assert fix is not None and fix.requirements == ("torch==2.1.0", "torchvision")
    matching = ("torch==2.1.0", "torchvision==0.16.0")
    assert unpin_torch_companions(FixContext("torchvision failed", matching, "3.11")) is None


def test_parse_requirement() -> None:
    req = parse_requirement("Torch_Vision[extra]==0.5.0;python_version<'3.9'")
    assert req is not None
    assert req.key == "torch-vision" and req.pinned_version == "0.5.0"
    assert req.unpinned() == "Torch_Vision[extra] ; python_version<'3.9'"
    assert parse_requirement("--extra-index-url x") is None


# --- DockerSandbox (no docker calls) ----------------------------------------------------------


def test_render_dockerfile() -> None:
    text = render_dockerfile("3.11", has_requirements=True, has_repo=True)
    lines = text.splitlines()
    install = (
        "RUN --mount=type=cache,id=reprolab-uv,target=/root/.cache/uv sh /opt/reprolab/install.sh"
    )
    copy = "COPY --from=repo --chown=reprolab:reprolab . /workspace/repo"
    assert lines[0] == "FROM python:3.11-slim"
    # официальный бинарь uv вместо `pip install uv` (пакет uv требует python >= 3.8)
    assert f"COPY --from=ghcr.io/astral-sh/uv:{UV_VERSION} /uv /usr/local/bin/uv" in lines
    assert "pip install uv" not in text
    assert render_dockerfile("3.7", has_requirements=True, has_repo=False).startswith(
        "FROM python:3.7-slim"
    )
    assert install in lines and copy in lines
    assert lines.index(install) < lines.index(copy)
    # пользователь создаётся до COPY, иначе --chown не сработает
    user_line = next(i for i, line in enumerate(lines) if line.startswith("RUN useradd"))
    assert user_line < lines.index(copy)
    assert "USER reprolab" in lines
    assert "apt-get" not in text and ".git" not in text
    empty = render_dockerfile("3.9", has_requirements=False, has_repo=False)
    assert "sh /opt/reprolab/install.sh" not in empty
    # кэш uv только в cache mount, не в образе; UV_NO_CACHE больше не нужен
    assert "UV_NO_CACHE" not in text and "UV_LINK_MODE=copy" in text
    with pytest.raises(ValueError):
        render_dockerfile("3.11; rm -rf /", has_requirements=False, has_repo=False)


def test_render_dockerfile_installs_git_for_vcs_requirements() -> None:
    text = render_dockerfile("3.11", has_requirements=True, has_repo=False, install_git=True)
    lines = text.splitlines()
    apt = next(i for i, line in enumerate(lines) if "apt-get install" in line)
    assert "--no-install-recommends git" in lines[apt]
    assert apt < next(
        i for i, line in enumerate(lines) if "install.sh" in line and line.startswith("RUN")
    )
    assert docker_mod.needs_git(["git+https://github.com/o/r.git", "numpy"])
    assert not docker_mod.needs_git(["numpy"])


def test_docker_commands(tmp_path: Path) -> None:
    assert image_tag("Run_ABC/1", 2) == "reprolab-env:run_abc-1-a2"
    cmd = build_command("img:1", Path("ws/build"), Path("repo"))
    assert cmd[:2] == ["docker", "build"]
    assert cmd[cmd.index("--build-context") + 1] == f"repo={Path('repo')}"
    assert cmd[-1] == str(Path("ws/build"))

    run = run_command("img:1", ["python", "-c", "pass"], name="c1", gpus=True, memory="8g")
    assert run[:3] == ["docker", "run", "--rm"]
    assert "--pull=never" in run
    assert run[run.index("--network") + 1] == "none"
    assert run[run.index("--gpus") + 1] == "all"
    assert run[run.index("--memory") + 1] == "8g"
    assert run[-4:] == ["img:1", "python", "-c", "pass"]
    assert "-e" not in run and "--env" not in run and "--mount" not in run
    assert "--network" not in run_command("img:1", ["true"], name="c2", network=True)

    out = tmp_path / "out"
    mounted = run_command("img:1", ["true"], name="c3", out_dir=out)
    assert mounted[mounted.index("--mount") + 1] == (
        f"type=bind,source={out.resolve()},target=/workspace/out"
    )
    with pytest.raises(ValueError):
        run_command("img:1", ["true"], name="c4", out_dir=tmp_path / "a,b")


class FakeProcess:
    def __init__(self, pid: int, returncode: int, timeout: bool) -> None:
        self.pid = pid
        self.returncode = returncode
        self.timeout = timeout
        self.waits = 0

    def wait(self, timeout: float | None = None) -> int:
        self.waits += 1
        if self.timeout and self.waits == 1:
            assert timeout is not None
            raise subprocess.TimeoutExpired(["docker"], timeout)
        return self.returncode


class Script:
    """Scripted outcome of one spawned command."""

    def __init__(
        self,
        code: int = 0,
        stdout: str = "",
        stderr: str = "",
        *,
        timeout: bool = False,
        error: BaseException | None = None,
    ) -> None:
        self.code, self.stdout, self.stderr = code, stdout, stderr
        self.timeout, self.error = timeout, error


class FakePopen:
    """Popen factory: writes scripted output to the given files, records calls."""

    def __init__(self, scripts: Sequence[Script]) -> None:
        self.scripts = list(scripts)
        self.calls: list[list[str]] = []
        self.kwargs: list[dict[str, Any]] = []
        self.processes: list[FakeProcess] = []

    def __call__(self, args: list[str], **kwargs: Any) -> FakeProcess:
        self.calls.append(args)
        self.kwargs.append(kwargs)
        # вывод не идёт в pipe — только в файлы (иначе зависание на Windows)
        assert kwargs.get("stdout") is not subprocess.PIPE
        assert kwargs.get("stderr") is not subprocess.PIPE
        if args[0] == "taskkill":
            proc = FakeProcess(9999, 0, False)
            self.processes.append(proc)
            return proc
        script = self.scripts.pop(0)
        if script.error is not None:
            raise script.error
        out: IO[bytes] = kwargs["stdout"]
        out.write(script.stdout.encode())
        if kwargs["stderr"] is subprocess.STDOUT:
            out.write(script.stderr.encode())
        else:
            kwargs["stderr"].write(script.stderr.encode())
        proc = FakeProcess(1000 + len(self.calls), script.code, script.timeout)
        self.processes.append(proc)
        return proc


def make_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    (repo / ".git").mkdir(parents=True)
    (repo / ".git" / "config").write_text(
        '[remote "origin"]\n\turl = https://***@github.com/o/r.git\n', encoding="utf-8"
    )
    (repo / "train.py").write_text("x = 1\n", encoding="utf-8")
    return repo


def test_docker_sandbox_build_writes_context_outside_repo(tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    before = sorted(p.name for p in repo.iterdir())
    popen = FakePopen([Script(0, stdout="#1 DONE\n"), Script(0, stdout="numpy==1.26.4\n")])
    sandbox = DockerSandbox(tmp_path / "ws", popen=popen)

    result = sandbox.build(
        BuildRequest(
            run_id="run-1",
            attempt=1,
            python_version="3.11",
            requirements=("numpy",),
            repo_path=repo,
        )
    )

    assert result.succeeded and result.env_id == "reprolab-env:run-1-a1"
    build_dir = tmp_path / "ws" / "run-1" / "build" / "attempt-1"
    assert (build_dir / "requirements.txt").read_text(encoding="utf-8") == "numpy\n"
    assert (build_dir / "Dockerfile").is_file()
    assert (build_dir / "build.log").read_text(encoding="utf-8") == "#1 DONE\n"
    assert result.lockfile is not None
    assert Path(result.lockfile).read_text(encoding="utf-8") == "numpy==1.26.4\n"
    assert sorted(p.name for p in repo.iterdir()) == before
    build_args = popen.calls[0]
    assert build_args[:2] == ["docker", "build"]
    assert popen.kwargs[0]["stderr"] is subprocess.STDOUT
    assert "--network" in popen.calls[1] and "--pull=never" in popen.calls[1]


def test_build_context_excludes_git_dir(tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    popen = FakePopen([Script(1, stderr="boom"), Script(1, stderr="boom")])
    sandbox = DockerSandbox(tmp_path / "ws", popen=popen)
    for attempt in (1, 2):
        sandbox.build(
            BuildRequest(run_id="r", attempt=attempt, python_version="3.11", repo_path=repo)
        )

    snapshot = tmp_path / "ws" / "r" / "build" / "repo-snapshot"
    contexts = [c[c.index("--build-context") + 1] for c in popen.calls]
    # обе попытки используют один снимок без .git, а не сам клон
    assert contexts == [f"repo={snapshot}"] * 2
    assert (snapshot / "train.py").is_file()
    assert not (snapshot / ".git").exists()
    assert (repo / ".git" / "config").is_file()


def test_docker_sandbox_build_failure_and_availability(tmp_path: Path) -> None:
    popen = FakePopen(
        [
            Script(1, stderr="...\n" + BK_UV_NO_WHEEL),
            Script(error=FileNotFoundError("docker")),
            Script(0),
            Script(0),
            Script(0),
            Script(1, stderr="docker: 'buildx' is not a docker command."),
        ]
    )
    sandbox = DockerSandbox(tmp_path, popen=popen)
    result = sandbox.build(BuildRequest(run_id="r", attempt=1, python_version="3.11"))
    assert not result.succeeded and "torch==1.4.0" in result.stderr_tail
    assert sandbox.available() is False
    assert sandbox.available() is True
    assert popen.calls[-2:] == [["docker", "info"], ["docker", "buildx", "version"]]
    assert sandbox.available() is False


def test_build_timeout_kills_process_tree_on_windows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(docker_mod, "_is_windows", lambda: True)
    popen = FakePopen([Script(stdout="#5 [2/6] RUN pip install uv\n", timeout=True)])
    sandbox = DockerSandbox(tmp_path, popen=popen)
    spec = BuildRequest(run_id="r", attempt=1, python_version="3.11", timeout_s=5)

    result = sandbox.build(spec)

    assert not result.succeeded
    assert "timed out after 5s" in result.stderr_tail
    assert "RUN pip install uv" in result.stderr_tail  # хвост лога из файла
    build_pid = popen.processes[0].pid
    assert popen.calls[1] == ["taskkill", "/T", "/F", "/PID", str(build_pid)]
    assert "start_new_session" not in popen.kwargs[0]


def test_timeout_kills_process_group_on_posix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    killed: list[int] = []
    monkeypatch.setattr(docker_mod, "_is_windows", lambda: False)
    monkeypatch.setattr(os, "killpg", lambda pid, sig: killed.append(pid), raising=False)
    popen = FakePopen([Script(timeout=True)])
    sandbox = DockerSandbox(tmp_path, popen=popen)
    result = sandbox.build(BuildRequest(run_id="r", attempt=1, python_version="3.11", timeout_s=1))
    assert not result.succeeded
    assert popen.kwargs[0]["start_new_session"] is True
    assert killed == [popen.processes[0].pid]


def test_docker_sandbox_exec_timeout_removes_container(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(docker_mod, "_is_windows", lambda: True)
    popen = FakePopen([Script(stdout="partial", timeout=True), Script(0)])
    sandbox = DockerSandbox(tmp_path, popen=popen, gpus=True)
    result = sandbox.exec("img:1", ["python", "train.py"], timeout=5)
    assert result.timed_out and result.exit_code == -1 and result.stdout_tail == "partial"
    run_args, kill_args, rm_args = popen.calls
    assert run_args[run_args.index("--gpus") + 1] == "all"
    assert kill_args[0] == "taskkill"
    name = run_args[run_args.index("--name") + 1]
    assert rm_args == ["docker", "rm", "-f", name]


def test_docker_sandbox_exec_interrupt_removes_container(tmp_path: Path) -> None:
    popen = FakePopen([Script(error=KeyboardInterrupt()), Script(0)])
    sandbox = DockerSandbox(tmp_path, popen=popen)
    with pytest.raises(KeyboardInterrupt):
        sandbox.exec("img:1", ["python", "train.py"], timeout=5)
    name = popen.calls[0][popen.calls[0].index("--name") + 1]
    assert popen.calls[1] == ["docker", "rm", "-f", name]


def test_docker_sandbox_exec_start_failure_and_output(tmp_path: Path) -> None:
    popen = FakePopen([Script(error=FileNotFoundError("docker")), Script(3, "out\n", "err\n")])
    sandbox = DockerSandbox(tmp_path, popen=popen)
    failed = sandbox.exec("img:1", ["true"], timeout=5)
    assert failed.exit_code == -1 and "failed to start" in failed.stderr_tail
    assert len(popen.calls) == 1  # контейнер не создавался — удалять нечего
    done = sandbox.exec("img:1", ["true"], timeout=5, out_dir=tmp_path / "out")
    assert (done.exit_code, done.stdout_tail, done.stderr_tail) == (3, "out\n", "err\n")
    assert "--mount" in popen.calls[1]


def test_cpus_clamped_to_docker_ncpu_and_cached(tmp_path: Path) -> None:
    popen = FakePopen([Script(0, stdout="4\n"), Script(0), Script(0)])
    sandbox = DockerSandbox(tmp_path, popen=popen, cpus=8, memory="6g")
    sandbox.exec("img:1", ["true"], timeout=5)
    sandbox.exec("img:1", ["true"], timeout=5)
    assert popen.calls[0] == ["docker", "info", "--format", "{{.NCPU}}"]
    run = popen.calls[1]
    assert run[run.index("--cpus") + 1] == "4.0"
    assert run[run.index("--memory-swap") + 1] == "6g"
    assert len(popen.calls) == 3  # NCPU запрошен один раз

    lower = DockerSandbox(tmp_path, popen=FakePopen([Script(0, stdout="16\n")]), cpus=2)
    assert lower.effective_cpus() == 2
    unknown = DockerSandbox(tmp_path, popen=FakePopen([Script(1, stderr="err")]), cpus=3)
    assert unknown.effective_cpus() == 3
    assert DockerSandbox(tmp_path, popen=FakePopen([])).effective_cpus() is None


# --- transient network errors -----------------------------------------------------------------

GHCR_TIMEOUT = (
    "ERROR: failed to solve: ghcr.io/astral-sh/uv:0.11.30: failed to resolve source metadata "
    'for ghcr.io/astral-sh/uv:0.11.30: failed to do request: Head "https://ghcr.io/v2/": '
    "dial tcp 140.82.121.33:443: connectex: A connection attempt failed because the connected "
    "party did not properly respond after a period of time\n"
    " > [internal] load metadata for ghcr.io/astral-sh/uv:0.11.30:"
)


def test_transient_network_error_is_retried_without_using_an_attempt(resnet_repo: Path) -> None:
    sandbox = FakeSandbox([fail(GHCR_TIMEOUT), ok()])
    tracer = Tracer("t")
    # naive: одна попытка, без фиксеров — повтор сети всё равно разрешён (это инфраструктура)
    builder = EnvBuilder(sandbox, max_attempts=1, fixers=[], repair_imports=False)
    state = builder.run(make_state(resnet_repo), tracer)

    assert state.env is not None and state.env.succeeded
    assert len(sandbox.requests) == 2
    assert [r.attempt for r in sandbox.requests] == [1, 1]
    retried = [e for e in tracer.events if e["event"] == "build_retried"]
    assert len(retried) == 1 and retried[0]["data"]["retry"] == 1
    assert "attempt_failed" not in events(tracer)


def test_transient_retries_are_bounded(resnet_repo: Path) -> None:
    sandbox = FakeSandbox([fail(GHCR_TIMEOUT)] * 3)
    tracer = Tracer("t")
    with pytest.raises(EnvBuildError):
        EnvBuilder(sandbox, max_attempts=1, fixers=[]).run(make_state(resnet_repo), tracer)
    assert len(sandbox.requests) == 3  # 1 + TRANSIENT_BUILD_RETRIES
    assert events(tracer).count("build_retried") == 2
    assert "attempt_failed" in events(tracer)


def test_dependency_errors_are_not_retried(resnet_repo: Path) -> None:
    sandbox = FakeSandbox([fail(UNKNOWN_ERROR)])
    tracer = Tracer("t")
    with pytest.raises(EnvBuildError):
        EnvBuilder(sandbox).run(make_state(resnet_repo), tracer)
    assert len(sandbox.requests) == 1
    assert "build_retried" not in events(tracer)
