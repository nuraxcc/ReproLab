"""Fixers and seeders added after the first real Docker runs (gcn, DGI, SGC, airbench, FF)."""

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from reprolab.agents import env_fixers
from reprolab.agents.env_builder import EnvBuilder
from reprolab.agents.env_fixers import (
    DEFAULT_FIXERS,
    FixContext,
    add_missing_modules,
    fetch_pypi_release,
    pin_known_transitive_rot,
    python_for_import_errors,
    python_for_pinned_wheels,
    relax_unavailable_pins,
    repair_imports,
    resolve_pin_conflict,
    wheel_pythons,
)
from reprolab.agents.env_seeds import (
    infer_from_imports,
    parse_environment_yml,
    pyproject_dependencies,
    seed_requirements,
    setup_py_requires,
)
from reprolab.sandbox import BuildRequest, BuildResult, ExecResult
from reprolab.schemas import PyramidLevel, RepoSpec
from reprolab.scoring.pyramid import level_reached
from reprolab.state import RunInput, RunState
from reprolab.tracing import Tracer

# --- realistic texts (real runs, 2026-11-25) ---------------------------------------------------

# tkipf/gcn, attempt 1 on python 3.11: uv не перечислил доступные ABI-теги
UV_TF_NO_ABI = """\
Using Python 3.11.18 environment at: /usr/local
  × No solution found when resolving dependencies:
  ╰─▶ Because tensorflow==1.15.4 has no wheels with a matching Python ABI tag
      (e.g., `cp311`) and you require tensorflow==1.15.4, we can conclude that
      your requirements are unsatisfiable.
"""

# tkipf/gcn на python:3.7-slim: авторские пины противоречат друг другу
UV_TF_NUMPY_CONFLICT = """\
Using Python 3.7.17 environment at: /usr/local
  × No solution found when resolving dependencies:
  ╰─▶ Because tensorflow==1.15.4 depends on numpy>=1.16.0,<1.19.0 and you
      require numpy==1.15.4, we can conclude that your requirements and
      tensorflow==1.15.4 are incompatible.
      And because you require tensorflow==1.15.4, we can conclude that your
      requirements are unsatisfiable.
"""

# tkipf/gcn, real attempt 3 (python 3.7): конфликт через транзитивную зависимость
UV_TF_SETUPTOOLS_CONFLICT = """  × No solution found when resolving dependencies:
  ╰─▶ Because tensorboard==1.15.0 depends on setuptools>=41.0.0 and
      tensorflow==1.15.4 depends on tensorboard>=1.15.0,<1.16.0, we can
      conclude that tensorflow==1.15.4 depends on setuptools>=41.0.0.
      And because you require setuptools==40.6.3 and tensorflow==1.15.4, we
      can conclude that your requirements are unsatisfiable.
"""

PIP_TF_NUMPY_CONFLICT = """\
ERROR: Cannot install numpy==1.15.4 and tensorflow==1.15.4 because these package versions \
have conflicting dependencies.

The conflict is caused by:
    The user requested numpy==1.15.4
    tensorflow 1.15.4 depends on numpy<1.19.0 and >=1.16.0

ERROR: ResolutionImpossible
"""

# Tiiiger/SGC на python 3.11: пины ставятся, но импорт падает
SGC_IMPORTS_311 = (
    "hyperopt: ImportError: cannot import name 'gcd' from 'fractions' "
    "(/usr/local/lib/python3.11/fractions.py)\n"
    "networkx: ImportError: cannot import name 'gcd' from 'fractions' "
    "(/usr/local/lib/python3.11/fractions.py)\n"
    "nltk: ModuleNotFoundError: No module named 'nltk'\n"
    "tabulate: ModuleNotFoundError: No module named 'tabulate'\n"
)

# loeweX/Forward-Forward: в environment.yml только numpy
FF_IMPORTS = (
    "hydra: ModuleNotFoundError: No module named 'hydra'\n"
    "omegaconf: ModuleNotFoundError: No module named 'omegaconf'\n"
    "torch: ModuleNotFoundError: No module named 'torch'\n"
)

GCN_REQS = (
    "tensorflow==1.15.4",
    "numpy==1.15.4",
    "scipy==1.1.0",
    "networkx==2.2",
    "setuptools==40.6.3",
)


def buildkit(step: int, text: str, ts: float = 4.2) -> str:
    lines = [f"#{step} [stage-0 5/8] RUN uv pip install --system -r /opt/reprolab/requirements.txt"]
    lines += [f"#{step} {ts:.3f} {line}" for line in text.splitlines()]
    lines.append(f"#{step} ERROR: process did not complete successfully: exit code: 1")
    lines += ["------", "Dockerfile:5", "ERROR: failed to build: failed to solve"]
    return "\n".join(lines) + "\n"


def tf_release() -> dict[str, Any]:
    """Trimmed PyPI JSON of tensorflow 1.15.4 (filenames as listed on PyPI)."""
    names = [
        f"tensorflow-1.15.4-{tag}-{tag}m-{plat}.whl"
        for tag in ("cp35", "cp36", "cp37")
        for plat in ("macosx_10_9_x86_64", "manylinux2010_x86_64", "win_amd64")
    ]
    return {"info": {"requires_python": ""}, "urls": [{"filename": n} for n in names]}


# --- python_for_pinned_wheels ------------------------------------------------------------------


def test_pinned_wheels_picks_newest_supported_python_from_pypi() -> None:
    calls: list[tuple[str, str]] = []

    def fetch(name: str, version: str) -> dict[str, Any] | None:
        calls.append((name, version))
        return tf_release()

    ctx = FixContext(buildkit(8, UV_TF_NO_ABI), GCN_REQS, "3.11")
    fix = python_for_pinned_wheels(ctx, fetch=fetch)
    assert fix is not None
    assert calls == [("tensorflow", "1.15.4")]
    assert fix.python_version == "3.7" and fix.requirements == GCN_REQS
    assert fix.changes == (
        "python 3.11 -> 3.7: tensorflow==1.15.4 has Linux wheels for cp35, cp36, cp37 (PyPI)",
    )


def test_pinned_wheels_without_pypi_steps_down_one_rung() -> None:
    ctx = FixContext(UV_TF_NO_ABI, GCN_REQS, "3.11")
    fix = python_for_pinned_wheels(ctx, fetch=lambda n, v: None)
    assert fix is not None and fix.python_version == "3.10"
    assert "no wheel data from PyPI" in fix.changes[0]
    assert python_for_pinned_wheels(FixContext(UV_TF_NO_ABI, GCN_REQS, "3.7")) is None


def test_pinned_wheels_respects_requires_python_and_old_only_wheels() -> None:
    release = {
        "info": {"requires_python": ">=3.8"},
        "urls": [
            {"filename": "pkg-1.0-cp37-cp37m-manylinux1_x86_64.whl"},
            {"filename": "pkg-1.0-cp38-cp38-manylinux1_x86_64.whl"},
            {"filename": "pkg-1.0-cp39-cp39-macosx_11_0_arm64.whl"},
        ],
    }
    error = "Because pkg==1.0 has no wheels with a matching Python ABI tag (e.g., `cp311`)"
    fix = python_for_pinned_wheels(
        FixContext(error, ("pkg==1.0",), "3.11"), fetch=lambda *_: release
    )
    # cp39 только для macOS, cp37 запрещён requires_python
    assert fix is not None and fix.python_version == "3.8"

    old = {"info": {}, "urls": [{"filename": "pkg-1.0-cp27-cp27mu-manylinux1_x86_64.whl"}]}
    fix_old = python_for_pinned_wheels(
        FixContext(error, ("pkg==1.0",), "3.11"), fetch=lambda *_: old
    )
    assert fix_old is not None and fix_old.python_version == "3.7"
    assert "oldest supported image" in fix_old.changes[0]


def test_wheel_pythons_abi3_and_pure() -> None:
    abi3 = {"urls": [{"filename": "x-1-cp38-abi3-manylinux_2_17_x86_64.manylinux2014_x86_64.whl"}]}
    versions, tags = wheel_pythons(abi3)
    assert {"3.8", "3.11", "3.12"} <= versions and "3.7" not in versions and tags == {"cp38"}
    pure = {"urls": [{"filename": "x-1-py3-none-any.whl"}, {"filename": "x-1.tar.gz"}]}
    assert "3.7" in wheel_pythons(pure)[0]


def test_pinned_wheels_runs_before_relax_and_default_uses_offline_fetch(
    offline_pypi: list[tuple[str, str]],
) -> None:
    names = [f.__name__ for f in DEFAULT_FIXERS]
    assert names.index("python_for_pinned_wheels") < names.index("relax_unavailable_pins")
    fix = python_for_pinned_wheels(FixContext(UV_TF_NO_ABI, GCN_REQS, "3.11"))
    assert fix is not None and offline_pypi == [("tensorflow", "1.15.4")]
    # ABI-ошибка, а ниже ещё есть python: пин не ослабляем
    assert relax_unavailable_pins(FixContext(UV_TF_NO_ABI, GCN_REQS, "3.11")) is None


def test_fetch_pypi_release_rejects_unsafe_names_without_network() -> None:
    assert fetch_pypi_release("../etc", "1.0") is None
    assert fetch_pypi_release("numpy", "1.0/../../x") is None


# --- resolve_pin_conflict ----------------------------------------------------------------------


def test_resolve_pin_conflict_uv_text() -> None:
    ctx = FixContext(buildkit(9, UV_TF_NUMPY_CONFLICT), GCN_REQS, "3.7")
    fix = resolve_pin_conflict(ctx)
    assert fix is not None and fix.python_version == "3.7"
    assert fix.requirements == (
        "tensorflow==1.15.4",
        "numpy>=1.16.0,<1.19.0",
        "scipy==1.1.0",
        "networkx==2.2",
        "setuptools==40.6.3",
    )
    assert fix.changes == (
        "numpy==1.15.4 -> numpy>=1.16.0,<1.19.0 (required by tensorflow==1.15.4)",
    )


def test_resolve_pin_conflict_transitive_uv_text() -> None:
    reqs = ("networkx==2.2", "scipy==1.1.0", "setuptools==40.6.3", "tensorflow==1.15.4")
    fix = resolve_pin_conflict(FixContext(buildkit(12, UV_TF_SETUPTOOLS_CONFLICT), reqs, "3.7"))
    assert fix is not None
    assert fix.requirements[2] == "setuptools>=41.0.0"
    assert fix.requirements[3] == "tensorflow==1.15.4"
    assert fix.changes == (
        "setuptools==40.6.3 -> setuptools>=41.0.0 (required by tensorflow==1.15.4)",
    )


def test_resolve_pin_conflict_pip_text_and_marker() -> None:
    reqs = ("tensorflow==1.15.4", "numpy==1.15.4 ; python_version < '3.8'")
    fix = resolve_pin_conflict(FixContext(PIP_TF_NUMPY_CONFLICT, reqs, "3.7"))
    assert fix is not None
    assert fix.requirements[1] == "numpy<1.19.0,>=1.16.0 ; python_version < '3.8'"


def test_resolve_pin_conflict_ignores_other_pins_and_torch_companions() -> None:
    # пин в ошибке другой (1.14.0) — не трогаем
    assert resolve_pin_conflict(FixContext(UV_TF_NUMPY_CONFLICT, ("numpy==1.14.0",), "3.7")) is None
    torch = "Because torchvision==0.15.2 depends on torch==2.0.1 and you require torch==2.1.0, we"
    reqs = ("torch==2.1.0", "torchvision==0.15.2")
    assert resolve_pin_conflict(FixContext(torch, reqs, "3.11")) is None
    assert resolve_pin_conflict(FixContext(UV_TF_NO_ABI, GCN_REQS, "3.11")) is None


# --- import fixers -----------------------------------------------------------------------------


def test_add_missing_modules_maps_names_and_skips_required() -> None:
    error = (
        FF_IMPORTS
        + "cv2: ModuleNotFoundError: No module named 'cv2'\n"
        + "x: ModuleNotFoundError: No module named 'sklearn.metrics'\n"
        + "numpy: ModuleNotFoundError: No module named 'numpy'\n"
        + "y: ModuleNotFoundError: No module named 'distutils'\n"
        + "z: ModuleNotFoundError: No module named 'evil; --index-url x'\n"
    )
    fix = add_missing_modules(FixContext(error, ("numpy",), "3.8"))
    assert fix is not None and fix.python_version == "3.8"
    assert fix.requirements == (
        "numpy",
        "hydra-core",
        "omegaconf",
        "torch",
        "opencv-python",
        "scikit-learn",
    )
    assert fix.changes[0] == "added hydra-core: import check failed with No module named 'hydra'"
    assert (
        add_missing_modules(FixContext(FF_IMPORTS, ("hydra-core", "omegaconf", "torch"), "3.8"))
        is None
    )


def test_python_for_import_errors_known_removal_jumps() -> None:
    fix = python_for_import_errors(FixContext(SGC_IMPORTS_311, (), "3.11"))
    assert fix is not None and fix.python_version == "3.8"  # fractions.gcd удалён в 3.9
    assert "cannot import name 'gcd' from 'fractions'" in fix.changes[0]
    mapping = "torch_geometric: AttributeError: module 'collections' has no attribute 'Mapping'"
    fix2 = python_for_import_errors(FixContext(mapping, (), "3.12"))
    assert fix2 is not None and fix2.python_version == "3.9"
    distutils = "tensorboard: ModuleNotFoundError: No module named 'distutils'"
    fix3 = python_for_import_errors(FixContext(distutils, (), "3.12"))
    assert fix3 is not None and fix3.python_version == "3.11"
    # уже на 3.8 — gcd там есть, правило не повторяется
    assert python_for_import_errors(FixContext(SGC_IMPORTS_311, (), "3.8")) is None


def test_python_for_import_errors_generic_and_native() -> None:
    generic = "scipy: ImportError: cannot import name 'imread' from 'scipy.misc' (/x.py)"
    fix = python_for_import_errors(FixContext(generic, (), "3.11"))
    assert fix is not None and fix.python_version == "3.10"
    native = "torch: ImportError: libcuda.so.1: cannot open shared object file"
    assert python_for_import_errors(FixContext(native, (), "3.11")) is None
    assert python_for_import_errors(FixContext("tf: TypeError: Descriptors", (), "3.7")) is None


def test_repair_imports_combines_python_and_packages() -> None:
    reqs = ("networkx==1.11", "hyperopt==0.1.1")
    fix = repair_imports(FixContext(SGC_IMPORTS_311, reqs, "3.11"))
    assert fix is not None
    assert fix.python_version == "3.8"
    assert fix.requirements == (*reqs, "nltk", "tabulate")
    assert len(fix.changes) == 3
    assert repair_imports(FixContext(FF_IMPORTS, (), "3.8")) is None  # только пакеты


# --- EnvBuilder: import-driven repair loop ----------------------------------------------------


class ScriptedSandbox:
    def __init__(self, builds: Sequence[BuildResult], execs: Sequence[ExecResult]) -> None:
        self.builds = list(builds)
        self.exec_results = list(execs)
        self.requests: list[BuildRequest] = []

    def available(self) -> bool:
        return True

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
        # фаза локальных импортов, если сценарий её не задал, проходит
        return self.exec_results.pop(0) if self.exec_results else ExecResult(exit_code=0)


def ok(n: int) -> BuildResult:
    return BuildResult(succeeded=True, env_id=f"reprolab-env:run-test-a{n}", lockfile="l")


def fail(text: str) -> BuildResult:
    return BuildResult(succeeded=False, stderr_tail=text)


IMPORTS_OK = ExecResult(exit_code=0)


def bad_imports(text: str) -> ExecResult:
    return ExecResult(exit_code=1, stdout_tail=text)


def state_for(repo: Path, deps: list[str], entry: str, python: str | None = None) -> RunState:
    return RunState(
        run_id="run-test",
        input=RunInput(repo_url=str(repo)),
        repo=RepoSpec(
            url=str(repo),
            entrypoints=[entry],
            dependency_files=deps,
            python_version=python,
            local_path=str(repo),
        ),
    )


def write(root: Path, files: dict[str, str]) -> Path:
    for rel, body in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(body, encoding="utf-8")
    return root


def test_forward_forward_story_env_yml_then_missing_modules(tmp_path: Path) -> None:
    repo = write(
        tmp_path / "ff",
        {
            "environment.yml": "name: FF\nchannels:\n  - defaults\ndependencies:\n"
            "  - python=3.8\n  - numpy\n",
            "main.py": "import hydra\nimport torch\nfrom omegaconf import DictConfig\n"
            "from src import utils\n",
            "src/utils.py": "import einops\n",
        },
    )
    sandbox = ScriptedSandbox([ok(1), ok(2)], [bad_imports(FF_IMPORTS), IMPORTS_OK])
    tracer = Tracer("t")
    state = EnvBuilder(sandbox).run(state_for(repo, ["environment.yml"], "main.py"), tracer)

    env = state.env
    assert env is not None and env.imports_ok and env.image == "reprolab-env:run-test-a2"
    assert [r.python_version for r in sandbox.requests] == ["3.8", "3.8"]
    assert sandbox.requests[0].requirements == ("numpy",)
    assert sandbox.requests[1].requirements == ("numpy", "hydra-core", "omegaconf", "torch")
    first, second = env.attempts
    assert first.succeeded and first.error is not None and "No module named 'hydra'" in first.error
    assert second.error is None and "added hydra-core" in second.changes[0]
    inferred = next(e for e in tracer.events if e["event"] == "requirements_inferred")
    assert inferred["data"]["source"] == "environment.yml"
    assert inferred["data"]["python"] == "3.8"
    assert level_reached(state)[0] == PyramidLevel.IMPORTS_OK


def test_sgc_story_python_step_down_and_missing_modules_in_one_rebuild(tmp_path: Path) -> None:
    repo = write(
        tmp_path / "sgc",
        {
            "requirements.txt": "numpy\nscipy\nnetworkx==1.11\nscikit-learn\nhyperopt==0.1.1\n",
            "citation.py": "import numpy\nimport networkx\nimport hyperopt\nimport nltk\n"
            "import tabulate\n",
        },
    )
    sandbox = ScriptedSandbox([ok(1), ok(2)], [bad_imports(SGC_IMPORTS_311), IMPORTS_OK])
    state = EnvBuilder(sandbox).run(
        state_for(repo, ["requirements.txt"], "citation.py"), Tracer("t")
    )
    assert state.env is not None and state.env.imports_ok
    assert [r.python_version for r in sandbox.requests] == ["3.11", "3.8"]
    assert sandbox.requests[1].requirements[-2:] == ("nltk", "tabulate")


def test_gcn_story_pypi_python_then_conflict(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(env_fixers, "pypi_fetch", lambda name, version: tf_release())
    repo = write(
        tmp_path / "gcn",
        {
            "requirements.txt": "\n".join(GCN_REQS) + "\n",
            "gcn/__init__.py": "",
            "gcn/train.py": "import tensorflow as tf\nfrom gcn.utils import x\n",
        },
    )
    sandbox = ScriptedSandbox(
        [fail(buildkit(8, UV_TF_NO_ABI)), fail(buildkit(8, UV_TF_NUMPY_CONFLICT)), ok(3)],
        [IMPORTS_OK],
    )
    state = EnvBuilder(sandbox).run(
        state_for(repo, ["requirements.txt", "setup.py"], "gcn/train.py"), Tracer("t")
    )
    assert state.env is not None and state.env.imports_ok
    assert [r.python_version for r in sandbox.requests] == ["3.11", "3.7", "3.7"]
    assert sandbox.requests[1].requirements == GCN_REQS  # пин tensorflow сохранён
    assert sandbox.requests[2].requirements[:2] == ("tensorflow==1.15.4", "numpy>=1.16.0,<1.19.0")


def test_empty_env_with_failing_imports_is_l1_only(tmp_path: Path) -> None:
    repo = write(tmp_path / "x", {"run.py": "import torch\n", "torch_like.txt": ""})
    # нет ни файла зависимостей, ни импортов в коде, кроме torch; импорт падает нативно
    native = bad_imports("torch: ImportError: libtorch_cpu.so: cannot open shared object file\n")
    sandbox = ScriptedSandbox([ok(1)], [native])
    tracer = Tracer("t")
    state = EnvBuilder(sandbox).run(state_for(repo, [], "run.py"), tracer)
    assert state.env is not None and not state.env.imports_ok
    assert level_reached(state)[0] == PyramidLevel.DEPS_RESOLVED
    incomplete = next(e for e in tracer.events if e["event"] == "env_incomplete")
    assert "L2 not reached" in incomplete["data"]["note"]
    inferred = next(e for e in tracer.events if e["event"] == "requirements_inferred")
    assert inferred["data"] == {
        "source": "imports",
        "requirements": ["torch"],
        "python": None,
        "notes": [],
    }


def test_truly_empty_env_is_flagged(tmp_path: Path) -> None:
    repo = write(tmp_path / "e", {"run.py": "import json\n"})
    sandbox = ScriptedSandbox([ok(1)], [bad_imports("x: RuntimeError: boom\n")])
    tracer = Tracer("t")
    state = EnvBuilder(sandbox).run(state_for(repo, [], "run.py"), tracer)
    assert state.env is not None and not state.env.imports_ok
    incomplete = next(e for e in tracer.events if e["event"] == "env_incomplete")
    assert incomplete["data"]["empty_requirements"] is True
    assert "no requirements were found or inferred" in incomplete["data"]["note"]


def test_import_repair_shares_attempt_budget_and_keeps_best_image(tmp_path: Path) -> None:
    repo = write(
        tmp_path / "ff", {"requirements.txt": "numpy\n", "main.py": "import hydra\nimport torch\n"}
    )
    two_missing = bad_imports(
        "hydra: ModuleNotFoundError: No module named 'hydra'\n"
        "torch: ModuleNotFoundError: No module named 'torch'\n"
    )
    sandbox = ScriptedSandbox(
        [ok(1), fail("error: failed to download torch: connection reset")],
        [two_missing],
    )
    tracer = Tracer("t")
    state = EnvBuilder(sandbox, max_attempts=2).run(
        state_for(repo, ["requirements.txt"], "main.py"), tracer
    )
    env = state.env
    assert env is not None and len(env.attempts) == 2
    assert env.image == "reprolab-env:run-test-a1" and not env.imports_ok
    assert "attempts_exhausted" in [e["event"] for e in tracer.events]


# --- seeders -----------------------------------------------------------------------------------


def test_parse_environment_yml_conda_and_pip() -> None:
    text = (
        "name: proj\n"
        "channels:\n  - pytorch\n  - conda-forge\n"
        "dependencies:\n"
        "  - python=3.8  # main\n"
        "  - pytorch=1.11\n"
        "  - torchvision=0.12.0=py38_cu113\n"
        "  - cudatoolkit=11.3\n"
        "  - mkl=2021.4\n"
        "  - conda-forge::scipy>=1.5\n"
        "  - numpy 1.21.*\n"
        "  - pip\n"
        "  - pip:\n"
        "    - hydra-core==1.1.1\n"
        "    - einops\n"
        "    - -e .\n"
        "variables:\n  - FOO\n"
    )
    notes: list[str] = []
    reqs, python = parse_environment_yml(text, notes)
    assert python == "3.8"
    assert reqs == (
        "torch==1.11.*",
        "torchvision==0.12.0",
        "scipy>=1.5",
        "numpy==1.21.*",
        "hydra-core==1.1.1",
        "einops",
    )
    assert any("cudatoolkit" in n for n in notes) and any("-e ." in n for n in notes)


def test_setup_py_install_requires_is_read_without_execution(tmp_path: Path) -> None:
    marker = tmp_path / "executed"
    gcn_setup = (
        "from setuptools import setup\n"
        f"open({str(marker)!r}, 'w').write('x')\n"
        "setup(name='gcn', install_requires=['numpy>=1.15.4',\n"
        "      'tensorflow>=1.15.2,<2.0', 'networkx>=2.2', 'scipy>=1.1.0'])\n"
    )
    assert setup_py_requires(gcn_setup) == [
        "numpy>=1.15.4",
        "tensorflow>=1.15.2,<2.0",
        "networkx>=2.2",
        "scipy>=1.1.0",
    ]
    assert not marker.exists()
    named = "REQS = ['torch', 'tqdm']\nsetup(install_requires=REQS)\n"
    assert setup_py_requires(named) == ["torch", "tqdm"]
    dynamic = "setup(install_requires=open('requirements.txt').read().split())\n"
    assert setup_py_requires(dynamic) is None
    # airbench: setup() без install_requires
    assert setup_py_requires("setup(name='airbench', packages=find_packages())\n") is None


def test_pyproject_dependencies() -> None:
    text = '[project]\nname = "x"\ndependencies = ["torch>=2.0", "einops"]\n'
    assert pyproject_dependencies(text) == ["torch>=2.0", "einops"]
    assert pyproject_dependencies("[tool.poetry]\nname = 'x'\n") is None


def test_infer_from_imports_dgi_layout(tmp_path: Path) -> None:
    repo = write(
        tmp_path / "dgi",
        {
            "execute.py": "import numpy as np\nimport scipy.sparse as sp\nimport torch\n"
            "import torch.nn as nn\nfrom models import DGI, LogReg\nfrom utils import process\n",
            "models/__init__.py": "from .dgi import DGI\n",
            "models/dgi.py": "import torch\nfrom layers import GCN\n",
            "layers/gcn.py": "import torch\n",
            "utils/process.py": "import networkx as nx\nimport pickle as pkl\nimport sys\n"
            "from scipy.sparse.linalg.eigen.arpack import eigsh\n"
            "try:\n    import cPickle\nexcept ImportError:\n    pass\n",
            "old/py2.py": 'print "x"\n',
            "tools/vis.py": "import cv2\nfrom sklearn.manifold import TSNE\nimport yaml\n",
            ".hidden/x.py": "import secretpkg\n",
        },
    )
    notes: list[str] = []
    assert infer_from_imports(repo, notes) == (
        "opencv-python",
        "networkx",
        "numpy",
        "scipy",
        "scikit-learn",
        "torch",
        "PyYAML",
    )
    assert any("cannot parse old/py2.py" in n for n in notes)


def test_seed_order_and_fallthrough(tmp_path: Path) -> None:
    airbench = write(
        tmp_path / "airbench",
        {
            "setup.py": "setup(name='airbench', packages=find_packages())\n",
            "airbench/__init__.py": "from .utils import x\n",
            "airbench/utils.py": "import torch\nimport torchvision\n",
            "legacy/airbench94.py": "import torch\nimport torchvision.transforms as T\n",
        },
    )
    seed = seed_requirements(airbench)
    assert seed is not None and seed.source == "imports"
    assert seed.requirements == ("torch", "torchvision")
    assert "setup.py has no literal install_requires" in seed.notes

    pyproj = write(tmp_path / "p", {"pyproject.toml": '[project]\ndependencies = ["einops"]\n'})
    seed2 = seed_requirements(pyproj)
    assert seed2 is not None and (seed2.source, seed2.requirements) == (
        "pyproject.toml",
        ("einops",),
    )
    assert seed_requirements(write(tmp_path / "empty", {"README.md": "x"})) is None


def test_gcn_story_three_conflicts_fixed_one_per_attempt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Real gcn sequence: ABI -> numpy conflict -> setuptools conflict -> success."""
    monkeypatch.setattr(env_fixers, "pypi_fetch", lambda name, version: tf_release())
    repo = write(
        tmp_path / "gcn",
        {"requirements.txt": "\n".join(GCN_REQS) + "\n", "train.py": "import tensorflow\n"},
    )
    sandbox = ScriptedSandbox(
        [
            fail(buildkit(8, UV_TF_NO_ABI)),
            fail(buildkit(9, UV_TF_NUMPY_CONFLICT)),
            fail(buildkit(12, UV_TF_SETUPTOOLS_CONFLICT)),
            ok(4),
        ],
        [IMPORTS_OK],
    )
    state = EnvBuilder(sandbox).run(state_for(repo, ["requirements.txt"], "train.py"), Tracer("t"))
    assert state.env is not None and state.env.imports_ok
    assert [r.python_version for r in sandbox.requests] == ["3.11", "3.7", "3.7", "3.7"]
    assert sandbox.requests[3].requirements == (
        "tensorflow==1.15.4",
        "numpy>=1.16.0,<1.19.0",
        "scipy==1.1.0",
        "networkx==2.2",
        "setuptools>=41.0.0",
    )
    assert [a.changes for a in state.env.attempts][2:] == [
        ["numpy==1.15.4 -> numpy>=1.16.0,<1.19.0 (required by tensorflow==1.15.4)"],
        ["setuptools==40.6.3 -> setuptools>=41.0.0 (required by tensorflow==1.15.4)"],
    ]


# tkipf/gcn, real run-48533134: TF 1.15 на незакреплённом protobuf 4.x (сообщение склеено
# в одну строку скриптом проверки импортов)
TF_PROTOBUF_IMPORT = (
    "tensorflow: TypeError: Descriptors cannot not be created directly. If this call came "
    "from a _pb2.py file, your generated code is out of date and must be regenerated with "
    "protoc >= 3.19.0. If you cannot immediately regenerate your protos, some other possible "
    "workarounds are: 1. Downgrade the protobuf package to 3.20.x or lower. 2. Set "
    "PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python (but this will use pure-Python parsing "
    "and will be much slower).\n"
)


def test_pin_known_transitive_rot_protobuf() -> None:
    reqs = ("tensorflow==1.15.4", "numpy>=1.16.0,<1.19.0")
    fix = pin_known_transitive_rot(FixContext(TF_PROTOBUF_IMPORT, reqs, "3.7"))
    assert fix is not None and fix.python_version == "3.7"
    assert fix.requirements == (*reqs, "protobuf<3.20")
    assert fix.changes[0].startswith("added protobuf<3.20: tensorflow fails with TypeError")
    # автор сам указал protobuf — его пин не трогаем
    assert (
        pin_known_transitive_rot(FixContext(TF_PROTOBUF_IMPORT, ("protobuf==4.21",), "3.7")) is None
    )
    assert pin_known_transitive_rot(FixContext(FF_IMPORTS, (), "3.8")) is None


def test_protobuf_rot_repaired_in_import_loop(tmp_path: Path) -> None:
    repo = write(
        tmp_path / "gcn",
        {"requirements.txt": "tensorflow==1.15.4\n", "train.py": "import tensorflow\n"},
    )
    sandbox = ScriptedSandbox([ok(1), ok(2)], [bad_imports(TF_PROTOBUF_IMPORT), IMPORTS_OK])
    state = EnvBuilder(sandbox).run(state_for(repo, ["requirements.txt"], "train.py"), Tracer("t"))
    assert state.env is not None and state.env.imports_ok
    assert sandbox.requests[1].requirements == ("tensorflow==1.15.4", "protobuf<3.20")
    assert "Descriptors cannot not be created" in (state.env.attempts[0].error or "")
    assert "added protobuf<3.20" in state.env.attempts[1].changes[0]


def test_repair_imports_disabled_keeps_first_image(tmp_path: Path) -> None:
    repo = write(
        tmp_path / "ff", {"requirements.txt": "numpy\n", "main.py": "import hydra\nimport torch\n"}
    )
    sandbox = ScriptedSandbox([ok(1)], [bad_imports(FF_IMPORTS)])
    tracer = Tracer("t")
    state = EnvBuilder(sandbox, repair_imports=False).run(
        state_for(repo, ["requirements.txt"], "main.py"), tracer
    )
    env = state.env
    assert env is not None and env.succeeded and not env.imports_ok
    assert len(sandbox.requests) == 1 and env.image == "reprolab-env:run-test-a1"
    names = [e["event"] for e in tracer.events]
    assert "import_repair_disabled" in names and "fix_applied" not in names
    assert names[-1] == "env_incomplete"
    assert level_reached(state)[0] == PyramidLevel.DEPS_RESOLVED


# --- security: cache isolation, no guessed package names, swap limit -------------------------


def test_uv_cache_is_per_run_and_shared_by_attempts(tmp_path: Path) -> None:
    from reprolab.sandbox.docker import DockerSandbox, render_dockerfile, uv_cache_id

    assert uv_cache_id("run-AB/1") == "reprolab-uv-run-ab-1"
    sandbox = DockerSandbox(tmp_path)
    files = []
    for run_id, attempt in (("run-1", 1), ("run-1", 2), ("run-2", 1)):
        build_dir = sandbox.prepare_context(
            BuildRequest(run_id=run_id, attempt=attempt, python_version="3.11", requirements=("x",))
        )
        files.append((build_dir / "Dockerfile").read_text(encoding="utf-8"))
    assert "id=reprolab-uv-run-1," in files[0] and "id=reprolab-uv-run-1," in files[1]
    assert "id=reprolab-uv-run-2," in files[2] and "id=reprolab-uv," not in "".join(files)
    with pytest.raises(ValueError):
        render_dockerfile("3.11", has_requirements=True, has_repo=False, cache_id="x,target=/")


def test_unknown_modules_are_not_guessed(tmp_path: Path) -> None:
    error = "x: ModuleNotFoundError: No module named 'pytorch_lightnin'\n" + FF_IMPORTS
    fix = add_missing_modules(FixContext(error, (), "3.8"))
    assert fix is not None and "pytorch-lightnin" not in fix.requirements
    assert fix.requirements == ("hydra-core", "omegaconf", "torch")

    repo = write(tmp_path / "r", {"requirements.txt": "numpy\n", "main.py": "import foo_bar\n"})
    sandbox = ScriptedSandbox(
        [ok(1)], [bad_imports("foo_bar: ModuleNotFoundError: No module named 'foo_bar'\n")]
    )
    tracer = Tracer("t")
    EnvBuilder(sandbox).run(state_for(repo, ["requirements.txt"], "main.py"), tracer)
    no_fix = next(e for e in tracer.events if e["event"] == "no_fix_found")
    assert no_fix["data"]["guessed"] is False and no_fix["data"]["modules"] == ["foo_bar"]
    assert len(sandbox.requests) == 1

    notes: list[str] = []
    other = write(tmp_path / "s", {"a.py": "import numpy\nimport reqeusts\n"})
    assert infer_from_imports(other, notes) == ("numpy",)
    assert any("reqeusts" in n for n in notes)


def test_memory_swap_equals_memory() -> None:
    from reprolab.sandbox.docker import run_command

    args = run_command("img:1", ["true"], name="c", memory="6g")
    assert args[args.index("--memory-swap") + 1] == "6g"
    assert "--memory-swap" not in run_command("img:1", ["true"], name="c")


# --- removed API -> version ceiling; local modules of the entrypoint -------------------------

# PetarV-/DGI, run-fbde568b: utils/process.py на свежем SciPy (python 3.11, импорт в контейнере)
DGI_ARPACK = (
    "utils.process: ModuleNotFoundError: No module named 'scipy.sparse.linalg.eigen.arpack'; "
    "'scipy.sparse.linalg.eigen' is not a package\n"
)


def test_scipy_arpack_ceiling_caps_version_and_python() -> None:
    from reprolab.agents.env_fixers import pin_version_ceilings

    reqs = ("networkx", "numpy", "scipy", "torch")
    fix = pin_version_ceilings(FixContext(DGI_ARPACK, reqs, "3.11"))
    assert fix is not None
    # networkx той же эпохи: >=2.7 требует scipy>=1.8 (coo_array)
    assert fix.requirements == ("networkx<2.7", "numpy", "scipy<1.8", "torch")
    assert fix.python_version == "3.10"  # у scipy 1.7.3 колёса только до cp310
    assert fix.changes[0].startswith("scipy -> scipy<1.8: utils.process fails with")
    assert fix.changes[1] == "networkx -> networkx<2.7: same era as scipy<1.8"
    assert fix.changes[2] == "python 3.11 -> 3.10: scipy<1.8 has no wheels above"
    loose = pin_version_ceilings(FixContext(DGI_ARPACK, ("scipy>=1.0",), "3.8"))
    assert loose is not None and loose.requirements == ("scipy>=1.0,<1.8",)
    assert loose.python_version == "3.8"
    # точный пин автора не трогаем; повторно потолок не добавляем
    assert pin_version_ceilings(FixContext(DGI_ARPACK, ("scipy==1.10.1",), "3.8")) is None
    assert pin_version_ceilings(FixContext(DGI_ARPACK, ("scipy<1.8",), "3.8")) is None
    absent = pin_version_ceilings(FixContext(DGI_ARPACK, ("numpy",), "3.9"))
    assert absent is not None and absent.requirements == ("numpy", "scipy<1.8")


def test_local_modules_of_entrypoint_found_statically(tmp_path: Path) -> None:
    from reprolab.agents.env_builder import entrypoint_local_imports, import_check_script

    repo = write(
        tmp_path / "dgi",
        {
            "execute.py": "import numpy as np\nfrom models import DGI, LogReg\n"
            "from utils import process\nimport layers.gcn\n"
            "try:\n    import optional_local\nexcept ImportError:\n    pass\n",
            "models/__init__.py": "",
            "utils/process.py": "from scipy.sparse.linalg.eigen.arpack import eigsh\n",
            "layers/gcn.py": "",
            "optional_local.py": "",
        },
    )
    local = entrypoint_local_imports(repo, ["execute.py"])
    assert local.modules == ["layers.gcn", "models", "utils.process"]
    assert local.paths == ["."] and local.tops == {"layers", "models", "utils"}
    script = import_check_script(local.modules, local.paths)
    assert "sys.path[:0] = [os.path.abspath(p) for p in ['.']]" in script
    with pytest.raises(ValueError):
        import_check_script(["x"], ["../etc"])


def test_dgi_story_local_import_repaired_in_env_stage(tmp_path: Path) -> None:
    repo = write(
        tmp_path / "dgi",
        {
            "execute.py": "import numpy\nimport scipy\nimport torch\nfrom utils import process\n",
            "utils/process.py": "import networkx\n"
            "from scipy.sparse.linalg.eigen.arpack import eigsh\n",
        },
    )
    sandbox = ScriptedSandbox(
        [ok(1), ok(2)],
        [
            IMPORTS_OK,  # сторонние модули
            bad_imports(DGI_ARPACK),  # локальные модули
            IMPORTS_OK,
            # шум фазы 2 (не зависимость) не мешает L2
            bad_imports("utils.process: FileNotFoundError: data/cora.content\n"),
        ],
    )
    tracer = Tracer("t")
    state = EnvBuilder(sandbox, host_has_cuda=False).run(state_for(repo, [], "execute.py"), tracer)
    env = state.env
    assert env is not None and env.imports_ok
    assert [r.python_version for r in sandbox.requests] == ["3.11", "3.10"]
    assert "scipy<1.8" in sandbox.requests[1].requirements
    assert env.attempts[0].error == DGI_ARPACK.strip()
    local_events = [e["data"] for e in tracer.events if e["event"] == "local_imports_checked"]
    assert local_events[0]["ok"] is False and local_events[1]["ok"] is True
    assert local_events[1]["ignored"] == ["utils.process: FileNotFoundError: data/cora.content"]


def test_cpu_torch_alignment_is_redone_after_python_change(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Real DGI run-01ae4fc7: torch==2.15.0 picked for 3.11 must not leak into the 3.10 retry."""
    from reprolab.sandbox import wheel_cache

    base = "https://download-r2.pytorch.org/whl/cpu/"
    page = "".join(
        f'<a href="{base}torch-{v}%2Bcpu-{t}-{t}-linux_x86_64.whl#sha256=00">x</a>'
        for v, t in (("2.15.0", "cp311"), ("2.8.0", "cp310"))
    ).encode()
    monkeypatch.setattr(
        wheel_cache, "index_fetch", lambda url, h: page if url.endswith("/torch/") else None
    )
    repo = write(
        tmp_path / "dgi",
        {
            "execute.py": "import torch\nimport scipy\nfrom utils import process\n"
            "dev = 'cuda' if torch.cuda.is_available() else 'cpu'\n",
            "utils/process.py": "from scipy.sparse.linalg.eigen.arpack import eigsh\n",
        },
    )
    sandbox = ScriptedSandbox([ok(1), ok(2)], [IMPORTS_OK, bad_imports(DGI_ARPACK)])
    state = EnvBuilder(sandbox, host_has_cuda=True).run(
        state_for(repo, [], "execute.py"), Tracer("t")
    )
    assert state.env is not None and state.env.imports_ok
    first, second = sandbox.requests
    assert (first.python_version, second.python_version) == ("3.11", "3.10")
    assert "torch==2.15.0" in first.requirements
    assert "torch==2.8.0" in second.requirements and "scipy<1.8" in second.requirements
    assert any("torch==2.8.0" in c for c in state.env.attempts[1].changes)


def scipy_project() -> dict[str, Any]:
    """Trimmed PyPI JSON of scipy: 1.6.1 has no cp310 wheel (real DGI run-ed2740a0)."""

    def whl(version: str, tag: str) -> dict[str, str]:
        name = f"scipy-{version}-{tag}-{tag}-manylinux_2_17_x86_64.manylinux2014_x86_64.whl"
        return {"filename": name}

    return {
        "releases": {
            "1.6.1": [whl("1.6.1", "cp39"), {"filename": "scipy-1.6.1.tar.gz"}],
            "1.7.2": [whl("1.7.2", "cp310"), whl("1.7.2", "cp39")],
            "1.7.3": [whl("1.7.3", "cp310")],
            "1.8.0rc1": [whl("1.8.0rc1", "cp310")],
            "1.8.0": [whl("1.8.0", "cp310")],
        }
    }


def test_ceiling_gets_wheel_aware_floor(monkeypatch: pytest.MonkeyPatch) -> None:
    from reprolab.agents.env_fixers import pin_version_ceilings, wheel_floor

    monkeypatch.setattr(env_fixers, "pypi_project_fetch", lambda name: scipy_project())
    assert wheel_floor("scipy", "1.8", "3.10") == "1.7.2"
    assert wheel_floor("scipy", "1.8", "3.9") == "1.6.1"
    fix = pin_version_ceilings(FixContext(DGI_ARPACK, ("networkx", "scipy", "torch"), "3.11"))
    assert fix is not None and fix.python_version == "3.10"
    assert fix.requirements == ("networkx<2.7", "scipy>=1.7.2,<1.8", "torch")
    assert fix.changes[-1] == (
        "scipy<1.8 -> scipy>=1.7.2,<1.8: oldest scipy release below 1.8 with a wheel "
        "for python 3.10 (PyPI)"
    )
    # пользовательская нижняя граница не меняется
    kept = pin_version_ceilings(FixContext(DGI_ARPACK, ("scipy>=1.0",), "3.10"))
    assert kept is not None and kept.requirements == ("scipy>=1.0,<1.8",)
