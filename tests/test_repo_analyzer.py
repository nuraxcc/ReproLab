import shutil
import subprocess
from pathlib import Path

import pytest

from reprolab.agents.repo_analyzer import (
    RepoAnalyzer,
    parse_readme_commands,
    rank_entrypoints,
    read_head_sha,
    redact_url,
    validate_remote_url,
)
from reprolab.state import RunInput, RunState
from reprolab.tracing import Tracer

MAIN_GUARD = 'if __name__ == "__main__":\n    main()\n'


def write(root: Path, rel: str, content: str) -> None:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def analyze(repo: Path, **kwargs: object) -> tuple[RunState, Tracer]:
    state = RunState(run_id="run-test", input=RunInput(repo_url=str(repo)))
    tracer = Tracer(state.run_id)
    result = RepoAnalyzer(**kwargs).run(state, tracer)  # type: ignore[arg-type]
    return result, tracer


def events(tracer: Tracer) -> list[str]:
    return [e["event"] for e in tracer.events]


def test_pytorch_repo(tmp_path: Path) -> None:
    write(tmp_path, "requirements.txt", "torch==2.3\nnumpy\n")
    write(tmp_path, "requirements-dev.txt", "pytest\n")
    write(
        tmp_path, "train.py", f"import torch\nfrom torch import nn\n\ndef main(): ...\n{MAIN_GUARD}"
    )
    write(tmp_path, "models/resnet.py", "import torch.nn as nn\nimport numpy as np\n")
    write(tmp_path, "tools/eval.py", f"import torch\n{MAIN_GUARD}")
    write(tmp_path, "venv/lib/fake.py", "import tensorflow\nimport tensorflow\n")
    write(
        tmp_path,
        "README.md",
        "# ResNet\n\nRun `python ignored.py` inline.\n\n"
        "```bash\npip install -r requirements.txt\n"
        "$ python train.py --epochs 10  # full run\n```\n",
    )

    state, tracer = analyze(tmp_path)

    repo = state.repo
    assert repo is not None
    assert repo.framework == "pytorch"
    assert repo.dependency_files == ["requirements-dev.txt", "requirements.txt"]
    assert repo.entrypoints == ["train.py", "tools/eval.py"]
    assert [c.command for c in repo.commands] == [["python", "train.py", "--epochs", "10"]]
    assert all(c.claim_ids == [] for c in repo.commands)
    assert repo.commit is None  # не git-репозиторий
    names = events(tracer)
    for expected in ("local_repo", "deps_detected", "framework_detected", "entrypoints_detected"):
        assert expected in names
    assert "no_entrypoint" not in names
    fw_event = next(e for e in tracer.events if e["event"] == "framework_detected")
    assert fw_event["data"]["counts"] == {"pytorch": 3}  # venv/ пропущен


def test_tensorflow_repo_with_setup_py(tmp_path: Path) -> None:
    write(
        tmp_path,
        "setup.py",
        "from setuptools import setup\nsetup(name='x', python_requires='>=3.8,<3.11')\n",
    )
    write(tmp_path, "src/pkg/model.py", "import tensorflow as tf\n")
    write(tmp_path, "src/pkg/layers.py", "from keras import layers\n")
    write(tmp_path, "src/pkg/util.py", "import jax\n")
    write(tmp_path, "scripts/main_experiment.py", f"import tensorflow\n{MAIN_GUARD}")
    write(tmp_path, "scripts/helper.py", MAIN_GUARD)

    state, _ = analyze(tmp_path)

    repo = state.repo
    assert repo is not None
    assert repo.framework == "tensorflow"
    assert repo.python_version == ">=3.8,<3.11"
    assert repo.dependency_files == ["setup.py"]
    assert repo.entrypoints == ["scripts/main_experiment.py", "scripts/helper.py"]
    assert [c.command for c in repo.commands] == [["python", "scripts/main_experiment.py"]]


def test_repo_without_entrypoint(tmp_path: Path) -> None:
    write(tmp_path, "lib/model.py", "import jax\nimport flax\n")
    write(tmp_path, "environment.yml", "dependencies:\n  - python=3.9\n  - pip\n")
    write(tmp_path, "README.md", "```\npython -m lib.model\n```\n")

    state, tracer = analyze(tmp_path)

    repo = state.repo
    assert repo is not None
    assert repo.entrypoints == []
    assert repo.commands == []
    assert repo.framework == "jax"
    assert repo.python_version == "3.9"
    assert repo.dependency_files == ["environment.yml"]
    assert "no_entrypoint" in events(tracer)


def test_syntax_error_file_is_skipped(tmp_path: Path) -> None:
    write(tmp_path, "broken.py", "def oops(:\n    import tensorflow\n")
    write(tmp_path, "run.py", f"import torch\n{MAIN_GUARD}")
    write(tmp_path, ".python-version", "3.10.4\n")

    state, tracer = analyze(tmp_path)

    repo = state.repo
    assert repo is not None
    assert repo.framework == "pytorch"
    assert repo.entrypoints == ["run.py"]
    assert repo.python_version == "3.10.4"
    fw_event = next(e for e in tracer.events if e["event"] == "framework_detected")
    assert fw_event["data"]["skipped_unparsable"] == ["broken.py"]


def test_max_files_cap(tmp_path: Path) -> None:
    for i in range(5):
        write(tmp_path, f"m{i}.py", "import torch\n")
    _, tracer = analyze(tmp_path, max_files=2)
    fw_event = next(e for e in tracer.events if e["event"] == "framework_detected")
    assert fw_event["data"]["files_scanned"] == 2
    assert fw_event["data"]["truncated"] is True


def test_pyproject_requires_python(tmp_path: Path) -> None:
    write(tmp_path, "pyproject.toml", '[project]\nname = "x"\nrequires-python = ">=3.10"\n')
    state, _ = analyze(tmp_path)
    assert state.repo is not None
    assert state.repo.python_version == ">=3.10"


def test_parse_readme_commands() -> None:
    text = (
        "python outside.py\n"
        "```sh\n"
        "CUDA_VISIBLE_DEVICES=0 python3 -u ./train.py \\\n"
        "    --lr 0.1\n"
        "python train.py --lr 0.1\n"
        "python -c 'print(1)'\n"
        "python setup.py install --unclosed '\n"
        "```\n"
    )
    assert parse_readme_commands(text) == [
        ["python", "-u", "./train.py", "--lr", "0.1"],
        ["python", "train.py", "--lr", "0.1"],
    ]


def test_rank_entrypoints() -> None:
    files = ["a/b/train_big.py", "eval.py", "main.py", "x/trainer.py", "demo.py"]
    assert rank_entrypoints(files, ["demo.py"]) == [
        "demo.py",
        "main.py",
        "x/trainer.py",
        "a/b/train_big.py",
        "eval.py",
    ]


def test_remote_url_validation() -> None:
    validate_remote_url("https://github.com/org/repo.git")
    validate_remote_url("git@github.com:org/repo.git")
    validate_remote_url("ssh://git@github.com/org/repo.git")
    for bad in ("file:///etc", "ext::sh -c id", "--upload-pack=x", "/no/such/dir/xyz"):
        with pytest.raises(ValueError):
            validate_remote_url(bad)


@pytest.mark.parametrize("url", ["http://github.com/o/r.git", "git://github.com/o/r.git"])
def test_unencrypted_remote_urls_are_rejected(url: str) -> None:
    with pytest.raises(ValueError, match="use https"):
        validate_remote_url(url)


def test_redact_url() -> None:
    assert redact_url("https://user:tok@github.com/o/r.git") == "https://***@github.com/o/r.git"
    assert redact_url("ssh://git@github.com/o/r.git") == "ssh://git@github.com/o/r.git"
    assert redact_url("https://github.com/o/r.git") == "https://github.com/o/r.git"


def test_remote_clone_is_mocked(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_clone(self: RepoAnalyzer, url: str, target: Path) -> None:
        write(target, "main.py", MAIN_GUARD)
        write(target, ".git/HEAD", "ref: refs/heads/main\n")
        write(target, ".git/packed-refs", f"# pack-refs\n{'a' * 40} refs/heads/main\n")

    monkeypatch.setattr(RepoAnalyzer, "_clone", fake_clone)
    state = RunState(run_id="run-abc", input=RunInput(repo_url="https://x.org/o/r.git"))
    tracer = Tracer(state.run_id)
    result = RepoAnalyzer(workspace=tmp_path / "ws").run(state, tracer)

    assert result.repo is not None
    assert result.repo.commit == "a" * 40
    assert result.repo.entrypoints == ["main.py"]
    assert (tmp_path / "ws" / "run-abc" / "repo" / "main.py").is_file()
    assert events(tracer)[:2] == ["clone_started", "clone_finished"]


@pytest.mark.skipif(shutil.which("git") is None, reason="git not installed")
def test_read_head_sha_from_real_git_repo(tmp_path: Path) -> None:
    write(tmp_path, "train.py", MAIN_GUARD)
    git = ["git", "-C", str(tmp_path), "-c", "user.name=t", "-c", "user.email=t@example.com"]
    subprocess.run([*git, "init", "-q"], check=True)
    subprocess.run([*git, "add", "."], check=True)
    subprocess.run([*git, "commit", "-q", "-m", "init"], check=True)
    expected = subprocess.run(
        [*git, "rev-parse", "HEAD"], check=True, capture_output=True, text=True
    ).stdout.strip()

    assert read_head_sha(tmp_path) == expected


def test_readme_cd_into_subdir_and_setup_py_ignored(tmp_path: Path) -> None:
    # регрессия с реального tkipf/gcn: скрипт без main-guard в подпапке, README делает `cd gcn`
    write(tmp_path, "setup.py", 'if __name__ == "__main__":\n    pass\n')
    write(tmp_path, "requirements.txt", "tensorflow==1.15.4\n")
    write(tmp_path, "gcn/__init__.py", "")
    write(tmp_path, "gcn/train.py", "import tensorflow as tf\nfrom gcn.utils import load\n")
    write(
        tmp_path,
        "README.md",
        "```bash\npython setup.py install\n```\n\n```bash\ncd gcn\npython train.py\n"
        "python train.py --dataset citeseer\n```\n",
    )
    state, _ = analyze(tmp_path)
    assert state.repo is not None
    assert state.repo.entrypoints == ["gcn/train.py"]
    assert [(c.command, c.workdir) for c in state.repo.commands] == [
        (["python", "train.py"], "gcn"),
        (["python", "train.py", "--dataset", "citeseer"], "gcn"),
    ]
    assert state.repo.local_path == str(tmp_path.resolve())


def test_top_level_script_without_main_guard(tmp_path: Path) -> None:
    # регрессия с PetarV-/DGI: execute.py обучает модель прямо на уровне модуля
    write(tmp_path, "execute.py", "import torch\nfor epoch in range(3):\n    pass\n")
    write(tmp_path, "utils/process.py", "import numpy as np\n\ndef load():\n    return 1\n")
    write(tmp_path, "models/dgi.py", "import torch\nX = torch.zeros(1)\n")
    state, _ = analyze(tmp_path)
    assert state.repo is not None
    assert state.repo.entrypoints == ["execute.py"]


def test_redact_url_reexported_from_security() -> None:
    from reprolab import security

    assert redact_url is security.redact_url
    assert security.redact_url("https://u:p@h/r") == "https://***@h/r"


def test_clone_scrubs_token_from_remote(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[list[str]] = []
    secret_url = "https://u:p@h/r"

    def fake_run(args: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        calls.append(args)
        if "clone" in args:
            target = Path(args[-1])
            # как настоящий git: URL с токеном сохраняется в .git/config
            write(target, ".git/config", f'[remote "origin"]\n\turl = {args[-2]}\n')
            write(target, ".git/HEAD", f"{'b' * 40}\n")
            write(target, "train.py", MAIN_GUARD)
        elif "set-url" in args:
            target = Path(args[args.index("-C") + 1])
            write(target, ".git/config", f'[remote "origin"]\n\turl = {args[-1]}\n')
        return subprocess.CompletedProcess(args, 0, "", "")

    monkeypatch.setattr("reprolab.agents.repo_analyzer.shutil.which", lambda _: "git")
    monkeypatch.setattr("reprolab.agents.repo_analyzer.subprocess.run", fake_run)
    state = RunState(run_id="run-sec", input=RunInput(repo_url=secret_url))
    tracer = Tracer(state.run_id)
    result = RepoAnalyzer(workspace=tmp_path / "ws").run(state, tracer)

    clone, set_url = calls
    assert clone[clone.index("core.autocrlf=false") - 1] == "-c"
    assert clone.index("core.autocrlf=false") < clone.index("clone")
    target = tmp_path / "ws" / "run-sec" / "repo"
    assert set_url == [
        "git",
        "-C",
        str(target.resolve()),
        "remote",
        "set-url",
        "origin",
        "https://***@h/r",
    ]
    config = (target / ".git" / "config").read_text(encoding="utf-8")
    assert "u:p" not in config
    assert result.repo is not None and result.repo.url == "https://***@h/r"
    assert "u:p" not in str(tracer.events)


def test_clone_scrub_failure_is_an_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_run(args: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        if "set-url" in args:
            raise subprocess.CalledProcessError(1, args, "", "fatal")
        return subprocess.CompletedProcess(args, 0, "", "")

    monkeypatch.setattr("reprolab.agents.repo_analyzer.shutil.which", lambda _: "git")
    monkeypatch.setattr("reprolab.agents.repo_analyzer.subprocess.run", fake_run)
    with pytest.raises(RuntimeError, match="remove credentials"):
        RepoAnalyzer()._clone("https://u:p@h/r", tmp_path / "repo")


@pytest.mark.parametrize(
    ("rel", "source"),
    [
        ("paths.py", "import sys\nsys.path.insert(0, '..')\n"),
        ("plot.py", "import matplotlib\nmatplotlib.use('Agg')\n"),
        ("docs/conf.py", "import sys\nsys.path.insert(0, '.')\nsetup()\n"),
        ("pkg/__init__.py", "main()\n"),
        ("conftest.py", "main()\n"),
        ("test_model.py", "for x in range(3):\n    pass\n"),
        ("model_test.py", "run()\n"),
        ("tests/helpers.py", "run()\n"),
    ],
)
def test_not_top_level_scripts(tmp_path: Path, rel: str, source: str) -> None:
    write(tmp_path, rel, source)
    state, _ = analyze(tmp_path)
    assert state.repo is not None and state.repo.entrypoints == []


def test_top_level_bare_call_is_script(tmp_path: Path) -> None:
    write(tmp_path, "train.py", "def train():\n    pass\n\ntrain()\n")
    state, _ = analyze(tmp_path)
    assert state.repo is not None and state.repo.entrypoints == ["train.py"]


def test_readme_cd_dotdot_subshell_and_quoted_separator() -> None:
    from reprolab.agents.repo_analyzer import parse_readme_invocations

    text = (
        "```bash\n"
        "cd src/a\n"
        "cd ..\n"
        "python b.py\n"
        "```\n"
        "```bash\n"
        "(cd tools && python c.py)\n"
        "python root.py\n"
        'python d.py --msg "x;y" ; python e.py | tee log.txt\n'
        "python f.py > out.log 2>&1\n"
        "cd ../..\n"
        "python g.py\n"
        "```\n"
    )
    got = [(c.argv, c.workdir) for c in parse_readme_invocations(text)]
    assert got == [
        (["python", "b.py"], "src"),
        (["python", "c.py"], "tools"),
        (["python", "root.py"], None),
        (["python", "d.py", "--msg", "x;y"], None),
        (["python", "e.py"], None),
        (["python", "f.py"], None),
        (["python", "g.py"], None),
    ]


def test_read_head_sha_rejects_absolute_ref(tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    write(outside, "sha", f"{'c' * 40}\n")
    repo = tmp_path / "repo"
    for ref in (str(outside / "sha").replace("\\", "/"), "/etc/hostname", "C:/x/sha"):
        write(repo, ".git/HEAD", f"ref: {ref}\n")
        assert read_head_sha(repo) is None
    write(repo, ".git/HEAD", "ref: refs/heads/main\n")
    write(repo, ".git/refs/heads/main", f"{'d' * 40}\n")
    assert read_head_sha(repo) == "d" * 40


def test_clone_disables_lfs_and_credential_helpers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple[list[str], dict[str, str]]] = []

    def fake_run(args: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        env = kwargs.get("env")
        assert isinstance(env, dict)
        calls.append((args, env))
        return subprocess.CompletedProcess(args, 0, "", "")

    monkeypatch.setenv("GIT_LFS_SKIP_SMUDGE", "0")
    monkeypatch.setattr("reprolab.agents.repo_analyzer.shutil.which", lambda _: "git")
    monkeypatch.setattr("reprolab.agents.repo_analyzer.subprocess.run", fake_run)
    RepoAnalyzer()._clone("https://github.com/o/r.git", tmp_path / "repo")

    clone, env = calls[0]
    before = clone[: clone.index("clone")]
    for option in (
        "filter.lfs.smudge=",
        "filter.lfs.process=",
        "filter.lfs.required=false",
        "credential.helper=",
        "protocol.file.allow=never",
        "protocol.ext.allow=never",
    ):
        assert option in before
        assert before[before.index(option) - 1] == "-c"
    assert "--no-recurse-submodules" in clone
    assert env["GIT_LFS_SKIP_SMUDGE"] == "1"
    assert env["GCM_INTERACTIVE"] == "never"
    assert env["GIT_TERMINAL_PROMPT"] == "0"
    # remote set-url идёт с тем же окружением
    assert calls[1][1]["GIT_LFS_SKIP_SMUDGE"] == "1"


PIN = "b" * 40


def suite_with_commit(tmp_path: Path, commit: str) -> Path:
    path = tmp_path / "suite.yaml"
    path.write_text(
        "selected:\n"
        "  - id: r\n"
        "    repo: https://github.com/o/r\n"
        f"    commit: {commit}\n"
        "    claims: []\n",
        encoding="utf-8",
    )
    return path


def test_pinned_commit_is_fetched_and_checked_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[list[str]] = []

    def fake_run(args: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        calls.append(args)
        return subprocess.CompletedProcess(args, 0, "", "")

    monkeypatch.setattr("reprolab.agents.repo_analyzer.shutil.which", lambda _: "git")
    monkeypatch.setattr("reprolab.agents.repo_analyzer.subprocess.run", fake_run)
    RepoAnalyzer()._clone("https://u:tok@github.com/o/r.git", tmp_path / "repo", pin=PIN)

    verbs = [
        next(a for a in c if a in ("clone", "init", "fetch", "checkout", "remote")) for c in calls
    ]
    # HEAD не клонируется: качается только закреплённый коммит
    assert verbs == ["init", "remote", "fetch", "checkout", "remote"]
    assert calls[1][-3:] == ["add", "origin", "https://u:tok@github.com/o/r.git"]
    for step in calls[:4]:
        assert "credential.helper=" in step and "core.autocrlf=false" in step
    assert calls[2][-2:] == ["origin", PIN] and "--depth" in calls[2]
    assert calls[3][-1] == PIN
    # в конце токен вычищается из origin
    assert calls[4][-3:] == ["set-url", "origin", "https://***@github.com/o/r.git"]


def test_pinned_commit_failure_redacts_token(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    url = "https://u:tok@github.com/o/r.git"

    def fake_run(args: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        if "fetch" in args:
            raise subprocess.CalledProcessError(128, args, "", f"fatal: {url} no such commit")
        return subprocess.CompletedProcess(args, 0, "", "")

    monkeypatch.setattr("reprolab.agents.repo_analyzer.shutil.which", lambda _: "git")
    monkeypatch.setattr("reprolab.agents.repo_analyzer.subprocess.run", fake_run)
    with pytest.raises(RuntimeError, match="pinned commit") as info:
        RepoAnalyzer()._clone(url, tmp_path / "repo", pin=PIN)
    assert "tok" not in str(info.value)


def test_run_uses_the_suite_commit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, object] = {}

    def fake_clone(self: RepoAnalyzer, url: str, target: Path, *, pin: str | None = None) -> None:
        seen["pin"] = pin
        write(target, "main.py", MAIN_GUARD)
        write(target, ".git/HEAD", f"{PIN}\n")

    monkeypatch.setattr(RepoAnalyzer, "_clone", fake_clone)
    suite = suite_with_commit(tmp_path, PIN.upper())
    state = RunState(run_id="run-pin", input=RunInput(repo_url="https://github.com/o/r.git"))
    tracer = Tracer(state.run_id)
    result = RepoAnalyzer(workspace=tmp_path / "ws", benchmarks_path=suite).run(state, tracer)

    assert seen["pin"] == PIN
    assert result.repo is not None and result.repo.commit == PIN


def test_run_rejects_head_that_differs_from_the_pin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fake_clone(self: RepoAnalyzer, url: str, target: Path, *, pin: str | None = None) -> None:
        write(target, ".git/HEAD", f"{'c' * 40}\n")

    monkeypatch.setattr(RepoAnalyzer, "_clone", fake_clone)
    suite = suite_with_commit(tmp_path, PIN)
    state = RunState(run_id="run-pin", input=RunInput(repo_url="https://github.com/o/r"))
    with pytest.raises(RuntimeError, match="expected the pinned commit"):
        RepoAnalyzer(workspace=tmp_path / "ws", benchmarks_path=suite).run(
            state, Tracer(state.run_id)
        )


def test_suite_commit_must_be_a_full_sha(tmp_path: Path) -> None:
    suite = suite_with_commit(tmp_path, "abc123")
    with pytest.raises(ValueError, match="full SHA"):
        RepoAnalyzer(benchmarks_path=suite)._pinned_commit("https://github.com/o/r")


def test_no_suite_means_no_pin(tmp_path: Path) -> None:
    assert RepoAnalyzer()._pinned_commit("https://github.com/o/r") is None
    suite = suite_with_commit(tmp_path, PIN)
    assert RepoAnalyzer(benchmarks_path=suite)._pinned_commit("https://github.com/x/y") is None
