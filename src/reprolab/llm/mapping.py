"""ClaimCommandMapper: claims + repo facts -> proposed command / metric regex per claim.

The model sees entrypoint names, README commands, a README excerpt and the argparse options of
the entrypoints (parsed with `ast`, never imported or executed). Its proposals are untrusted:
the argv is validated exactly like `RunInput.command`, the script must exist inside the repo,
and the regex must compile with exactly one capture group (like `ClaimInput.pattern`).
"""

import ast
import re
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any

from pydantic import BaseModel, Field, ValidationError, field_validator

from reprolab.llm.client import LLMClient, LLMError, clip, strip_control
from reprolab.llm.prompts import MAPPING_SYSTEM, MAPPING_TOOL
from reprolab.schemas import Claim, RepoSpec
from reprolab.state import ClaimInput, RunInput
from reprolab.tracing import Tracer

MAX_ENTRYPOINTS = 3
MAX_OPTIONS = 60
MAX_README_CHARS = 8000
MAX_SCRIPT_BYTES = 1_000_000
ALLOWED_SCALES = (0.01, 1.0, 100.0)
PYTHON_NAMES = ("python", "python3")
README_NAMES = ("README.md", "README.rst", "README.txt", "README", "readme.md", "Readme.md")
_MODULE_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*$")


# ------------------------------------------------------------------------- argparse via ast


@dataclass(frozen=True)
class ArgOption:
    flags: tuple[str, ...]
    default: str | None = None
    choices: str | None = None
    type: str | None = None
    help: str | None = None

    def render(self) -> str:
        extra = [
            f"{k}={v}"
            for k, v in (
                ("type", self.type),
                ("default", self.default),
                ("choices", self.choices),
                ("help", self.help),
            )
            if v is not None
        ]
        return f"{' '.join(self.flags)}  {'; '.join(extra)}".rstrip()


def _literal(node: ast.expr | None, limit: int = 80) -> str | None:
    if node is None:
        return None
    try:
        value = ast.literal_eval(node)
    except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
        value = ast.unparse(node)
        return clip(value, limit)
    return clip(repr(value), limit)


def parse_argparse_options(source: str) -> list[ArgOption]:
    """`add_argument(...)` calls found statically: flags, default, choices, type, help."""
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):
        return []
    options: list[ArgOption] = []
    for node in ast.walk(tree):
        if not (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "add_argument"
        ):
            continue
        flags = tuple(
            a.value for a in node.args if isinstance(a, ast.Constant) and isinstance(a.value, str)
        )
        if not flags:
            continue
        kw = {k.arg: k.value for k in node.keywords if k.arg}
        type_node = kw.get("type")
        options.append(
            ArgOption(
                flags=flags,
                default=_literal(kw.get("default")),
                choices=_literal(kw.get("choices")),
                type=ast.unparse(type_node)[:40] if type_node is not None else None,
                help=_literal(kw.get("help"), 120),
            )
        )
        if len(options) >= MAX_OPTIONS:
            break
    return options


# ---------------------------------------------------------------------------- validation


class ProposedMapping(BaseModel):
    claim_id: str = Field(min_length=1, max_length=40)
    command: list[str]
    workdir: str | None = None
    pattern: str
    scale: float = Field(allow_inf_nan=False)
    rationale: str = Field(default="", max_length=2000)

    @field_validator("rationale")
    @classmethod
    def _short(cls, value: str) -> str:
        return clip(" ".join(strip_control(value).split()), 300)


@dataclass(frozen=True)
class MappingProposal:
    claim_id: str
    command: list[str]
    workdir: str | None
    pattern: str
    scale: float
    rationale: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "claim_id": self.claim_id,
            "command": self.command,
            "workdir": self.workdir,
            "pattern": self.pattern,
            "scale": self.scale,
            "rationale": self.rationale,
        }


@dataclass
class MappingResult:
    proposals: list[MappingProposal] = field(default_factory=list)
    rejected: list[dict[str, str]] = field(default_factory=list)
    note: str | None = None


def _inside(root: Path, path: Path) -> bool:
    try:
        return path.resolve().is_relative_to(root.resolve())
    except OSError:
        return False


def _check_script(root: Path, workdir: str | None, command: list[str]) -> str | None:
    """Error message, or None if argv is `python [-u] <existing .py>` / `python -m <module>`."""
    if command[0] not in PYTHON_NAMES:
        return "command must start with python"
    rest = command[1:]
    if rest and rest[0] == "-u":
        rest = rest[1:]
    if not rest:
        return "no script given"
    base = root / workdir if workdir else root
    if rest[0] == "-m":
        if len(rest) < 2 or not _MODULE_RE.match(rest[1]):
            return "invalid module name"
        rel = Path(*rest[1].split("."))
        candidates = [base / rel.with_suffix(".py"), base / rel / "__main__.py"]
        if not any(c.is_file() and _inside(root, c) for c in candidates):
            return f"module {rest[1]} not found in the repository"
        return None
    script = rest[0].replace("\\", "/")
    posix = PurePosixPath(script)
    if posix.is_absolute() or ".." in posix.parts or not script.endswith(".py"):
        return "script must be a relative .py path inside the repository"
    path = base / posix
    if not (path.is_file() and _inside(root, path)):
        return f"script {script} not found in the repository"
    return None


def validate_proposal(
    item: Any, root: Path, claim_ids: set[str]
) -> tuple[MappingProposal | None, str | None]:
    """(proposal, None) if valid, else (None, reason)."""
    try:
        m = ProposedMapping.model_validate(item)
    except ValidationError:
        return None, "invalid shape"
    if m.claim_id not in claim_ids:
        return None, "unknown claim id"
    try:
        # те же правила, что у пользовательского ввода: argv ≤ 20 аргументов, ≤ 200 символов
        checked = RunInput.model_validate(
            {"repo_url": "-", "command": m.command, "workdir": m.workdir}
        )
    except ValidationError as exc:
        return None, f"command/workdir rejected: {exc.errors()[0]['msg']}"
    assert checked.command is not None
    error = _check_script(root, checked.workdir, checked.command)
    if error:
        return None, error
    try:
        ClaimInput.model_validate(
            {"description": "-", "metric": "-", "value": 0, "pattern": m.pattern}
        )
    except ValidationError as exc:
        return None, f"pattern rejected: {exc.errors()[0]['msg']}"
    if not m.pattern:
        return None, "empty pattern"
    if m.scale not in ALLOWED_SCALES:
        return None, "scale must be one of 0.01, 1, 100"
    return (
        MappingProposal(
            m.claim_id, checked.command, checked.workdir, m.pattern, m.scale, m.rationale
        ),
        None,
    )


# --------------------------------------------------------------------------------- mapper


def _claim_view(claim: Claim | ClaimInput | dict[str, Any]) -> dict[str, Any]:
    data = claim if isinstance(claim, dict) else claim.model_dump()
    return {k: data.get(k) for k in ("id", "description", "metric", "value", "unit")}


def read_readme(root: Path) -> str:
    for name in README_NAMES:
        path = root / name
        if path.is_file() and _inside(root, path):
            try:
                return path.read_text(encoding="utf-8", errors="replace")[: MAX_README_CHARS * 2]
            except OSError:
                return ""
    return ""


class ClaimCommandMapper:
    agent = "experiment_runner"

    def __init__(self, client: LLMClient) -> None:
        self.client = client

    def propose(
        self,
        repo: RepoSpec,
        claims: list[Claim] | list[ClaimInput] | list[dict[str, Any]],
        *,
        readme_text: str | None = None,
        tracer: Tracer | None = None,
    ) -> MappingResult:
        """Never raises. Only claims with an id are mapped."""
        tracer = tracer or self.client.tracer
        result = self._propose(repo, claims, readme_text, tracer)
        if tracer is not None:
            tracer.emit(
                self.agent,
                "mapping_proposed",
                proposals=[p.as_dict() for p in result.proposals],
                rejected=result.rejected,
                note=result.note,
            )
        return result

    def _propose(
        self,
        repo: RepoSpec,
        claims: list[Claim] | list[ClaimInput] | list[dict[str, Any]],
        readme_text: str | None,
        tracer: Tracer | None,
    ) -> MappingResult:
        if not repo.local_path or not Path(repo.local_path).is_dir():
            return MappingResult(note="repository is not available locally")
        root = Path(repo.local_path)
        views = [v for v in map(_claim_view, claims) if v.get("id")]
        if not views:
            return MappingResult(note="no claims to map")
        user = self._prompt(root, repo, views, readme_text)
        try:
            raw = self.client.call_tool(
                purpose="map_claims",
                agent=self.agent,
                system=MAPPING_SYSTEM,
                user=user,
                tool=MAPPING_TOOL,
                max_tokens=2000,
                tracer=tracer,
            )
        except LLMError as exc:
            return MappingResult(note=str(exc))
        items = raw.get("mappings")
        if not isinstance(items, list):
            return MappingResult(note="LLM output has no mappings list")
        result = MappingResult()
        ids = {str(v["id"]) for v in views}
        mapped: set[str] = set()
        for item in items[:20]:
            proposal, reason = validate_proposal(item, root, ids)
            if proposal is None:
                claim_id = item.get("claim_id") if isinstance(item, dict) else None
                result.rejected.append({"claim_id": str(claim_id)[:40], "reason": str(reason)})
            elif proposal.claim_id not in mapped:
                mapped.add(proposal.claim_id)
                result.proposals.append(proposal)
        return result

    @staticmethod
    def _prompt(
        root: Path, repo: RepoSpec, claims: list[dict[str, Any]], readme_text: str | None
    ) -> str:
        lines = ["<entrypoints>"]
        options: list[str] = []
        for rel in repo.entrypoints[:MAX_ENTRYPOINTS]:
            lines.append(rel)
            path = root / rel
            if not (path.is_file() and _inside(root, path)):
                continue
            try:
                source = path.read_bytes()[:MAX_SCRIPT_BYTES].decode("utf-8", errors="replace")
            except OSError:
                continue
            parsed = parse_argparse_options(source)
            if parsed:
                options.append(f"# {rel}")
                options.extend(o.render() for o in parsed)
        lines.append("</entrypoints>")
        lines.append("<readme_commands>")
        for cmd in repo.commands[:10]:
            lines.append(f"workdir={cmd.workdir or '.'}: {cmd.command}")
        lines.append("</readme_commands>")
        lines.append(f"<argparse>\n{chr(10).join(options) or '(none found)'}\n</argparse>")
        readme = readme_text if readme_text is not None else read_readme(root)
        lines.append(f"<readme>\n{clip(strip_control(readme), MAX_README_CHARS)}\n</readme>")
        lines.append("<claims>")
        lines.extend(repr(c) for c in claims)
        lines.append("</claims>")
        return "\n".join(lines)


__all__ = [
    "ArgOption",
    "ClaimCommandMapper",
    "MappingProposal",
    "MappingResult",
    "parse_argparse_options",
    "validate_proposal",
]
