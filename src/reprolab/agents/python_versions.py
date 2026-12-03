"""Python version ladder and a minimal `requires-python` specifier matcher (major.minor only)."""

import re

# базовые образы python:X.Y-slim, от новых к старым; 3.7 — самый старый, где ещё есть uv-бинарь
PYTHON_LADDER = ("3.12", "3.11", "3.10", "3.9", "3.8", "3.7")
# версии старше лестницы: их требование зажимаем до самой старой ступени
OLD_PYTHONS = tuple(f"3.{minor}" for minor in range(6, -1, -1))

_CLAUSE_RE = re.compile(r"^(~=|==|!=|<=|>=|<|>|\^|~|=)?\s*(\d+(?:\.\d+)*)(\.\*)?$")
_PATCH_ANY = 10**6  # тег образа `python:3.10` — это последний патч 3.10.x

Clause = tuple[str, tuple[int, ...] | str]


def parse_python_specifier(spec: str) -> list[Clause] | None:
    """Comma-separated clauses -> [(op, version)]; `==3.9.*` keeps the wildcard as a str."""
    result: list[Clause] = []
    for raw in spec.split(","):
        clause = raw.strip()
        if not clause:
            continue
        m = _CLAUSE_RE.match(clause)
        if m is None:
            return None
        op = m.group(1) or "=="
        nums = tuple(int(x) for x in m.group(2).split("."))
        wildcard = m.group(3) is not None
        if op == "=":  # conda: `python=3.8`
            op = "=="
        if wildcard and op not in ("==", "!="):
            return None
        if op == "~=":
            if len(nums) < 2:
                return None
            result += [(">=", nums), ("==", ".".join(map(str, nums[:-1])) + ".*")]
        elif op == "^":  # poetry: ^3.8 -> >=3.8,<4
            result += [(">=", nums), ("<", (nums[0] + 1,))]
        elif op == "~":  # poetry: ~3.8 -> >=3.8,<3.9
            upper = (nums[0], nums[1] + 1) if len(nums) >= 2 else (nums[0] + 1,)
            result += [(">=", nums), ("<", upper)]
        elif op in ("==", "!=") and (wildcard or len(nums) <= 2):
            result.append((op, ".".join(map(str, nums)) + ".*"))
        elif op in ("==", "!="):
            # `==3.8.10`: точный патч образ не гарантирует — сравниваем по major.minor
            result.append((op, ".".join(map(str, nums[:2])) + ".*"))
        else:
            result.append((op, nums))
    return result or None


def satisfies(candidate: str, op: str, version: tuple[int, ...] | str) -> bool:
    cand = version_tuple(candidate)
    if isinstance(version, str):  # префикс `3.9.*`
        prefix = tuple(int(x) for x in version.removesuffix(".*").split("."))
        match = cand[: len(prefix)] == prefix
        return match if op == "==" else not match
    ver = version + (0,) * (2 - len(version))
    if len(ver) > 2:
        cand = cand + (_PATCH_ANY,)
        ver = ver[:3]
    if op == ">=":
        return cand >= ver
    if op == ">":
        return cand > ver
    if op == "<=":
        return cand <= ver
    if op == "<":
        return cand < ver
    return False


def satisfies_all(candidate: str, clauses: list[Clause]) -> bool:
    return all(satisfies(candidate, op, ver) for op, ver in clauses)


def version_tuple(version: str) -> tuple[int, ...]:
    return tuple(int(p) for p in version.split(".")[:2])


def previous_python(version: str) -> str | None:
    """Next older rung of the ladder (versions newer than the ladder map to its top)."""
    if version in PYTHON_LADDER:
        idx = PYTHON_LADDER.index(version)
        return PYTHON_LADDER[idx + 1] if idx + 1 < len(PYTHON_LADDER) else None
    m = re.match(r"^(\d+)\.(\d+)", version)
    if m and (int(m.group(1)), int(m.group(2))) > version_tuple(PYTHON_LADDER[0]):
        return PYTHON_LADDER[0]
    return None
