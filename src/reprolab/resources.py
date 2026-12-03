"""Locate bundled data (demo UI, benchmark list) in both installed and source-checkout modes.

A wheel ships the files under `reprolab/_data/` (pyproject force-include). Editable installs
and plain checkouts do not, so we fall back to the repository root.
"""

from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
PACKAGED_DATA = PACKAGE_DIR / "_data"
REPO_ROOT = PACKAGE_DIR.parents[1]


def data_path(*parts: str) -> Path:
    """`_data/<parts>` if it exists in the installed package, else `<repo root>/<parts>`."""
    packaged = PACKAGED_DATA.joinpath(*parts)
    if packaged.exists():
        return packaged
    return REPO_ROOT.joinpath(*parts)
