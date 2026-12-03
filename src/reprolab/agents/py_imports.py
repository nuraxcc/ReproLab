"""Static import analysis shared by the Env Builder, its seeders and fixers (no execution)."""

import ast
import re
import sys

# модули, удалённые из stdlib в 3.12/3.13, — их импорт не считаем сторонней зависимостью
REMOVED_STDLIB = frozenset(
    [
        "distutils",
        "imp",
        "asynchat",
        "asyncore",
        "smtpd",
        "cgi",
        "cgitb",
        "crypt",
        "imghdr",
        "mailcap",
        "nntplib",
        "pipes",
        "sndhdr",
        "spwd",
        "sunau",
        "telnetlib",
        "uu",
        "xdrlib",
        "audioop",
        "chunk",
        "msilib",
        "nis",
        "ossaudiodev",
    ]
)
# stdlib Python 2: в старом коде обычно под `try/except ImportError`, но не всегда
PY2_STDLIB = frozenset(
    [
        "__builtin__",
        "ConfigParser",
        "Queue",
        "StringIO",
        "Tkinter",
        "cPickle",
        "cStringIO",
        "commands",
        "cookielib",
        "copy_reg",
        "httplib",
        "HTMLParser",
        "thread",
        "urllib2",
        "urlparse",
    ]
)

# имя модуля -> имя пакета на PyPI, где они различаются (по умолчанию — то же имя)
IMPORT_TO_PACKAGE = {
    "sklearn": "scikit-learn",
    "cv2": "opencv-python",
    "PIL": "Pillow",
    "yaml": "PyYAML",
    "hydra": "hydra-core",
    "omegaconf": "omegaconf",
    "skimage": "scikit-image",
    "bs4": "beautifulsoup4",
    "Crypto": "pycryptodome",
    "attr": "attrs",
    "tensorflow": "tensorflow",
    "torch": "torch",
    "pkg_resources": "setuptools",
    "dateutil": "python-dateutil",
    "dotenv": "python-dotenv",
}

# имена, которые совпадают с пакетом на PyPI и достаточно известны, чтобы ставить их
# автоматически. Остальное не угадываем: имя импорта может указывать на чужой (typosquat) пакет.
KNOWN_SAME_NAME = frozenset(
    {
        "numpy",
        "scipy",
        "torch",
        "torchvision",
        "torchaudio",
        "tensorflow",
        "pandas",
        "matplotlib",
        "tqdm",
        "networkx",
        "nltk",
        "tabulate",
        "einops",
        "h5py",
        "requests",
        "transformers",
        "datasets",
    }
)

_MODULE_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def is_stdlib(name: str) -> bool:
    return name in sys.stdlib_module_names or name in REMOVED_STDLIB or name in PY2_STDLIB


def package_for_module(module: str) -> str | None:
    """PyPI name for a well-known top-level module; None if unknown or invalid.

    Only the explicit mapping and the allowlist are used — names are never guessed.
    """
    top = module.split(".")[0]
    if not _MODULE_RE.match(top):
        return None
    if top in IMPORT_TO_PACKAGE:
        return IMPORT_TO_PACKAGE[top]
    return top if top in KNOWN_SAME_NAME else None


def imported_modules(tree: ast.Module) -> set[str]:
    """Absolute top-level imports; imports guarded by `try/except ImportError` are optional."""
    optional: set[int] = set()
    for node in ast.walk(tree):
        guarded: list[ast.stmt] = []
        if isinstance(node, ast.Try | ast.TryStar) and any(
            _catches_import_error(h) for h in node.handlers
        ):
            guarded = node.body
        elif isinstance(node, ast.If) and _is_type_checking(node.test):
            # `if TYPE_CHECKING:` не выполняется в рантайме
            guarded = node.body
        for stmt in guarded:
            optional.update(id(sub) for sub in ast.walk(stmt))

    names: set[str] = set()
    for node in ast.walk(tree):
        if id(node) in optional:
            continue
        if isinstance(node, ast.Import):
            names.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            names.add(node.module.split(".")[0])
    return names


def _is_type_checking(test: ast.expr) -> bool:
    return (isinstance(test, ast.Name) and test.id == "TYPE_CHECKING") or (
        isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING"
    )


def _catches_import_error(handler: ast.ExceptHandler) -> bool:
    if handler.type is None:
        return True
    types = handler.type.elts if isinstance(handler.type, ast.Tuple) else [handler.type]
    broad = {"ImportError", "ModuleNotFoundError", "Exception", "BaseException"}
    return any(isinstance(t, ast.Name) and t.id in broad for t in types)
