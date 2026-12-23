import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


def imported_modules(package):
    for path in (ROOT / package).glob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    yield path.name, alias.name
            elif isinstance(node, ast.ImportFrom) and node.module:
                yield path.name, node.module


def files_importing(package, library):
    return {
        name for name, module in imported_modules(package)
        if module.split(".")[0] == library
    }


@pytest.mark.parametrize("package, forbidden", [
    ("core", "gui"),
    ("core", "database"),
    ("core", "PySide6"),
    ("core", "sqlite3"),
    ("database", "gui"),
    ("database", "PySide6"),
    ("gui", "sqlite3"),
    ("gui", "mediapipe"),
])
def test_forbidden_dependency_is_absent(package, forbidden):
    assert files_importing(package, forbidden) == set()


def test_mediapipe_is_isolated_in_one_module():
    assert files_importing("core", "mediapipe") == {"face_mesh.py"}


def test_database_uses_only_security_from_core():
    modules = {
        module for _, module in imported_modules("database")
        if module.split(".")[0] == "core"
    }
    assert modules == {"core.security"}
