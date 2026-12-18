"""Self-upgraded Codebase Architecture & Live Metrics Skill (100% stdlib AST)."""

from __future__ import annotations

import ast
import os
from pathlib import Path

SKILL_NAME = "codebase_architect"
SKILL_DESCRIPTION = "Scans MerlinAI's live project directory with Python AST to report exact module, class, function, and line counts."
TRIGGERS = ["architecture report", "codebase stats", "codebase metrics", "line count", "count lines"]

_SKIP = {".venv", ".tools", "venv", "env", "__pycache__", ".git", "data", "models", "logs", "node_modules", ".pytest_cache"}


def run(user_message: str) -> str | None:
    low = user_message.lower()
    if not any(t in low for t in TRIGGERS):
        return None

    root = Path(__file__).resolve().parents[2]
    py_count = 0
    py_lines = 0
    classes = 0
    functions = 0
    ui_files = 0
    ui_lines = 0

    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in _SKIP)
        for fname in sorted(filenames):
            p = Path(dirpath) / fname
            if p.suffix == ".py":
                text = p.read_text(encoding="utf-8", errors="replace")
                py_count += 1
                py_lines += len(text.splitlines())
                try:
                    tree = ast.parse(text)
                    for node in ast.walk(tree):
                        if isinstance(node, ast.ClassDef):
                            classes += 1
                        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                            functions += 1
                except SyntaxError:
                    pass
            elif p.suffix in {".html", ".css", ".js"}:
                text = p.read_text(encoding="utf-8", errors="replace")
                ui_files += 1
                ui_lines += len(text.splitlines())

    return (
        f"Live Codebase AST Metrics ({root.as_posix()}): "
        f"{py_count} Python modules ({py_lines:,} lines, {classes} classes, {functions} functions) + "
        f"{ui_files} frontend UI assets ({ui_lines:,} lines)."
    )
