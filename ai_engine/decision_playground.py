"""Sandboxed experimentation and gated application of learned decisions."""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path
from typing import Any

from .gated_rewriter import GatedRewriter


class DecisionPlayground:
    """Tests system-change ideas in a throw-away copy and applies only gated changes."""

    def __init__(self, root_dir: Path, self_improver: Any) -> None:
        self.root_dir = root_dir.resolve()
        self.rewriter = GatedRewriter(self_improver, self.root_dir)
        self.runs_dir = self.root_dir / "data" / "playground_runs"
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        self._index = 0

    def candidates(self) -> list[str]:
        ignored_dirs = {".git", ".venv", ".tools", "__pycache__", "data", "models", "node_modules"}
        candidates: list[str] = []
        for path in sorted(self.root_dir.rglob("*")):
            if not path.is_file():
                continue
            rel = path.relative_to(self.root_dir)
            if any(part in ignored_dirs for part in rel.parts):
                continue
            if rel.as_posix() in {"ai_engine/self_improver.py", "start.bat"}:
                continue
            if rel.suffix.lower() in {".py", ".js", ".css", ".html", ".md"}:
                candidates.append(rel.as_posix())
        return candidates

    def run(
        self,
        subject: str,
        decision: str,
        rationale: str,
        confidence: float,
    ) -> dict[str, Any]:
        candidates = self.candidates()
        if not candidates:
            raise RuntimeError("No safe playground candidates were found.")

        rel_path = candidates[self._index % len(candidates)]
        self._index += 1
        run_id = f"{int(time.time())}-{subject[:24].replace(' ', '_').lower()}"
        sandbox = self.runs_dir / run_id
        sandbox.mkdir(parents=True, exist_ok=False)
        shutil.copytree(
            self.root_dir,
            sandbox / "project",
            ignore=shutil.ignore_patterns(
                ".git", ".venv", ".tools", "__pycache__", "data", "models", "node_modules"
            ),
        )

        instruction = (
            f"Decision for '{subject}': {decision}\n"
            f"Rationale: {rationale}\n"
            f"Confidence: {confidence:.2f}\n"
            "Make one conservative, measurable improvement related to this decision. "
            "Preserve public behavior, improve reliability or maintainability, and never "
            "remove safety checks. Keep the change small."
        )
        manifest: dict[str, Any] = {
            "run_id": run_id,
            "subject": subject,
            "candidate": rel_path,
            "decision": decision,
            "rationale": rationale,
            "confidence": confidence,
            "instruction": instruction,
        }

        try:
            result = self.rewriter.rewrite(rel_path, instruction)
            manifest["status"] = "applied"
            manifest["result"] = result
        except Exception as exc:
            manifest["status"] = "rejected"
            manifest["error"] = str(exc)[:2000]

        (sandbox / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return manifest
