"""Test-gated self-rewriting: the model proposes a patch, the patch must pass every gate, only then is it applied.

Pipeline for one rewrite request:
  1. Model answers with SEARCH/REPLACE blocks (small edits, not whole-file rewrites).
  2. Blocks are applied in memory; each SEARCH must match exactly one place.
  3. Gate A: AST + safety policy (SelfImproverEngine._validate_code_safety).
  4. Gate B: the patched file is dropped into a throw-away COPY of the project and
     tests/gate_smoke.py runs there (compile everything, boot the app, self-heal check).
  5. Only if every gate passes is the edit installed in the real project through
     SelfImproverEngine.apply_verified_edit (backup + history + one-click rollback).
Failures are fed back to the model for up to `max_attempts` tries; the real files are never touched on failure.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

SANDBOX_IGNORE = shutil.ignore_patterns(
    ".venv", ".tools", "venv", "env", "__pycache__", ".git", "data", "models",
    "logs", "captures", "node_modules", ".pytest_cache",
)

BLOCK_RE = re.compile(
    r"<{4,10}\s*SEARCH[ \t]*\r?\n(.*?)\r?\n={4,10}[ \t]*\r?\n(.*?)\r?\n?>{4,10}\s*REPLACE",
    re.DOTALL,
)

SYSTEM_PROMPT = (
    "You are a careful senior developer editing ONE file of the MerlinAI project. "
    "Answer with ONLY one or more SEARCH/REPLACE blocks, in exactly this format and nothing else:\n"
    "<<<<<<< SEARCH\n(existing lines copied verbatim)\n=======\n(replacement lines)\n>>>>>>> REPLACE\n"
    "Rules: each SEARCH must match the file exactly and appear only once; keep blocks small; keep indentation; "
    "do not touch unrelated code; do not import packages that are not installed."
)


class PatchError(ValueError):
    """The model's patch could not be parsed or applied."""


class GateFailure(RuntimeError):
    """Every attempt was rejected by a gate; the project files are unchanged."""


def parse_blocks(raw: str) -> list[tuple[str, str]]:
    cleaned = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL | re.IGNORECASE)
    cleaned = re.sub(r"<think>.*$", "", cleaned, flags=re.DOTALL | re.IGNORECASE)
    text = cleaned.replace("```diff", "").replace("```python", "").replace("```", "")
    return [(m.group(1), m.group(2)) for m in BLOCK_RE.finditer(text)]


def apply_blocks(content: str, blocks: list[tuple[str, str]]) -> str:
    text = content.replace("\r\n", "\n")
    for i, (search, replace) in enumerate(blocks, start=1):
        if not search.strip():
            raise PatchError(f"Block {i}: SEARCH is empty.")
        count = text.count(search)
        if count == 1:
            text = text.replace(search, replace, 1)
            continue
        if count > 1:
            raise PatchError(
                f"Block {i}: SEARCH text appears {count} times; include more surrounding lines so it is unique."
            )
        # Fallback: tolerate differences in trailing whitespace only
        lines = text.split("\n")
        s_lines = [ln.rstrip() for ln in search.split("\n")]
        hits = [
            k
            for k in range(len(lines) - len(s_lines) + 1)
            if [ln.rstrip() for ln in lines[k : k + len(s_lines)]] == s_lines
        ]
        if len(hits) != 1:
            raise PatchError(f"Block {i}: SEARCH text was not found in the file; copy the lines verbatim.")
        k = hits[0]
        lines[k : k + len(s_lines)] = replace.split("\n")
        text = "\n".join(lines)
    return text


def select_window(content: str, goal: str, max_chars: int = 9000) -> tuple[str, bool]:
    """Return the whole file if small, otherwise the window of lines most related to the goal."""
    if len(content) <= max_chars:
        return content, False
    lines = content.splitlines()
    words = set(re.findall(r"[a-z_]{4,}", goal.lower()))
    size = max(40, max_chars // 60)
    step = max(1, size // 4)
    best_score, best_start = -1, 0
    for start in range(0, max(1, len(lines) - size + 1), step):
        chunk = " ".join(lines[start : start + size]).lower()
        score = sum(chunk.count(w) for w in words)
        if score > best_score:
            best_score, best_start = score, start
    return "\n".join(lines[best_start : best_start + size])[:max_chars], True


class GatedRewriter:
    def __init__(
        self,
        engine: Any,
        root_dir: Path,
        max_attempts: int = 3,
        gate_timeout_sec: int = 240,
    ) -> None:
        self.engine = engine  # SelfImproverEngine
        self.root_dir = Path(root_dir).resolve()
        self.max_attempts = max_attempts
        self.gate_timeout_sec = gate_timeout_sec

    def rewrite(self, rel_path: str, instruction: str, *, run_smoke_gate: bool = True) -> dict[str, Any]:
        norm = rel_path.strip().replace("\\", "/").lstrip("/")
        target = self.engine._validate_target_path(norm)  # blocks protected / out-of-project files
        if not target.is_file():
            raise GateFailure(f"`{norm}` does not exist.")
        if self.engine.brain is None:
            raise GateFailure("No AI brain is attached.")
        self.engine.brain.ensure_loaded()

        original = target.read_text(encoding="utf-8", errors="replace")
        crlf = "\r\n" in original
        norm_original = original.replace("\r\n", "\n")
        excerpt, is_partial = select_window(norm_original, instruction)
        lang = target.suffix.lstrip(".") or "text"

        base_prompt = (
            f"File: `{norm}`"
            + (" (showing the most relevant excerpt only)" if is_partial else "")
            + f"\n```{lang}\n{excerpt}\n```\n\nTask: {instruction}\n"
            "Reply with SEARCH/REPLACE blocks only."
        )
        user_prompt = base_prompt
        history: list[str] = []

        for attempt in range(1, self.max_attempts + 1):
            raw = self.engine._generate_code_with_gpu(
                SYSTEM_PROMPT,
                user_prompt,
                temperature=min(0.2 + 0.15 * (attempt - 1), 0.6),
                max_tokens=1600,
            )
            try:
                blocks = parse_blocks(raw)
                if not blocks:
                    # Fallback for small files (< 160 lines) when model emitted a complete fenced file
                    fence = re.search(rf"```(?:{re.escape(lang)}|python|javascript|css|html)?\s*\n(.*?)```", raw, re.DOTALL | re.IGNORECASE)
                    if fence and not is_partial and len(norm_original.splitlines()) <= 160:
                        candidate_body = fence.group(1).replace("\r\n", "\n").strip() + "\n"
                        if candidate_body != norm_original and len(candidate_body) >= int(len(norm_original) * 0.6):
                            updated = candidate_body
                            blocks = [("(full-file replacement)", "(updated file)")]
                        else:
                            raise PatchError("Your answer contained no SEARCH/REPLACE blocks.")
                    else:
                        raise PatchError("Your answer contained no SEARCH/REPLACE blocks.")
                else:
                    updated = apply_blocks(norm_original, blocks)
                if updated == norm_original:
                    raise PatchError("The patch did not change the file.")
                final = updated.replace("\n", "\r\n") if crlf else updated
                self.engine._validate_code_safety(norm, final)
                if run_smoke_gate:
                    ok, report = self._run_sandbox_gates({norm: final})
                    if not ok:
                        raise PatchError("Sandbox tests failed:\n" + report)
            except Exception as exc:
                msg = str(exc)[:900]
                history.append(f"attempt {attempt}: {msg.splitlines()[0][:180]}")
                user_prompt = (
                    base_prompt
                    + f"\n\nYour previous patch was rejected:\n{msg}\nFix the problem and answer again using exact <<<<<<< SEARCH / ======= / >>>>>>> REPLACE markers."
                )
                continue

            result = self.engine.apply_verified_edit(
                rel_path=norm,
                new_content=final,
                reason=f"Gated rewrite: {instruction[:90]}",
                origin="gated_rewrite",
            )
            gate_lines = [
                f"- Patch parsed: {len(blocks)} edit block(s)",
                "- AST + safety policy: passed",
                (
                    "- Sandbox copy of the project: compiled, booted, self-heal OK"
                    if run_smoke_gate
                    else "- Bytecode & safety verified (batch smoke gate deferred)"
                ),
                f"- Accepted on attempt {attempt}/{self.max_attempts}",
            ]
            if history:
                gate_lines.append("- Earlier rejected attempts: " + " | ".join(history))
            result["gate_report"] = "\n".join(gate_lines)
            return result

        raise GateFailure(
            f"No acceptable patch after {self.max_attempts} attempts; nothing was changed.\n"
            + "\n".join(f"- {h}" for h in history)
        )

    def verify_multi_file_sandbox(self, edits: dict[str, str]) -> tuple[bool, str]:
        """Run full project smoke gates against multiple candidate file edits at once."""
        return self._run_sandbox_gates(edits)

    def _run_sandbox_gates(self, edits: dict[str, str] | str, new_content: str | None = None) -> tuple[bool, str]:
        if isinstance(edits, str):
            edit_map = {edits: new_content or ""}
        else:
            edit_map = edits
        smoke_rel = Path("tests") / "gate_smoke.py"
        if not (self.root_dir / smoke_rel).exists():
            return False, "tests/gate_smoke.py is missing"
        with tempfile.TemporaryDirectory(prefix="merlin_gate_") as tmp:
            sandbox = Path(tmp) / "project"
            shutil.copytree(self.root_dir, sandbox, ignore=SANDBOX_IGNORE)
            for rel_p, content in edit_map.items():
                dest = sandbox / rel_p
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_text(content, encoding="utf-8", newline="")
            env = os.environ.copy()
            env["MERLINAI_SANDBOX"] = "1"
            env["PYTHONDONTWRITEBYTECODE"] = "1"
            try:
                proc = subprocess.run(
                    [sys.executable, str(smoke_rel)],
                    cwd=str(sandbox),
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=self.gate_timeout_sec,
                )
            except subprocess.TimeoutExpired:
                return False, f"gate_smoke.py timed out after {self.gate_timeout_sec}s"
            out = ((proc.stdout or "") + (proc.stderr or "")).strip()
            return proc.returncode == 0, out[-700:]
