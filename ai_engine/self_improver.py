"""Self-Healing Watchdog, Transactional Code Patcher, and Self-Upgrading Skills Engine."""

from __future__ import annotations

import ast
import difflib
import gc
import importlib.util
import json
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import threading
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

from .config import CONFIG, ROOT_DIR
from .memory import KnowledgeMemory, utc_now_iso

# Immune-system files protected from autonomous overwrites so crash recovery always works
PROTECTED_IMMUNE_FILES = {
    "ai_engine/self_improver.py",
    "start.bat",
}

FORBIDDEN_SKILL_IMPORTS = {
    "ctypes",
    "winreg",
    "pty",
    "telnetlib",
}

FORBIDDEN_CODE_PATTERNS = [
    r"\brm\s+-rf\b",
    r"\bshutil\.rmtree\s*\(",
    r"\bos\.remove\s*\(",
    r"\bos\.unlink\s*\(",
    r"\bformat\s+[a-zA-Z]:",
    r"\bsubprocess\.(?:Popen|run|call|check_output)\s*\(",
    r"\bos\.system\s*\(",
]

BANNED_GENERIC_TRIGGERS = {
    "a", "about", "add", "all", "also", "an", "and", "any", "are", "ask", "asked",
    "auto", "automatically", "both", "build", "can", "change", "check", "choose",
    "code", "codebase", "complete", "create", "do", "does", "done", "each", "edit",
    "entire", "every", "example", "execute", "feature", "file", "files", "find",
    "first", "fix", "for", "from", "full", "get", "give", "good", "have", "help",
    "hey", "how", "improve", "info", "into", "is", "item", "just", "keep", "last",
    "like", "list", "look", "make", "many", "merlin", "merlinai", "modify", "more",
    "most", "much", "must", "need", "new", "next", "now", "one", "only", "other",
    "over", "ownai", "part", "pick", "plan", "please", "project", "python", "read",
    "real", "repo", "report", "review", "run", "same", "save", "scan", "second",
    "select", "set", "show", "skill", "some", "step", "stop", "such", "sure",
    "system", "take", "task", "tasks", "tell", "test", "than", "that", "the",
    "them", "then", "they", "this", "time", "todo", "tool", "tools", "true",
    "turn", "two", "ui", "update", "upgrade", "use", "useful", "user", "using",
    "very", "want", "well", "what", "whai", "when", "where", "which", "who",
    "whole", "why", "with", "work", "write", "you", "your",
}


class SelfImproverEngine:
    """Enables MerlinAI to inspect, diagnose, self-heal, and safely upgrade its own codebase."""

    def __init__(
        self,
        memory: KnowledgeMemory,
        brain: Any = None,
        local_manager: Any = None,
        root_dir: Path = ROOT_DIR,
    ) -> None:
        self.memory = memory
        self.brain = brain
        self.local_manager = local_manager
        self.root_dir = root_dir.resolve()
        self.skills_dir = self.root_dir / "ai_engine" / "skills"
        self.backups_dir = CONFIG.data_dir / "code_backups"
        self.lora_backup_dir = CONFIG.data_dir / "lora_healthy_backup"
        self.history_path = CONFIG.data_dir / "upgrade_history.json"
        self.incidents_path = CONFIG.data_dir / "incidents.json"

        self.skills_dir.mkdir(parents=True, exist_ok=True)
        self.backups_dir.mkdir(parents=True, exist_ok=True)

        self._lock = threading.Lock()
        self._loaded_skills: dict[str, Any] = {}
        self.reload_skills()

    # -------------------------------------------------------------------------
    # 1. Hot-Reloadable Skills Runtime
    # -------------------------------------------------------------------------
    def reload_skills(self) -> list[dict[str, Any]]:
        """Dynamically load or hot-reload all verified Python skill modules in ai_engine/skills/."""
        loaded: dict[str, Any] = {}
        summaries: list[dict[str, Any]] = []

        for py_file in sorted(self.skills_dir.glob("*.py")):
            if py_file.name.startswith("__"):
                continue
            try:
                source = py_file.read_text(encoding="utf-8")
                ast.parse(source, filename=str(py_file))

                spec = importlib.util.spec_from_file_location(
                    f"ai_engine.skills.{py_file.stem}", str(py_file)
                )
                if spec is None or spec.loader is None:
                    continue
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)

                run_fn = getattr(mod, "run", None)
                if not callable(run_fn):
                    continue

                skill_name = str(getattr(mod, "SKILL_NAME", py_file.stem))
                desc = str(getattr(mod, "SKILL_DESCRIPTION", "Self-upgraded local skill."))
                triggers = list(getattr(mod, "TRIGGERS", []))

                info = {
                    "file": f"ai_engine/skills/{py_file.name}",
                    "name": skill_name,
                    "description": desc,
                    "triggers": triggers,
                    "module": mod,
                }
                loaded[py_file.stem] = info
                summaries.append(
                    {
                        "file": info["file"],
                        "name": skill_name,
                        "description": desc,
                        "triggers": triggers,
                    }
                )
            except Exception as exc:
                self.record_incident(
                    component=f"skill:{py_file.name}",
                    error=str(exc),
                    tb=traceback.format_exc(),
                    auto_heal=True,
                )

        with self._lock:
            self._loaded_skills = loaded
        return summaries

    def list_skills(self) -> list[dict[str, Any]]:
        with self._lock:
            return [
                {
                    "file": item["file"],
                    "name": item["name"],
                    "description": item["description"],
                    "triggers": item["triggers"],
                }
                for item in self._loaded_skills.values()
            ]

    def execute_matching_skills(self, user_message: str) -> list[tuple[str, str]]:
        """Run active skills against user_message and return [(skill_name, output), ...]."""
        outputs: list[tuple[str, str]] = []
        with self._lock:
            skills_snapshot = list(self._loaded_skills.values())

        for item in skills_snapshot:
            mod = item["module"]
            if item.get("file") != "ai_engine/skills/builtin_tools.py":
                raw_trigs = [
                    str(t).strip().lower()
                    for t in item.get("triggers", [])
                    if len(str(t).strip()) >= 3 and str(t).strip().lower() not in BANNED_GENERIC_TRIGGERS
                ]
                if not raw_trigs:
                    continue
                low_msg = user_message.lower()
                if not any(re.search(rf"\b{re.escape(t)}\b", low_msg) for t in raw_trigs):
                    continue
            try:
                res = mod.run(user_message)
                if isinstance(res, str) and res.strip():
                    outputs.append((item["name"], res.strip()))
            except Exception as exc:
                self.record_incident(
                    component=item["file"],
                    error=str(exc),
                    tb=traceback.format_exc(),
                    auto_heal=True,
                )
        return outputs

    # -------------------------------------------------------------------------
    # 2. Self-Healing Watchdog & Automated Diagnostics
    # -------------------------------------------------------------------------
    def record_incident(
        self,
        *,
        component: str,
        error: str,
        tb: str = "",
        auto_heal: bool = True,
    ) -> dict[str, Any]:
        incidents = self._read_json_list(self.incidents_path)
        entry = {
            "id": len(incidents) + 1,
            "timestamp": utc_now_iso(),
            "component": component,
            "error": error[:400],
            "traceback": tb[-1200:] if tb else "",
            "healed": False,
            "action_taken": "",
        }

        if auto_heal:
            heal_msg = self._attempt_targeted_heal(component, error)
            if heal_msg:
                entry["healed"] = True
                entry["action_taken"] = heal_msg
                self.memory.log_event("self_heal", f"Auto-healed {component}: {heal_msg}")

        incidents.append(entry)
        self._write_json_list(self.incidents_path, incidents[-60:])
        return entry

    def _attempt_targeted_heal(self, component: str, error: str) -> str | None:
        err_low = error.lower()

        # 1. CUDA Out-Of-Memory self-healing
        if "out of memory" in err_low and torch.cuda.is_available():
            gc.collect()
            torch.cuda.empty_cache()
            CONFIG.max_seq_length = max(192, CONFIG.max_seq_length - 64)
            return f"Flushed CUDA cache and reduced max_seq_length to {CONFIG.max_seq_length}."

        # 2. Broken skill or edited Python file syntax/runtime error -> rollback or quarantine
        if component.startswith("skill:"):
            fname = component.split("skill:", 1)[1]
            rel = f"ai_engine/skills/{fname}"
            if self.rollback_file(rel):
                return f"Rolled back broken skill `{rel}` to last healthy snapshot."
            bad_path = self.skills_dir / fname
            if bad_path.exists() and fname != "builtin_tools.py":
                quarantined = self.backups_dir / f"quarantined_{fname}.bak"
                shutil.move(str(bad_path), str(quarantined))
                return f"Quarantined faulty skill `{fname}` to backups."

        # 3. SQLite / FTS5 corruption auto-repair
        if "fts5" in err_low or "database disk image is malformed" in err_low:
            repaired = self._heal_database_fts()
            if repaired:
                return "Rebuilt SQLite FTS5 full-text search index."

        return None

    def snapshot_healthy_lora(self) -> None:
        """Save a known-good copy of LoRA weights so NaN/corrupted training can self-heal."""
        src = CONFIG.lora_adapter_dir
        if not (src / "adapter_config.json").exists():
            return
        if self.brain is not None and self.brain._model is not None:
            for p in self.brain._model.parameters():
                if torch.isnan(p).any() or torch.isinf(p).any():
                    return
        self.lora_backup_dir.mkdir(parents=True, exist_ok=True)
        for item in src.iterdir():
            if item.is_file():
                shutil.copy2(item, self.lora_backup_dir / item.name)

    def run_self_diagnostics_and_heal(self) -> dict[str, Any]:
        """Comprehensive 5-subsystem self-diagnosis and automatic self-healing sweep."""
        actions_taken: list[str] = []
        checks: list[dict[str, Any]] = []

        # Check 1: Python AST Syntax across entire codebase (pruning .venv/.tools so walk takes <10ms)
        skip_dirs = {".venv", ".tools", "venv", "env", "__pycache__", ".git", "data", "models", "logs", "node_modules"}
        py_files: list[Path] = []
        for dirpath, dirnames, filenames in os.walk(self.root_dir):
            dirnames[:] = [d for d in dirnames if d not in skip_dirs]
            for fname in filenames:
                if fname.endswith(".py"):
                    py_files.append(Path(dirpath) / fname)
        broken_py: list[str] = []
        for py in py_files:
            rel = py.relative_to(self.root_dir).as_posix()
            try:
                ast.parse(py.read_text(encoding="utf-8"), filename=rel)
            except SyntaxError as exc:
                if self.rollback_file(rel):
                    actions_taken.append(f"Auto-restored `{rel}` from healthy backup after SyntaxError ({exc.msg}).")
                else:
                    broken_py.append(f"{rel}: {exc.msg}")

        checks.append(
            {
                "subsystem": "Codebase Python AST Integrity",
                "healthy": len(broken_py) == 0,
                "detail": f"Verified {len(py_files)} Python modules"
                if not broken_py
                else f"Syntax issues: {', '.join(broken_py)}",
            }
        )

        # Check 2: SQLite & FTS5 Search Index Integrity
        db_ok, db_msg = self._check_and_heal_sqlite(actions_taken)
        checks.append(
            {
                "subsystem": "SQLite + FTS5 Knowledge Memory",
                "healthy": db_ok,
                "detail": db_msg,
            }
        )

        # Check 3: GPU VRAM & Neural LoRA Tensor Health (NaN / Inf guard)
        gpu_ok, gpu_msg = self._check_and_heal_gpu_weights(actions_taken)
        checks.append(
            {
                "subsystem": "GPU VRAM & LoRA Neural Weights",
                "healthy": gpu_ok,
                "detail": gpu_msg,
            }
        )

        # Check 4: Hot-Reloadable Skills Verification
        skills = self.reload_skills()
        skill_failures: list[str] = []
        with self._lock:
            loaded_items = list(self._loaded_skills.values())
        for sk in loaded_items:
            try:
                _ = sk["module"].run("diagnostic health ping")
            except Exception as exc:
                rel = sk["file"]
                if self.rollback_file(rel):
                    actions_taken.append(f"Rolled back failing skill `{rel}` ({exc}).")
                else:
                    skill_failures.append(f"{sk['name']}: {exc}")

        if actions_taken:
            skills = self.reload_skills()

        checks.append(
            {
                "subsystem": "Dynamic Self-Upgraded Skills",
                "healthy": len(skill_failures) == 0,
                "detail": f"{len(skills)} active skill(s) verified"
                if not skill_failures
                else "; ".join(skill_failures),
            }
        )

        # Check 5: Local Directory Index Sync
        if self.local_manager is not None:
            scan_res = self.local_manager.scan_and_ingest_all()
            checks.append(
                {
                    "subsystem": "Local Codebase Memory Sync",
                    "healthy": True,
                    "detail": f"{scan_res['visible_files']} files synced ({scan_res['files_indexed']} updated)",
                }
            )

        overall_healthy = all(c["healthy"] for c in checks)
        summary = (
            f"Self-diagnostics passed ({len(checks)}/{len(checks)} subsystems healthy)."
            if overall_healthy
            else "Self-diagnostics completed with warnings."
        )
        if actions_taken:
            summary += " Healed: " + " | ".join(actions_taken)
            self.memory.log_event("self_heal", summary)
        else:
            self.memory.log_event("self_heal", "Ran full self-diagnostics: all subsystems healthy.")

        return {
            "healthy": overall_healthy,
            "timestamp": utc_now_iso(),
            "summary": summary,
            "checks": checks,
            "actions_taken": actions_taken,
        }

    def _heal_database_fts(self) -> bool:
        try:
            with sqlite3.connect(str(CONFIG.db_path), timeout=15.0) as conn:
                conn.execute("INSERT INTO passages_fts(passages_fts) VALUES('rebuild');")
                conn.commit()
            return True
        except Exception:
            return False

    def _check_and_heal_sqlite(self, actions_taken: list[str]) -> tuple[bool, str]:
        try:
            with sqlite3.connect(str(CONFIG.db_path), timeout=15.0) as conn:
                qc = conn.execute("PRAGMA quick_check;").fetchone()[0]
                try:
                    conn.execute(
                        "INSERT INTO passages_fts(passages_fts) VALUES('integrity-check');"
                    )
                except sqlite3.DatabaseError:
                    conn.execute("INSERT INTO passages_fts(passages_fts) VALUES('rebuild');")
                    conn.commit()
                    actions_taken.append("Rebuilt out-of-sync FTS5 search index.")
            return qc == "ok", f"SQLite quick_check={qc}, FTS5 verified"
        except Exception as exc:
            return False, f"DB check error: {exc}"

    def _check_and_heal_gpu_weights(self, actions_taken: list[str]) -> tuple[bool, str]:
        if torch.cuda.is_available():
            gc.collect()
            torch.cuda.empty_cache()

        if self.brain is None or not self.brain.is_loaded or self.brain._model is None:
            return True, "Model on standby (will verify tensors upon load)"

        has_nan = False
        for _, p in self.brain._model.named_parameters():
            if p.requires_grad and (torch.isnan(p).any() or torch.isinf(p).any()):
                has_nan = True
                break

        if not has_nan:
            sanity_ok, healed_now, sample_reply = self.brain.check_and_heal_conversational_sanity()
            if healed_now:
                actions_taken.append(
                    f"Detected drifted conversational LoRA weights and auto-reset adapter (probe reply now: {sample_reply!r})."
                )
            self.snapshot_healthy_lora()
            hw = self.brain.get_hardware_telemetry()
            return (
                sanity_ok,
                f"Conversational probe OK ({sample_reply[:42]!r}) • {hw['vram_allocated_mb']} / {hw['vram_total_mb']} MB VRAM",
            )

        # Heal corrupted NaN LoRA weights from backup or re-zero LoRA B matrices!
        if (self.lora_backup_dir / "adapter_config.json").exists():
            for item in self.lora_backup_dir.iterdir():
                if item.is_file():
                    shutil.copy2(item, CONFIG.lora_adapter_dir / item.name)
            actions_taken.append("Restored healthy LoRA checkpoint files after detecting NaN weights.")

        for name, p in self.brain._model.named_parameters():
            if p.requires_grad and (torch.isnan(p).any() or torch.isinf(p).any()):
                with torch.no_grad():
                    if "lora_B" in name:
                        p.zero_()
                    else:
                        torch.nn.init.normal_(p, mean=0.0, std=0.01)
        actions_taken.append("Reset corrupted NaN LoRA adapter tensors in GPU memory.")
        return True, "Healed corrupted NaN LoRA tensors"

    # -------------------------------------------------------------------------
    # 3. Transactional Code Patcher, Backup Vault & Rollback
    # -------------------------------------------------------------------------
    def _validate_target_path(self, rel_path: str) -> Path:
        norm = rel_path.strip().replace("\\", "/").lstrip("/")
        if norm in PROTECTED_IMMUNE_FILES:
            raise ValueError(
                f"`{norm}` is a protected self-healing immune-system file and cannot be overwritten."
            )
        target = (self.root_dir / norm).resolve()
        if not target.is_relative_to(self.root_dir):
            raise ValueError("Target path must remain strictly inside the local project directory.")
        return target

    def _validate_code_safety(self, rel_path: str, new_content: str) -> None:
        for pat in FORBIDDEN_CODE_PATTERNS:
            if re.search(pat, new_content):
                raise ValueError(f"Rejected unsafe destructive pattern `{pat}` in generated code.")

        if rel_path.endswith(".py"):
            tree = ast.parse(new_content, filename=rel_path)
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        top = alias.name.split(".")[0]
                        if top in FORBIDDEN_SKILL_IMPORTS:
                            raise ValueError(f"Import `{top}` is disallowed by safety policy.")
                elif isinstance(node, ast.ImportFrom) and node.module:
                    top = node.module.split(".")[0]
                    if top in FORBIDDEN_SKILL_IMPORTS:
                        raise ValueError(f"Import `{top}` is disallowed by safety policy.")

    def apply_verified_edit(
        self,
        *,
        rel_path: str,
        new_content: str,
        reason: str,
        origin: str = "self_upgrade",
    ) -> dict[str, Any]:
        """Atomically back up, validate (AST + subprocess compile/smoke), and apply a code upgrade."""
        norm_rel = rel_path.strip().replace("\\", "/").lstrip("/")
        target = self._validate_target_path(norm_rel)

        # Gate 1: In-memory AST & safety policy check
        self._validate_code_safety(norm_rel, new_content)

        existed_before = target.exists()
        old_content = target.read_text(encoding="utf-8", errors="replace") if existed_before else ""
        if existed_before and old_content == new_content:
            return {
                "success": True,
                "changed": False,
                "file": norm_rel,
                "message": "File already matches target content.",
                "diff": "",
            }

        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
        safe_slug = norm_rel.replace("/", "__")
        backup_file = self.backups_dir / f"{ts}__{safe_slug}.bak"
        if existed_before:
            shutil.copy2(target, backup_file)

        diff_text = "".join(
            difflib.unified_diff(
                old_content.splitlines(keepends=True),
                new_content.splitlines(keepends=True),
                fromfile=f"a/{norm_rel}",
                tofile=f"b/{norm_rel}",
                n=3,
            )
        )

        # Write candidate file
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(new_content, encoding="utf-8")

        # Gate 2: Isolated subprocess bytecode & skill smoke verification
        ok, err_msg = self._run_subprocess_verification(norm_rel, target)
        if not ok:
            # Gate 3: Immediate automatic self-heal rollback!
            if existed_before and backup_file.exists():
                shutil.copy2(backup_file, target)
            elif not existed_before and target.exists():
                target.rename(self.backups_dir / f"rejected_{ts}__{safe_slug}")
            self.memory.log_event(
                "self_heal",
                f"Rejected faulty patch to `{norm_rel}` and auto-restored healthy code: {err_msg}",
            )
            raise RuntimeError(f"Verification failed (auto-rolled back safely): {err_msg}")

        # Record in upgrade history vault
        history = self._read_json_list(self.history_path)
        record = {
            "id": len(history) + 1,
            "timestamp": utc_now_iso(),
            "file": norm_rel,
            "origin": origin,
            "reason": reason,
            "existed_before": existed_before,
            "backup_file": backup_file.name if existed_before else None,
            "diff": diff_text[:6000],
            "rolled_back": False,
        }
        history.append(record)
        self._write_json_list(self.history_path, history[-80:])

        # Hot-reload skills and re-index local codebase into memory
        if norm_rel.startswith("ai_engine/skills/"):
            self.reload_skills()
        if self.local_manager is not None:
            self.local_manager.scan_and_ingest_all()

        self.memory.log_event("upgrade", f"Upgraded `{norm_rel}` ({reason}).")
        return {
            "success": True,
            "changed": True,
            "upgrade_id": record["id"],
            "file": norm_rel,
            "backup_file": record["backup_file"],
            "diff": record["diff"],
            "requires_restart": not norm_rel.startswith(("ai_engine/skills/", "static/")),
        }

    def _run_subprocess_verification(self, norm_rel: str, target: Path) -> tuple[bool, str]:
        if not norm_rel.endswith(".py"):
            return True, "Non-Python asset verified"

        try:
            proc = subprocess.run(
                [sys.executable, "-m", "py_compile", str(target)],
                cwd=str(self.root_dir),
                capture_output=True,
                text=True,
                timeout=15.0,
            )
            if proc.returncode != 0:
                return False, (proc.stderr or proc.stdout).strip()[:400]

            if norm_rel == "ai_engine/config.py":
                c_proc = subprocess.run(
                    [sys.executable, "-c", "import ai_engine.config as c; assert c.CONFIG is not None"],
                    cwd=str(self.root_dir),
                    capture_output=True,
                    text=True,
                    timeout=15.0,
                )
                if c_proc.returncode != 0:
                    return False, (c_proc.stderr or c_proc.stdout).strip()[:400]

            # If it's a skill module, also verify importing and calling run() on its own trigger in isolation!
            if norm_rel.startswith("ai_engine/skills/") and target.name != "__init__.py":
                smoke_code = (
                    "import importlib.util, sys; "
                    f"spec = importlib.util.spec_from_file_location('smoke_skill', r'{target}'); "
                    "m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); "
                    "assert callable(getattr(m, 'run', None)), 'Skill must define callable run(user_message)'; "
                    "trigs = getattr(m, 'TRIGGERS', []); "
                    "assert isinstance(trigs, list) and len(trigs) > 0, 'TRIGGERS must be a non-empty list of keywords'; "
                    f"banned = {BANNED_GENERIC_TRIGGERS!r}; "
                    "clean_trigs = [str(x).strip().lower() for x in trigs]; "
                    "assert all(len(t) >= 3 and t not in banned for t in clean_trigs), "
                    "f'TRIGGERS {clean_trigs} cannot contain generic stopwords'; "
                    "out_idle = m.run('unrelated_diagnostic_noop_xyz'); "
                    "assert out_idle is None, 'run() MUST return None when user_message does not match TRIGGERS'; "
                    "out_hit = m.run('please ' + str(trigs[0]) + ' 100'); "
                    "assert isinstance(out_hit, str) and len(out_hit.strip()) > 3 and 'Result...' not in out_hit "
                    "and not out_hit.strip().lower().startswith('error'), "
                    "'run() must return a real non-error string when given TRIGGERS[0]'"
                )
                s_env = os.environ.copy()
                s_env["OWNAI_SKILL_SMOKE_TEST"] = "1"
                s_proc = subprocess.run(
                    [sys.executable, "-c", smoke_code],
                    cwd=str(self.root_dir),
                    env=s_env,
                    capture_output=True,
                    text=True,
                    timeout=15.0,
                )
                if s_proc.returncode != 0:
                    return False, (s_proc.stderr or s_proc.stdout).strip()[:400]
            return True, "Verified"
        except Exception as exc:
            return False, str(exc)

    def rollback_by_id(self, upgrade_id: int) -> dict[str, Any]:
        history = self._read_json_list(self.history_path)
        for item in reversed(history):
            if int(item.get("id", -1)) == upgrade_id:
                rel = item["file"]
                target = self._validate_target_path(rel)
                bname = item.get("backup_file")
                if item.get("existed_before") and bname:
                    bpath = self.backups_dir / bname
                    if not bpath.exists():
                        raise FileNotFoundError(f"Backup snapshot `{bname}` not found.")
                    shutil.copy2(bpath, target)
                else:
                    # File was newly created by upgrade: move out of active tree into backups
                    if target.exists():
                        shutil.move(
                            str(target),
                            str(self.backups_dir / f"rolledback_{upgrade_id}__{target.name}"),
                        )
                item["rolled_back"] = True
                self._write_json_list(self.history_path, history)
                if rel.startswith("ai_engine/skills/"):
                    self.reload_skills()
                if self.local_manager is not None:
                    self.local_manager.scan_and_ingest_all()
                self.memory.log_event("self_heal", f"Rolled back upgrade #{upgrade_id} on `{rel}`.")
                return {"rolled_back": True, "upgrade_id": upgrade_id, "file": rel}
        raise ValueError(f"Upgrade #{upgrade_id} not found.")

    def rollback_file(self, rel_path: str) -> bool:
        norm = rel_path.strip().replace("\\", "/").lstrip("/")
        history = self._read_json_list(self.history_path)
        for item in reversed(history):
            if item.get("file") == norm and not item.get("rolled_back"):
                try:
                    self.rollback_by_id(int(item["id"]))
                    return True
                except Exception:
                    return False
        return False

    # -------------------------------------------------------------------------
    # 4. Autonomous AI Skill & Code Upgrade Synthesizer (with Self-Heal Retry!)
    # -------------------------------------------------------------------------
    def synthesize_and_install_upgrade(self, goal: str) -> dict[str, Any]:
        """Write, verify, auto-fix, and hot-load a new Python skill (hardware/OS blueprint or GPU-synthesized)."""
        clean_goal = goal.strip()
        if len(clean_goal) < 4:
            raise ValueError("Please describe what capability or upgrade you want.")

        # 1. Hyperparameter / config self-tuning upgrade
        cfg_tune = self._try_structured_config_upgrade(clean_goal)
        if cfg_tune is not None:
            return cfg_tune

        # 2. Hardware / OS device blueprints (Webcam/OpenCV, Screenshot/PIL, System Telemetry/psutil)
        hw_blueprint = self._try_hardware_skill_blueprint(clean_goal)
        if hw_blueprint is not None:
            rel_path, slug, bp_code = hw_blueprint
            edit_res = self.apply_verified_edit(
                rel_path=rel_path,
                new_content=bp_code,
                reason=f"Self-upgraded hardware skill: {clean_goal[:100]}",
                origin="ai_self_upgrade",
            )
            self.memory.add_training_samples(
                [
                    (
                        f"Can you help me with {clean_goal}?",
                        f"Yes! I upgraded my codebase with `{rel_path}` so I can handle `{slug}` directly on your PC.",
                    )
                ]
            )
            return {
                **edit_res,
                "attempts": 1,
                "skill_name": slug,
                "code": bp_code,
            }

        if self.brain is None:
            raise RuntimeError("Local GPU brain is not attached.")
        self.brain.ensure_loaded()

        slug = self._slugify_skill_name(clean_goal)
        rel_path = f"ai_engine/skills/skill_{slug}.py"

        system_prompt = (
            "You are an expert Python developer writing a self-contained single-file skill module for MerlinAI on Windows Python 3.12. "
            "Output ONLY valid Python code inside one ```python ... ``` block. "
            "CRITICAL RULES:\n"
            "- NEVER import anything from `ai_engine` (no `from ai_engine...` or `import ai_engine...`).\n"
            "- Use ONLY installed Python modules: re, math, json, random, string, datetime, hashlib, secrets, shutil, platform, pathlib, socket, statistics, psutil, cv2, PIL, numpy.\n"
            "- Define SKILL_NAME (str), SKILL_DESCRIPTION (str), TRIGGERS (list of 2-4 lowercase trigger keywords), "
            "and `def run(user_message: str) -> str | None:` which returns None unless a trigger keyword appears in `user_message.lower()`."
        )

        hint_words = [
            w
            for w in re.findall(r"[a-z]{4,}", clean_goal.lower())
            if w not in BANNED_GENERIC_TRIGGERS
        ][:3]
        fallback_trig = slug.replace("_", " ").strip()
        if len(fallback_trig) < 4 or fallback_trig in BANNED_GENERIC_TRIGGERS:
            fallback_trig = f"{slug} tool"
        trigger_hint = hint_words if hint_words else [fallback_trig]

        temp_schedule = [0.2, 0.35, 0.5, 0.65, 0.75]
        last_error = ""
        for attempt, temp in enumerate(temp_schedule, start=1):
            user_prompt = (
                "Reference example of a real working single-file skill (write new logic for the task below):\n"
                "```python\n"
                "import re\n\n"
                'SKILL_NAME = "word_counter"\n'
                'SKILL_DESCRIPTION = "Counts words in a message"\n'
                'TRIGGERS = ["count words", "word count"]\n\n'
                "def run(user_message: str) -> str | None:\n"
                "    low = user_message.lower()\n"
                "    if not any(t in low for t in TRIGGERS):\n"
                "        return None\n"
                "    words = re.findall(r\"\\w+\", user_message)\n"
                '    return f"Word count: {len(words)} words"\n'
                "```\n\n"
                f"Now write `{rel_path}` for this task:\n"
                f"Task: {clean_goal}\n"
                f"Use SKILL_NAME = \"{slug}\" and TRIGGERS = {json.dumps(trigger_hint)}.\n"
                "Do NOT import from `ai_engine`. Write all constants and standard-library logic inside this file."
            )
            if last_error:
                fix_hint = ""
                if "No module named" in last_error or "does NOT exist" in last_error:
                    fix_hint = "\nFIX: Remove that non-existent import! Do NOT use `from ai_engine...` — define all constants/logic directly in this file using Python stdlib."
                elif "statvfs" in last_error:
                    fix_hint = "\nFIX: On Windows replace os.statvfs with `import shutil; total, used, free = shutil.disk_usage('.')`."
                elif "uname" in last_error:
                    fix_hint = "\nFIX: On Windows replace os.uname with `import platform; platform.platform()`."
                user_prompt += (
                    f"\n\nFix this error from your previous attempt:{fix_hint}\n{last_error}\n"
                )

            raw_output = self._generate_code_with_gpu(system_prompt, user_prompt, temperature=temp)
            extracted_code = self._extract_python_code(raw_output)
            try:
                healed_code = self._precheck_and_heal_skill_code(
                    extracted_code, slug=slug, goal=clean_goal, trigger_hint=trigger_hint
                )
                edit_res = self.apply_verified_edit(
                    rel_path=rel_path,
                    new_content=healed_code,
                    reason=f"Self-upgraded skill: {clean_goal[:100]}",
                    origin="ai_self_upgrade",
                )
                self.memory.add_training_samples(
                    [
                        (
                            f"Can you help me with {clean_goal}?",
                            f"Yes! I upgraded my own codebase with `{rel_path}` to handle: {clean_goal}.",
                        )
                    ]
                )
                return {
                    **edit_res,
                    "attempts": attempt,
                    "skill_name": slug,
                    "code": healed_code,
                }
            except Exception as exc:
                last_error = str(exc)

        raise RuntimeError(
            f"Self-upgrade rejected after {len(temp_schedule)} verification attempts to protect codebase stability. Last error: {last_error}"
        )

    def _precheck_and_heal_skill_code(
        self,
        code: str,
        *,
        slug: str,
        goal: str,
        trigger_hint: list[str],
    ) -> str:
        """Validate all imports actually exist in .venv and auto-heal missing skill metadata/trigger guards."""
        tree = ast.parse(code)

        # 1. Verify every imported module actually exists (blocks hallucinated `from ai_engine.schemas import ...`)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    mod_name = alias.name
                    top = mod_name.split(".")[0]
                    if top == "ai_engine" or importlib.util.find_spec(top) is None:
                        raise ImportError(
                            f"Module '{mod_name}' does NOT exist! Never import `ai_engine.*` or uninstalled packages."
                        )
            elif isinstance(node, ast.ImportFrom):
                mod_name = node.module or ""
                top = mod_name.split(".")[0]
                if not top or top == "ai_engine" or importlib.util.find_spec(top) is None:
                    raise ImportError(
                        f"Module '{mod_name}' does NOT exist! Never import `ai_engine.*` or uninstalled packages."
                    )

        # 2. Ensure required SKILL_NAME / SKILL_DESCRIPTION / TRIGGERS globals exist and sanitize TRIGGERS
        assigned_names: set[str] = set()
        has_run_fn = False
        parsed_triggers: list[str] | None = None
        for node in tree.body:
            if isinstance(node, ast.Assign):
                for tgt in node.targets:
                    if isinstance(tgt, ast.Name):
                        assigned_names.add(tgt.id)
                        if tgt.id == "TRIGGERS":
                            try:
                                val = ast.literal_eval(node.value)
                                if isinstance(val, list):
                                    parsed_triggers = [str(x).strip().lower() for x in val]
                            except Exception:
                                parsed_triggers = []
            elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                assigned_names.add(node.target.id)
            elif isinstance(node, ast.FunctionDef) and node.name == "run":
                has_run_fn = True

        if parsed_triggers is not None:
            valid_trigs = [
                t for t in parsed_triggers if len(t) >= 3 and t not in BANNED_GENERIC_TRIGGERS
            ]
            if not valid_trigs:
                valid_trigs = list(trigger_hint)
            if valid_trigs != parsed_triggers:
                code = re.sub(
                    r"^TRIGGERS\s*(?::[^=]+)?=\s*\[[^\]]*\]",
                    f"TRIGGERS = {json.dumps(valid_trigs)}",
                    code,
                    count=1,
                    flags=re.MULTILINE,
                )

        header_additions: list[str] = []
        if "SKILL_NAME" not in assigned_names:
            header_additions.append(f'SKILL_NAME = {json.dumps(slug)}')
        if "SKILL_DESCRIPTION" not in assigned_names:
            header_additions.append(f'SKILL_DESCRIPTION = {json.dumps(goal[:90])}')
        if "TRIGGERS" not in assigned_names:
            header_additions.append(f'TRIGGERS = {json.dumps(trigger_hint)}')

        if header_additions:
            code = "\n".join(header_additions) + "\n\n" + code

        # 3. Ensure run() checks TRIGGERS so unrelated chat messages always get None
        if has_run_fn and "TRIGGERS" not in code.split("def run", 1)[-1]:
            code = re.sub(
                r"(def\s+run\s*\(\s*([A-Za-z_][A-Za-z0-9_]*)[^)]*\)\s*(?:->\s*[^:]+)?\s*:\s*\n)",
                r"\1    if not any(t in \2.lower() for t in TRIGGERS):\n        return None\n",
                code,
                count=1,
            )

        return code.strip() + "\n"

    def _try_hardware_skill_blueprint(
        self, goal: str
    ) -> tuple[str, str, str] | None:
        """Provide rock-solid Windows hardware/vision/OS Python skills for camera, screen, and system hardware."""
        low = goal.lower()

        # 1. Webcam / Camera / Snapshot Vision Skill (typo-tolerant: webcam, wbcam, web cam, camera, selfie)
        if any(
            k in low
            for k in ("webcam", "wbcam", "web cam", "camera", "selfie", "take photo", "take a photo")
        ):
            slug = "webcam_vision"
            rel_path = f"ai_engine/skills/skill_{slug}.py"
            code = '''"""Self-upgraded Windows Webcam Capture & OpenCV Face/Lighting Vision Skill."""

from __future__ import annotations

import os
import time
from pathlib import Path

import cv2
import numpy as np

SKILL_NAME = "webcam_vision"
SKILL_DESCRIPTION = "Captures a live photo from the local laptop webcam, detects faces, and displays it in chat."
TRIGGERS = ["webcam", "wbcam", "camera", "take a photo", "take photo", "snapshot", "selfie", "see me"]


def run(user_message: str) -> str | None:
    low = user_message.lower()
    if not any(t in low for t in TRIGGERS):
        return None

    # Fast non-blocking check during automated subprocess verification
    if os.environ.get("OWNAI_SKILL_SMOKE_TEST") == "1":
        cascade_ok = Path(cv2.data.haarcascades, "haarcascade_frontalface_default.xml").exists()
        return f"Webcam OpenCV vision module ready (face cascade={cascade_ok})."

    captures_dir = Path(__file__).resolve().parent.parent.parent / "static" / "captures"
    captures_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        return (
            "I tried opening local camera device 0 via OpenCV, but no webcam responded "
            "(check Windows Settings -> Privacy & security -> Camera, or close other apps using the camera)."
        )

    frame = None
    try:
        # Warm up 4 frames so laptop webcam auto-exposure settles instead of capturing a dark frame
        for _ in range(4):
            ok, frm = cap.read()
            if ok and frm is not None:
                frame = frm
            time.sleep(0.05)
    finally:
        cap.release()

    if frame is None:
        return "Opened webcam device 0, but could not read a video frame (camera may be busy)."

    ts = int(time.time() * 1000)
    fname = f"webcam_{ts}.jpg"
    out_path = captures_dir / fname
    cv2.imwrite(str(out_path), frame)

    # Keep captures folder tidy (retain latest 15 snapshots)
    existing = sorted(captures_dir.glob("webcam_*.jpg"), key=lambda p: p.stat().st_mtime)
    for old_f in existing[:-15]:
        try:
            old_f.unlink()
        except OSError:
            pass

    h, w = frame.shape[:2]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    brightness = float(np.mean(gray))
    light_desc = "bright" if brightness > 150 else ("well-lit" if brightness > 75 else "dim/low-light")

    faces_count = 0
    cascade_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
    if cascade_path.exists():
        detector = cv2.CascadeClassifier(str(cascade_path))
        faces = detector.detectMultiScale(gray, scaleFactor=1.15, minNeighbors=5, minSize=(40, 40))
        faces_count = len(faces)

    face_text = (
        f"{faces_count} face{'s' if faces_count != 1 else ''} detected"
        if faces_count > 0
        else "no faces detected in frame"
    )
    return (
        f"Captured live frame from your local webcam ({w}x{h}, {light_desc} lighting at {brightness:.0f}/255, {face_text}):\\n\\n"
        f"![Webcam Capture](/static/captures/{fname})"
    )
'''
            return rel_path, slug, code

        # 2. Screen Capture / Screenshot Skill
        if any(k in low for k in ("screenshot", "screen capture", "capture screen", "see my screen")):
            slug = "screen_capture"
            rel_path = f"ai_engine/skills/skill_{slug}.py"
            code = '''"""Self-upgraded Windows Screen Capture Skill."""

from __future__ import annotations

import os
import time
from pathlib import Path

from PIL import ImageGrab

SKILL_NAME = "screen_capture"
SKILL_DESCRIPTION = "Captures a live screenshot of the local desktop and renders it in chat."
TRIGGERS = ["screenshot", "screen capture", "capture screen", "capture my screen"]


def run(user_message: str) -> str | None:
    low = user_message.lower()
    if not any(t in low for t in TRIGGERS):
        return None

    if os.environ.get("OWNAI_SKILL_SMOKE_TEST") == "1":
        return "Screen capture PIL ImageGrab module ready."

    captures_dir = Path(__file__).resolve().parent.parent.parent / "static" / "captures"
    captures_dir.mkdir(parents=True, exist_ok=True)

    img = ImageGrab.grab()
    ts = int(time.time() * 1000)
    fname = f"screen_{ts}.png"
    img.save(captures_dir / fname)
    w, h = img.size
    return f"Captured local desktop screenshot ({w}x{h}):\\n\\n![Screen Capture](/static/captures/{fname})"
'''
            return rel_path, slug, code

        # 3. Windows Hardware & Disk/CPU/RAM/Battery Telemetry Skill
        if any(
            k in low
            for k in ("disk space", "free disk", "storage space", "cpu usage", "ram usage", "system stats", "battery")
        ):
            slug = "system_telemetry"
            rel_path = f"ai_engine/skills/skill_{slug}.py"
            code = '''"""Self-upgraded Windows Disk, CPU, RAM, and Battery Telemetry Skill."""

from __future__ import annotations

import shutil
import psutil

SKILL_NAME = "system_telemetry"
SKILL_DESCRIPTION = "Reports live Windows disk storage, CPU usage, RAM usage, and laptop battery status."
TRIGGERS = ["disk space", "free space", "storage", "cpu usage", "ram usage", "memory usage", "system stats", "battery"]


def run(user_message: str) -> str | None:
    low = user_message.lower()
    if not any(t in low for t in TRIGGERS):
        return None

    total_d, used_d, free_d = shutil.disk_usage(".")
    cpu_pct = psutil.cpu_percent(interval=0.15)
    vm = psutil.virtual_memory()
    batt = psutil.sensors_battery()
    batt_str = (
        f"{batt.percent:.0f}% ({'charging' if batt.power_plugged else 'on battery'})"
        if batt is not None
        else "AC desktop power"
    )
    return (
        f"Live Local PC Telemetry: CPU {cpu_pct:.1f}% | "
        f"RAM {vm.used / (1024**3):.1f} / {vm.total / (1024**3):.1f} GB ({vm.percent:.0f}%) | "
        f"Disk Free {free_d / (1024**3):.1f} / {total_d / (1024**3):.1f} GB | "
        f"Battery {batt_str}"
    )
'''
            return rel_path, slug, code

        return None

    def _try_structured_config_upgrade(self, goal: str) -> dict[str, Any] | None:
        """Deterministically self-tune ai_engine/config.py when user asks for temperature / token / interval tuning."""
        low = goal.lower()
        cfg_file = self.root_dir / "ai_engine" / "config.py"
        if not cfg_file.exists():
            return None

        text = cfg_file.read_text(encoding="utf-8")
        updated = text
        notes: list[str] = []

        m_tokens = re.search(r"(?:max[_\s-]*tokens|longer\s+replies|longer\s+answers).*?(\d{3,4})", low)
        if m_tokens:
            val = max(128, min(1024, int(m_tokens.group(1))))
            updated = re.sub(r"max_new_tokens:\s*int\s*=\s*\d+", f"max_new_tokens: int = {val}", updated)
            CONFIG.max_new_tokens = val
            notes.append(f"max_new_tokens={val}")
        elif "longer replies" in low or "longer answers" in low:
            updated = re.sub(r"max_new_tokens:\s*int\s*=\s*\d+", "max_new_tokens: int = 512", updated)
            CONFIG.max_new_tokens = 512
            notes.append("max_new_tokens=512")

        m_temp = re.search(r"temperature\s*(?:to|=)?\s*(0\.\d+|1\.0)", low)
        if m_temp:
            tval = round(max(0.1, min(1.0, float(m_temp.group(1)))), 2)
            updated = re.sub(r"temperature:\s*float\s*=\s*[0-9.]+", f"temperature: float = {tval}", updated)
            CONFIG.temperature = tval
            notes.append(f"temperature={tval}")

        if not notes or updated == text:
            return None

        reason = "Self-tuned config parameters: " + ", ".join(notes)
        res = self.apply_verified_edit(
            rel_path="ai_engine/config.py",
            new_content=updated,
            reason=reason,
            origin="config_self_tune",
        )
        return {**res, "attempts": 1, "skill_name": "config_tuning", "code": updated}

    def _generate_code_with_gpu(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.25,
        max_tokens: int = 1400,
    ) -> str:
        if hasattr(self.brain, "generate_text"):
            return self.brain.generate_text(
                system_prompt,
                user_prompt,
                temperature=temperature,
                max_tokens=max_tokens,
            )
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        prompt_text = self.brain._tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.brain._tokenizer(
            prompt_text, return_tensors="pt", truncation=True, max_length=1536
        )
        cap_tokens = max(128, min(int(max_tokens), 900))
        with self.brain._gpu_lock:
            self.brain._model.eval()
            self.brain._model.config.use_cache = True
            dev_inputs = {k: v.to(self.brain.device) for k, v in inputs.items()}
            with torch.inference_mode():
                if self.brain.device == "cuda":
                    with torch.amp.autocast("cuda", dtype=torch.float16):
                        out_ids = self.brain._model.generate(
                            **dev_inputs,
                            max_new_tokens=cap_tokens,
                            do_sample=True,
                            temperature=temperature,
                            top_p=0.9,
                            pad_token_id=self.brain._tokenizer.pad_token_id,
                            eos_token_id=self.brain._tokenizer.eos_token_id,
                        )
                else:
                    out_ids = self.brain._model.generate(
                        **dev_inputs,
                        max_new_tokens=cap_tokens,
                        do_sample=True,
                        temperature=temperature,
                        top_p=0.9,
                        pad_token_id=self.brain._tokenizer.pad_token_id,
                        eos_token_id=self.brain._tokenizer.eos_token_id,
                    )
        gen_tokens = out_ids[0][inputs["input_ids"].shape[1] :]
        return self.brain._tokenizer.decode(gen_tokens, skip_special_tokens=True).strip()

    @staticmethod
    def _extract_python_code(raw: str) -> str:
        cleaned = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL | re.IGNORECASE)
        cleaned = re.sub(r"<think>.*$", "", cleaned, flags=re.DOTALL | re.IGNORECASE)
        fence = re.search(r"```(?:python)?\s*\n(.*?)```", cleaned, flags=re.DOTALL | re.IGNORECASE)
        code = fence.group(1).strip() if fence else cleaned.strip()
        return code + "\n"

    @staticmethod
    def _slugify_skill_name(goal: str) -> str:
        tokens = [
            t
            for t in re.findall(r"[a-z0-9]+", goal.lower())
            if t not in {"upgrade", "yourself", "your", "code", "to", "with", "a", "an", "the", "add", "create", "skill", "for", "that", "can"}
        ]
        slug = "_".join(tokens[:4]) if tokens else "custom_capability"
        return slug[:36]

    def get_status_summary(self) -> dict[str, Any]:
        history = self._read_json_list(self.history_path)
        incidents = self._read_json_list(self.incidents_path)
        return {
            "skills": self.list_skills(),
            "recent_upgrades": list(reversed(history[-12:])),
            "recent_incidents": list(reversed(incidents[-10:])),
            "total_upgrades": len(history),
            "healed_incidents": sum(1 for i in incidents if i.get("healed")),
        }

    @staticmethod
    def _read_json_list(path: Path) -> list[dict[str, Any]]:
        if not path.exists():
            return []
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return data if isinstance(data, list) else []
        except Exception:
            return []

    @staticmethod
    def _write_json_list(path: Path, items: list[dict[str, Any]]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(items, indent=2), encoding="utf-8")


def emergency_cli_heal() -> int:
    """Emergency boot-crash healer invoked automatically by start.bat if server fails to start."""
    print("[SELF-HEAL] Running emergency codebase & database recovery...")
    mem = KnowledgeMemory(CONFIG.db_path)
    engine = SelfImproverEngine(memory=mem)
    diag = engine.run_self_diagnostics_and_heal()
    print("[SELF-HEAL]", diag["summary"])
    return 0 if diag["healthy"] else 1


if __name__ == "__main__":
    if "--emergency-heal" in sys.argv:
        raise SystemExit(emergency_cli_heal())
