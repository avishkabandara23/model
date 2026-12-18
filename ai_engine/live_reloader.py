"""Smart 3-tier live code watcher: auto-reloads UI assets, skills, and core Python backend."""

from __future__ import annotations

import ast
import hashlib
import os
import threading
import time
import uuid
from pathlib import Path
from typing import Any

from .config import ROOT_DIR


def _sha256_file(path: Path) -> str:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return ""


class LiveCodeWatcher:
    """Watches project source files and triggers instant hot-reload or safe exit-42 restart."""

    def __init__(
        self,
        *,
        root_dir: Path = ROOT_DIR,
        memory: Any = None,
        brain: Any = None,
        learner: Any = None,
        self_improver: Any = None,
        local_files: Any = None,
        poll_interval_sec: float = 1.2,
        backend_debounce_sec: float = 1.5,
    ) -> None:
        self.root_dir = root_dir.resolve()
        self.memory = memory
        self.brain = brain
        self.learner = learner
        self.self_improver = self_improver
        self.local_files = local_files
        self.poll_interval_sec = poll_interval_sec
        self.backend_debounce_sec = backend_debounce_sec

        self.boot_id: str = uuid.uuid4().hex[:12]
        self.booted_at: float = time.time()

        self._frontend_hashes: dict[str, str] = self._scan_frontend()
        self._skill_hashes: dict[str, str] = self._scan_skills()
        self._backend_hashes: dict[str, str] = self._scan_backend()

        self.frontend_version: str = self._combined_digest(self._frontend_hashes)
        self.skills_version: str = self._combined_digest(self._skill_hashes)
        self.pending_syntax_warning: str | None = None
        self.last_reload_event: str = "Watching codebase for live changes"

        self._pending_backend_change_since: float | None = None
        self._pending_backend_digest: str | None = None
        self._stop_event = threading.Event()
        self._worker: threading.Thread | None = None
        self._automatic_review_lock = threading.Lock()
        self._last_automatic_review_at: float = 0.0

    # -------------------------------------------------------------------------
    # File Discovery & Content Hashing
    # -------------------------------------------------------------------------
    def _scan_frontend(self) -> dict[str, str]:
        static_dir = self.root_dir / "static"
        res: dict[str, str] = {}
        if not static_dir.exists():
            return res
        for p in sorted(static_dir.rglob("*")):
            if p.is_file() and p.suffix.lower() in {".html", ".css", ".js"}:
                rel = p.relative_to(self.root_dir).as_posix()
                res[rel] = _sha256_file(p)
        return res

    def _scan_skills(self) -> dict[str, str]:
        skills_dir = self.root_dir / "ai_engine" / "skills"
        res: dict[str, str] = {}
        if not skills_dir.exists():
            return res
        for p in sorted(skills_dir.glob("*.py")):
            if p.is_file() and not p.name.startswith("__"):
                rel = p.relative_to(self.root_dir).as_posix()
                res[rel] = _sha256_file(p)
        return res

    def _scan_backend(self) -> dict[str, str]:
        res: dict[str, str] = {}
        server_py = self.root_dir / "server.py"
        if server_py.is_file():
            res["server.py"] = _sha256_file(server_py)

        engine_dir = self.root_dir / "ai_engine"
        if engine_dir.exists():
            for p in sorted(engine_dir.glob("*.py")):
                if p.is_file():
                    rel = p.relative_to(self.root_dir).as_posix()
                    res[rel] = _sha256_file(p)
        return res

    @staticmethod
    def _combined_digest(mapping: dict[str, str]) -> str:
        payload = "|".join(f"{k}:{v}" for k, v in sorted(mapping.items()))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]

    @staticmethod
    def _diff_keys(old: dict[str, str], new: dict[str, str]) -> list[str]:
        changed: list[str] = []
        for k in sorted(set(old) | set(new)):
            if old.get(k) != new.get(k):
                changed.append(k)
        return changed

    # -------------------------------------------------------------------------
    # Lifecycle & Background Poll Loop
    # -------------------------------------------------------------------------
    def start(self) -> None:
        if self._worker is not None and self._worker.is_alive():
            return
        self._stop_event.clear()
        self._worker = threading.Thread(
            target=self._watch_loop, name="MerlinAI-LiveCodeWatcher", daemon=True
        )
        self._worker.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._worker and self._worker.is_alive():
            self._worker.join(timeout=2.0)

    def get_telemetry(self) -> dict[str, Any]:
        return {
            "boot_id": self.boot_id,
            "frontend_version": self.frontend_version,
            "skills_version": self.skills_version,
            "pending_syntax_warning": self.pending_syntax_warning,
            "last_reload_event": self.last_reload_event,
        }

    def check_once(self) -> dict[str, Any]:
        """Run one scan tick; returns summary of detected changes (useful for unit tests too)."""
        actions: list[str] = []

        # Tier 1: Frontend static files (HTML / CSS / JS) -> bump frontend_version for instant UI refresh
        new_front = self._scan_frontend()
        front_changed = self._diff_keys(self._frontend_hashes, new_front)
        if front_changed:
            self._frontend_hashes = new_front
            self.frontend_version = self._combined_digest(new_front)
            msg = f"Auto-refreshed UI assets: {', '.join(front_changed)}"
            self.last_reload_event = msg
            actions.append("frontend_reload")
            if self.local_files is not None:
                self.local_files.scan_and_ingest_all()
            if self.memory is not None:
                self.memory.log_event("reload", msg)

        # Tier 2: Hot-reloadable skills (ai_engine/skills/*.py) -> validate AST & hot-reload in RAM
        new_skills = self._scan_skills()
        skills_changed = self._diff_keys(self._skill_hashes, new_skills)
        if skills_changed:
            ok, syntax_err = self._validate_python_files(skills_changed)
            if ok:
                self._skill_hashes = new_skills
                self.skills_version = self._combined_digest(new_skills)
                self.pending_syntax_warning = None
                if self.self_improver is not None:
                    self.self_improver.reload_skills()
                if self.local_files is not None:
                    self.local_files.scan_and_ingest_all()
                msg = f"Hot-reloaded skills in memory: {', '.join(skills_changed)}"
                self.last_reload_event = msg
                actions.append("skills_reload")
                if self.memory is not None:
                    self.memory.log_event("reload", msg)
            else:
                self.pending_syntax_warning = syntax_err
                self.last_reload_event = f"Waiting for valid syntax: {syntax_err}"

        # Tier 3: Core Backend Python files (server.py, ai_engine/*.py) -> debounce + AST check + exit(42)
        new_back = self._scan_backend()
        back_changed = self._diff_keys(self._backend_hashes, new_back)
        if back_changed:
            new_back_digest = self._combined_digest(new_back)
            if self._pending_backend_digest != new_back_digest:
                # Reset debounce timer whenever any backend file content changes again
                self._pending_backend_digest = new_back_digest
                self._pending_backend_change_since = time.monotonic()

            elapsed = time.monotonic() - (self._pending_backend_change_since or time.monotonic())
            if elapsed >= self.backend_debounce_sec:
                ok, syntax_err = self._validate_python_files(back_changed)
                if ok:
                    self._run_automatic_review(back_changed)
                    self._backend_hashes = new_back
                    self._pending_backend_digest = None
                    self._pending_backend_change_since = None
                    self.pending_syntax_warning = None
                    msg = f"Backend code changed ({', '.join(back_changed)}) — auto-restarting server..."
                    self.last_reload_event = msg
                    actions.append("backend_restart")
                    if self.memory is not None:
                        self.memory.log_event("reload", msg)
                else:
                    self.pending_syntax_warning = syntax_err
                    self.last_reload_event = f"Paused auto-restart until syntax error fixed: {syntax_err}"
        else:
            self._pending_backend_digest = None
            self._pending_backend_change_since = None

        return {"actions": actions, "pending_syntax_warning": self.pending_syntax_warning}

    def _run_automatic_review(self, changed_files: list[str]) -> None:
        if os.environ.get("MERLINAI_AUTO_UPGRADE", "1").lower() not in {
            "1",
            "true",
            "yes",
            "on",
        }:
            return
        if not self._automatic_review_lock.acquire(blocking=False):
            return
        try:
            now = time.monotonic()
            cooldown = float(os.environ.get("MERLINAI_AUTO_UPGRADE_COOLDOWN_SEC", "30"))
            if now - self._last_automatic_review_at < cooldown:
                return
            excerpts: list[str] = []
            remaining = 12000
            for rel in changed_files:
                path = self.root_dir / rel
                if not path.is_file():
                    continue
                try:
                    excerpt = path.read_text(encoding="utf-8", errors="replace")[:remaining]
                except OSError:
                    continue
                excerpts.append(f"--- {rel} ---\n{excerpt}")
                remaining -= len(excerpt)
                if remaining <= 0:
                    break

            goal = (
                "Automatically review the following recently changed MerlinAI backend code "
                "and add or improve one safe, useful, hot-loaded Python skill. "
                "Focus on reliability, diagnostics, error handling, or maintainability. "
                "Do not reference protected immune-system files and do not claim changes "
                "that are not implemented.\n\n"
                + "\n\n".join(excerpts)
            )
            if self.self_improver is not None:
                result = self.self_improver.synthesize_and_install_upgrade(goal)
                msg = (
                    "Automatic live code review completed "
                    f"for {', '.join(changed_files)}: "
                    f"{result.get('file', 'no file')}."
                )
                self.last_reload_event = msg
                if self.memory is not None:
                    self.memory.log_event("auto_upgrade", msg)
            self._last_automatic_review_at = now
        except Exception as exc:
            msg = f"Automatic live code review stopped safely: {exc}"
            self.last_reload_event = msg
            if self.memory is not None:
                self.memory.log_event("auto_upgrade", msg)
        finally:
            self._automatic_review_lock.release()

    def _validate_python_files(self, rel_paths: list[str]) -> tuple[bool, str | None]:
        for rel in rel_paths:
            fpath = self.root_dir / rel
            if not fpath.exists():
                continue
            try:
                source = fpath.read_text(encoding="utf-8")
                ast.parse(source, filename=rel)
            except SyntaxError as exc:
                return False, f"{rel}:{exc.lineno} ({exc.msg})"
            except OSError:
                return False, f"{rel} (file locked while saving)"
        return True, None

    def _trigger_safe_restart(self) -> None:
        """Wait for any in-flight GPU lock step to finish cleanly, then exit(42) for supervisor."""
        if self.learner is not None:
            self.learner.enabled = False
            self.learner.stop()
        if self.brain is not None and hasattr(self.brain, "_gpu_lock"):
            self.brain._gpu_lock.acquire(timeout=10.0)
        os._exit(42)

    def _watch_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                res = self.check_once()
                if "backend_restart" in res["actions"]:
                    time.sleep(0.25)
                    self._trigger_safe_restart()
                    return
            except Exception:
                pass
            self._stop_event.wait(timeout=self.poll_interval_sec)
