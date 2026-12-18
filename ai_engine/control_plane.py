"""Supervised worker pool for MerlinAI background and architecture tasks."""

from __future__ import annotations

import os
import queue
import threading
import time
import uuid
from collections import deque
from pathlib import Path
from typing import Any, Callable

from .gated_rewriter import GatedRewriter


class ControlPlane:
    """Creates and supervises in-process workers, with bounded task queues."""

    def __init__(
        self,
        *,
        root_dir: Path,
        self_improver: Any,
        memory: Any,
        learner: Any,
        task_executor: Any = None,
        min_workers: int = 2,
        max_workers: int = 8,
    ) -> None:
        self.root_dir = root_dir.resolve()
        self.self_improver = self_improver
        self.memory = memory
        self.learner = learner
        self.task_executor = task_executor
        self.max_workers = max_workers
        self.tasks: queue.Queue[tuple[str, dict[str, Any]]] = queue.Queue()
        self.task_registry: dict[str, dict[str, Any]] = {}
        self.max_queued_tasks = int(os.environ.get("MERLINAI_CONTROL_QUEUE_MAX", "32"))
        self.workers: dict[str, threading.Thread] = {}
        self.worker_alive: dict[str, bool] = {}
        self._stop_event = threading.Event()
        self._lock = threading.Lock()
        self.completed: int = 0
        self.failed: int = 0
        self.last_event: str = "Control plane stopped"
        self.min_workers = min_workers
        self.current_tasks: dict[str, str] = {}
        self.recent_events: deque[dict[str, str]] = deque(maxlen=30)
        self.rewriter = GatedRewriter(self_improver, self.root_dir)
        self._stop_event.set()

    def _record_event(self, event: str) -> None:
        self.recent_events.append({"time": time.strftime("%H:%M:%S"), "event": event})
        self.last_event = event

    def ensure_workers(self, count: int) -> int:
        count = max(0, min(count, self.max_workers))
        with self._lock:
            dead = [
                worker_id
                for worker_id, thread in self.workers.items()
                if not thread.is_alive()
            ]
            for worker_id in dead:
                self.workers.pop(worker_id, None)
                self.worker_alive.pop(worker_id, None)
            alive = sum(thread.is_alive() for thread in self.workers.values())
            to_create = count - alive
        for _ in range(max(0, to_create)):
            self.spawn_worker()
        return len(self.workers)

    def spawn_worker(self) -> str:
        worker_id = f"worker-{uuid.uuid4().hex[:8]}"
        thread = threading.Thread(
            target=self._worker_loop,
            args=(worker_id,),
            name=f"MerlinAI-{worker_id}",
            daemon=True,
        )
        with self._lock:
            self.workers[worker_id] = thread
            self.worker_alive[worker_id] = False
        thread.start()
        return worker_id

    def start(self) -> None:
        self._stop_event.clear()
        try:
            configured = int(os.environ.get("MERLINAI_CONTROL_WORKERS", "2"))
        except (TypeError, ValueError):
            configured = 2
        self.ensure_workers(configured)
        self.last_event = f"Control plane active with {len(self.workers)} workers"
        self.memory.log_event("control_plane", self.last_event)

    def stop(self) -> None:
        self._stop_event.set()
        with self._lock:
            threads = list(self.workers.values())
        for _ in threads:
            self.tasks.put(("stop", {}))
        for t in threads:
            if t.is_alive():
                t.join(timeout=1.5)
        with self._lock:
            self.workers.clear()
            self.worker_alive.clear()
        self.last_event = "Control plane stopped"

    def submit(self, kind: str, payload: dict[str, Any] | None = None) -> str:
        if self.tasks.qsize() >= self.max_queued_tasks:
            raise RuntimeError(
                f"Control-plane queue limit reached ({self.max_queued_tasks}); "
                "wait for workers to finish."
            )
        task_id = uuid.uuid4().hex[:12]
        task = {"task_id": task_id, **(payload or {})}
        with self._lock:
            self.task_registry[task_id] = {
                "id": task_id,
                "kind": kind,
                "status": "queued",
                "submitted_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }
            if len(self.task_registry) > 100:
                oldest = sorted(
                    self.task_registry,
                    key=lambda item: self.task_registry[item].get("submitted_at", ""),
                )[:20]
                for item in oldest:
                    self.task_registry.pop(item, None)
        self.tasks.put((kind, task))
        self._record_event(f"Queued {kind} task {task_id}")
        return task_id

    def submit_architecture_review(self, topic: str) -> str:
        return self.submit("architecture_review", {"topic": topic})

    def status(self) -> dict[str, Any]:
        with self._lock:
            alive = sum(
                worker.is_alive() for worker in self.workers.values()
            )
        return {
            "active": not self._stop_event.is_set(),
            "workers": len(self.workers),
            "alive_workers": alive,
            "queued_tasks": self.tasks.qsize(),
            "completed": self.completed,
            "failed": self.failed,
            "last_event": self.last_event,
            "current_tasks": dict(self.current_tasks),
            "recent_events": list(self.recent_events),
            "tasks": list(self.task_registry.values())[-20:],
        }

    def _worker_loop(self, worker_id: str) -> None:
        with self._lock:
            self.worker_alive[worker_id] = True
        while not self._stop_event.is_set():
            try:
                kind, payload = self.tasks.get(timeout=0.5)
            except queue.Empty:
                continue
            if kind == "stop":
                self.tasks.task_done()
                break
            try:
                task_id = payload.get("task_id", "unknown")
                with self._lock:
                    self.current_tasks[worker_id] = f"{kind}:{task_id}"
                    if task_id in self.task_registry:
                        self.task_registry[task_id]["status"] = "running"
                        self.task_registry[task_id]["worker"] = worker_id
                self._record_event(f"Worker {worker_id} started {kind} {task_id}")
                handler: Callable[[dict[str, Any]], str] = {
                    "architecture_review": self._architecture_review,
                    "execute_task": self._execute_user_task,
                    "full_codebase_upgrade": self._full_codebase_upgrade,
                }.get(kind)  # type: ignore[assignment]
                if handler is None:
                    raise RuntimeError(f"Unknown control-plane task: {kind}")
                result = handler(payload)
                self.completed += 1
                with self._lock:
                    if task_id in self.task_registry:
                        self.task_registry[task_id]["status"] = "completed"
                        self.task_registry[task_id]["result"] = result
                self._record_event(result)
                self.memory.log_event("control_plane", result)
            except Exception as exc:
                self.failed += 1
                with self._lock:
                    task_id = payload.get("task_id", "unknown")
                    if task_id in self.task_registry:
                        self.task_registry[task_id]["status"] = "failed"
                        self.task_registry[task_id]["error"] = str(exc)
                self._record_event(f"Worker {worker_id} failed: {exc}")
                self.memory.log_event("error", self.last_event)
            finally:
                with self._lock:
                    self.current_tasks.pop(worker_id, None)
                self.tasks.task_done()
        with self._lock:
            self.worker_alive[worker_id] = False

    def _architecture_review(self, payload: dict[str, Any]) -> str:
        candidates = [
            "ai_engine/live_reloader.py",
            "ai_engine/memory.py",
            "ai_engine/brain.py",
            "server.py",
        ]
        rel_path = candidates[self.completed % len(candidates)]
        topic = str(payload.get("topic", "general reliability"))
        goal = (
            "Review this architecture component and make one conservative improvement "
            f"inspired by {topic!r}. Improve reliability, maintainability, or learning "
            "throughput; keep the change small and preserve public behavior."
        )
        result = self.rewriter.rewrite(rel_path, goal)
        if hasattr(self.learner, "_architecture_upgrades"):
            self.learner._architecture_upgrades += 1
        return (
            f"Applied gated architecture upgrade to `{rel_path}` "
            f"for task {payload.get('task_id')}: {result.get('file', rel_path)}"
        )

    def _execute_user_task(self, payload: dict[str, Any]) -> str:
        if self.task_executor is None:
            raise RuntimeError("TaskExecutor is not attached to ControlPlane.")
        prompt = str(payload.get("task") or payload.get("prompt") or "").strip()
        if not prompt:
            raise ValueError("Task prompt cannot be empty.")
        res = self.task_executor.execute_task(prompt)
        files = res.get("files") or []
        return (
            f"Completed task {payload.get('task_id')} "
            f"({len(res.get('steps', []))} steps, modified={files or 'none'})"
        )

    def _full_codebase_upgrade(self, payload: dict[str, Any]) -> str:
        if self.task_executor is None:
            raise RuntimeError("TaskExecutor is not attached to ControlPlane.")
        goal = str(payload.get("goal") or "autonomous full-stack audit and multi-layer architecture upgrade")
        res = self.task_executor.upgrade_entire_codebase(goal)
        return (
            f"Completed full-codebase upgrade {res.get('batch_id')} "
            f"({len(res.get('files', []))} files upgraded: {res.get('file')})"
        )
