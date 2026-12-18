"""Autonomous background daemon that harvests internet knowledge and trains the GPU model."""

from __future__ import annotations

import os
from pathlib import Path
import threading
from typing import Any

from .brain import LocalAIBrain
from .config import AIConfig, CONFIG
from .dataset_builder import build_conversational_samples
from .gated_rewriter import GatedRewriter
from .local_files import LocalDirectoryManager
from .memory import KnowledgeMemory
from .web_harvester import WebHarvester
from .config import ROOT_DIR


class AutoInternetLearner:
    """Continuously crawls topics from the internet, indexes knowledge, and fine-tunes GPU weights."""

    def __init__(
        self,
        brain: LocalAIBrain,
        memory: KnowledgeMemory,
        harvester: WebHarvester,
        local_manager: LocalDirectoryManager | None = None,
        self_improver: Any = None,
        config: AIConfig = CONFIG,
    ) -> None:
        self.brain = brain
        self.memory = memory
        self.harvester = harvester
        self.local_manager = local_manager
        self.self_improver = self_improver
        self.config = config

        self.enabled: bool = config.auto_learn_on_startup
        self.current_activity: str = "Idle"
        self._stop_event = threading.Event()
        self._wake_event = threading.Event()
        self._action_lock = threading.Lock()
        self._worker: threading.Thread | None = None
        self._topics_since_skill = 0
        self._skills_created = 0
        self._topics_since_architecture = 0
        self._architecture_upgrades = 0
        self._gated_rewriter = (
            GatedRewriter(self_improver, ROOT_DIR)
            if self_improver is not None
            else None
        )

    def start_background_loop(self) -> None:
        if self._worker is not None and self._worker.is_alive():
            return
        self._stop_event.clear()
        self._worker = threading.Thread(
            target=self._loop, name="MerlinAI-AutoLearner", daemon=True
        )
        self._worker.start()

    def stop(self) -> None:
        self._stop_event.set()
        self._wake_event.set()
        if self._worker and self._worker.is_alive():
            self._worker.join(timeout=3.0)

    def set_enabled(self, enabled: bool) -> None:
        self.enabled = enabled
        state_label = "ENABLED" if enabled else "PAUSED"
        self.memory.log_event("system", f"Autonomous internet learning {state_label}.")
        if enabled:
            self._wake_event.set()
        else:
            self.current_activity = "Paused"

    def trigger_wake(self) -> None:
        self._wake_event.set()

    def learn_topic_now(
        self, topic_or_url: str, train_immediately: bool = True
    ) -> dict[str, Any]:
        """Synchronously harvest a topic, URL, or local directory and optionally run GPU training."""
        query = topic_or_url.strip().strip('"')
        if not query:
            return {"docs_added": 0, "samples_added": 0, "trained": None}

        # Check if user entered a local directory path on disk
        if self.local_manager is not None and not query.startswith(("http://", "https://")):
            candidate_path = Path(query).expanduser()
            if candidate_path.exists() and candidate_path.is_dir():
                with self._action_lock:
                    self.local_manager.add_directory(str(candidate_path))
                    scan_res = self.local_manager.scan_and_ingest_all()
                    train_result = None
                    if train_immediately and (
                        scan_res["samples_added"] > 0 or self.memory.count_untrained_samples() > 0
                    ):
                        train_result = self._run_training_cycle(min_required=1)
                return {
                    "topic": str(candidate_path.resolve()),
                    "docs_added": scan_res["files_indexed"],
                    "samples_added": scan_res["samples_added"],
                    "trained": train_result,
                }

        with self._action_lock:
            docs_added, samples_added = self._harvest_and_ingest(query)
            train_result = None
            if train_immediately and (
                samples_added > 0 or self.memory.count_untrained_samples() > 0
            ):
                train_result = self._run_training_cycle(min_required=1)

        return {
            "topic": query,
            "docs_added": docs_added,
            "samples_added": samples_added,
            "trained": train_result,
        }

    def run_manual_training(self) -> dict[str, Any] | None:
        with self._action_lock:
            return self._run_training_cycle(min_required=1)

    def _harvest_and_ingest(self, topic_or_url: str) -> tuple[int, int]:
        self.current_activity = f"Reading internet: {topic_or_url}"
        docs = self.harvester.harvest(topic_or_url)

        docs_added = 0
        samples_added = 0
        discovered_pool: list[str] = []

        for doc in docs:
            doc_id = self.memory.store_document_and_passages(
                url=doc.url,
                title=doc.title,
                source=doc.source,
                topic=doc.topic,
                summary=doc.summary,
                sections=doc.sections,
            )
            if doc_id is None:
                continue

            docs_added += 1
            pairs = build_conversational_samples(doc)
            added = self.memory.add_training_samples(pairs, doc_id=doc_id)
            samples_added += added
            discovered_pool.extend(doc.discovered_topics)

            self.memory.log_event(
                "harvest",
                f"Learned '{doc.title}' ({doc.source}) -> {len(doc.sections)} sections, {added} Q&A training pairs.",
            )

        if discovered_pool:
            queued = self.memory.enqueue_topics(discovered_pool, priority=5)
            if queued > 0:
                self.memory.log_event(
                    "discover", f"Discovered {queued} new related topics to explore."
                )

        if docs_added == 0:
            self.memory.log_event(
                "info", f"Checked '{topic_or_url}' (no new unique articles found)."
            )

        self.current_activity = "Idle" if self.enabled else "Paused"
        return docs_added, samples_added

    def _run_training_cycle(self, min_required: int | None = None) -> dict[str, Any] | None:
        if not getattr(self.brain, "supports_training", True):
            return None
        threshold = (
            min_required
            if min_required is not None
            else self.config.min_samples_per_train_cycle
        )
        untrained = self.memory.count_untrained_samples()
        if untrained < threshold:
            # If user explicitly forced training and we have already-trained samples, allow replay
            if min_required == 1:
                batch = self.memory.get_training_batch(
                    max_samples=self.config.max_samples_per_train_cycle,
                    replay_ratio=1.0,
                )
            else:
                return None
        else:
            batch = self.memory.get_training_batch(
                max_samples=self.config.max_samples_per_train_cycle,
                replay_ratio=0.25,
            )

        if not batch:
            return None

        self.current_activity = f"Training neural weights on GPU ({len(batch)} samples)..."
        result = self.brain.train_on_samples(batch)
        if result:
            self.memory.mark_samples_trained(result["sample_ids"])
            if result.get("rolled_back_by_sanity_guard"):
                self.memory.log_event(
                    "self_heal",
                    "Sanity guard auto-rejected noisy batch update to protect conversational intelligence.",
                )
            else:
                self.memory.record_training_run(
                    started_at=result["started_at"],
                    finished_at=result["finished_at"],
                    samples_used=result["samples_used"],
                    steps=result["steps"],
                    start_loss=result["start_loss"],
                    end_loss=result["end_loss"],
                    duration_sec=result["duration_sec"],
                )
                self.memory.log_event(
                    "train",
                    (
                        f"GPU LoRA training complete: {result['samples_used']} samples, "
                        f"{result['steps']} steps, loss {result['start_loss']:.3f} -> "
                        f"{result['end_loss']:.3f} ({result['duration_sec']:.1f}s)."
                    ),
                )
                if self.self_improver is not None:
                    self.self_improver._check_and_heal_gpu_weights([])
        self.current_activity = "Idle" if self.enabled else "Paused"
        return result

    def _loop(self) -> None:
        # Ensure neural model is ready before background training cycles begin
        try:
            self.brain.ensure_loaded()
        except Exception as exc:
            self.memory.log_event("error", f"Model load error: {exc}")

        while not self._stop_event.is_set():
            if not self.enabled:
                self.current_activity = "Paused"
                self._wake_event.wait(timeout=5.0)
                self._wake_event.clear()
                continue

            topic = self.memory.pop_next_topic()
            if topic:
                try:
                    with self._action_lock:
                        docs_added, _ = self._harvest_and_ingest(topic)
                        self.memory.complete_topic(topic, success=docs_added > 0)
                        if (
                            self.memory.count_untrained_samples()
                            >= self.config.min_samples_per_train_cycle
                        ):
                            self._run_training_cycle()
                    if docs_added > 0:
                        self._topics_since_skill += 1
                        self._topics_since_architecture += 1
                    try:
                        skill_every = int(
                            os.environ.get("MERLINAI_AUTO_SKILL_INTERVAL", "5")
                        )
                    except (TypeError, ValueError):
                        skill_every = 5
                    auto_skills = os.environ.get(
                        "MERLINAI_AUTO_SKILLS", "1"
                    ).lower() not in {"0", "false", "no", "off"}
                    if (
                        auto_skills
                        and skill_every > 0
                        and self._topics_since_skill >= skill_every
                        and self.self_improver is not None
                    ):
                        self.current_activity = f"Designing a skill inspired by: {topic}"
                        goal = (
                            "Choose and create one useful, self-contained MerlinAI hot-loaded "
                            "Python skill inspired by the recently learned topic "
                            f"{topic!r}. You may choose the skill name, triggers, and useful "
                            "behavior yourself. Keep it safe and practical, use only installed "
                            "Python modules, and do not claim capabilities the skill cannot implement."
                        )
                        try:
                            result = self.self_improver.synthesize_and_install_upgrade(goal)
                            self._skills_created += 1
                            self.memory.log_event(
                                "upgrade",
                                "Autonomous learner created skill "
                                f"{result.get('file', 'unknown')} inspired by '{topic}'.",
                            )
                            self._topics_since_skill = 0
                        except Exception as exc:
                            self.memory.log_event(
                                "error",
                                f"Autonomous skill creation failed for '{topic}': {exc}",
                            )
                            self._topics_since_skill = 0
                    try:
                        architecture_every = int(
                            os.environ.get("MERLINAI_AUTO_ARCHITECTURE_INTERVAL", "20")
                        )
                    except (TypeError, ValueError):
                        architecture_every = 20
                    architecture_enabled = os.environ.get(
                        "MERLINAI_AUTO_ARCHITECTURE", "1"
                    ).lower() not in {"0", "false", "no", "off"}
                    if (
                        architecture_enabled
                        and architecture_every > 0
                        and self._topics_since_architecture >= architecture_every
                        and self._gated_rewriter is not None
                    ):
                        candidates = [
                            "ai_engine/live_reloader.py",
                            "ai_engine/memory.py",
                            "ai_engine/auto_learner.py",
                            "ai_engine/brain.py",
                            "server.py",
                        ]
                        rel_path = candidates[
                            self._architecture_upgrades % len(candidates)
                        ]
                        self.current_activity = (
                            f"Proposing architecture upgrade for {rel_path}"
                        )
                        goal = (
                            "Review this recently relevant architecture component and make "
                            "one conservative improvement for reliability, maintainability, "
                            "or learning throughput inspired by "
                            f"{topic!r}. Keep the change small, preserve public behavior "
                            "unless improvement requires a compatible change, and never "
                            "remove safety checks."
                        )
                        try:
                            result = self._gated_rewriter.rewrite(rel_path, goal)
                            self._architecture_upgrades += 1
                            self.memory.log_event(
                                "upgrade",
                                "Autonomous learner applied gated architecture upgrade "
                                f"to '{rel_path}' inspired by '{topic}'.",
                            )
                        except Exception as exc:
                            self.memory.log_event(
                                "error",
                                f"Autonomous architecture upgrade failed for "
                                f"'{rel_path}': {exc}",
                            )
                        finally:
                            self._topics_since_architecture = 0
                except Exception as exc:
                    self.memory.complete_topic(topic, success=False)
                    self.memory.log_event("error", f"Auto-learn error on '{topic}': {exc}")
                    if self.self_improver is not None:
                        self.self_improver.record_incident(
                            component="auto_learner", error=str(exc), auto_heal=True
                        )
            else:
                # Queue exhausted — replenish broad starter topics instead of going
                # dormant permanently. Requeueing refreshes the known topics and lets
                # their newly discovered links expand the learning graph again.
                seed_topics = getattr(self.config, "seed_topics", [])
                if seed_topics:
                    replenished = self.memory.enqueue_topics(
                        seed_topics, priority=10, requeue_if_exists=True
                    )
                    if replenished:
                        self.memory.log_event(
                            "discover",
                            f"Replenished {replenished} starter topics for continuous learning.",
                        )

                # Queue exhausted — check if any leftover samples need training
                if self.memory.count_untrained_samples() > 0:
                    with self._action_lock:
                        self._run_training_cycle(min_required=1)
                self.current_activity = "Idle (waiting for new topics)"

            self._wake_event.wait(timeout=self.config.crawl_interval_sec)
            self._wake_event.clear()
