"""Lightweight human-style interaction cognition for MerlinAI."""

from __future__ import annotations

import json
import os
import re
import threading
import uuid
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class HumanStyleCognition:
    """Software modeling of memory, curiosity, planning, and reflection."""

    def __init__(self, state_path: Path) -> None:
        self.state_path = state_path
        self._lock = threading.Lock()
        self.episodes: deque[dict[str, str]] = deque(maxlen=40)
        self.goals: deque[str] = deque(maxlen=12)
        self.reflections: deque[str] = deque(maxlen=12)
        self.load()

    def load(self) -> None:
        try:
            data = json.loads(self.state_path.read_text(encoding="utf-8"))
            raw_eps = data.get("episodes", [])[-40:]
            clean_eps = [
                ep
                for ep in raw_eps
                if isinstance(ep, dict)
                and not self._looks_corrupted(str(ep.get("assistant", "")))
            ]
            self.episodes = deque(clean_eps, maxlen=40)
            self.goals = deque(data.get("goals", [])[-12:], maxlen=12)
            self.reflections = deque(data.get("reflections", [])[-12:], maxlen=12)
        except (OSError, json.JSONDecodeError):
            pass

    @staticmethod
    def _looks_corrupted(text: str) -> bool:
        low = text.lower()
        if "trigger words: need, upgrade, the" in low:
            return True
        if text.count("### Skill Name:") >= 2:
            return True
        # Detect drifted consecutive single-word quote spam ("United" "Germany" "United" ...)
        if len(re.findall(r'"[A-Za-z]+"\s+"[A-Za-z]+"', text)) >= 6:
            return True
        return False

    def save(self) -> None:
        try:
            self.state_path.parent.mkdir(parents=True, exist_ok=True)
            data = {
                "episodes": list(self.episodes),
                "goals": list(self.goals),
                "reflections": list(self.reflections),
                "updated_at": utc_now(),
            }
            tmp = self.state_path.with_name(f"{self.state_path.name}.{uuid.uuid4().hex[:8]}.tmp")
            tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
            os.replace(tmp, self.state_path)
        except OSError:
            pass

    def clear(self) -> None:
        with self._lock:
            self.episodes.clear()
            self.goals.clear()
            self.reflections.clear()
            self.save()

    def prepare(self, user_message: str) -> str:
        with self._lock:
            message = " ".join(user_message.split())[:300]
            question_words = re.findall(r"[a-zA-Z][a-zA-Z-]{3,}", message)
            if "?" in message or any(
                word.lower() in {"learn", "discover", "why", "how", "what"}
                for word in question_words
            ):
                curiosity = f"Answer '{message[:90]}' directly and clearly."
                if curiosity not in self.goals:
                    self.goals.append(curiosity)
            reflection_lines = [f"- {item}" for item in list(self.reflections)[-2:]]

        sections = [
            "Response guidance: Answer the user's current question directly, accurately, and concisely.",
        ]
        if reflection_lines:
            sections.append("Recent reflection:\n" + "\n".join(reflection_lines))
        return "\n".join(sections)

    def record_exchange(self, user_message: str, assistant_reply: str) -> None:
        if self._looks_corrupted(assistant_reply):
            return
        with self._lock:
            self.episodes.append(
                {
                    "user": " ".join(user_message.split())[:400],
                    "assistant": " ".join(assistant_reply.split())[:400],
                    "time": utc_now(),
                }
            )
            if len(assistant_reply) < 20:
                reflection = "Keep answers helpful and complete."
            else:
                reflection = "Maintain clear, factual, and concise explanations."
            self.reflections.append(reflection)
            self.save()

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "episodes": len(self.episodes),
                "goals": list(self.goals)[-5:],
                "reflections": list(self.reflections)[-3:],
            }


human_cognition = HumanStyleCognition(
    Path(__file__).resolve().parents[1] / "data" / "human_cognition.json"
)
