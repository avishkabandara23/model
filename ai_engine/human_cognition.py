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
            clean_eps = []
            for ep in raw_eps:
                if not isinstance(ep, dict):
                    continue
                cleaned_reply = self._strip_thinking(str(ep.get("assistant", "")))
                if cleaned_reply and not self._looks_corrupted(cleaned_reply):
                    clean_eps.append({**ep, "assistant": cleaned_reply})
            self.episodes = deque(clean_eps, maxlen=40)
            self.goals = deque(data.get("goals", [])[-12:], maxlen=12)
            self.reflections = deque(data.get("reflections", [])[-12:], maxlen=12)
        except (OSError, json.JSONDecodeError):
            pass

    @staticmethod
    def _strip_thinking(text: str) -> str:
        cleaned = text
        if "</think>" in cleaned.lower():
            cleaned = re.sub(r"^[\s\S]*?</think>\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"<think>[\s\S]*?(?:</think>|$)\s*", "", cleaned, flags=re.IGNORECASE)
        return cleaned.strip()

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
            low = message.lower().strip(" !?.")
            is_greeting = low in {
                "hi", "hello", "hey", "yo", "sup", "howdy", "hi merlin", "hello merlin",
                "hey merlin", "good morning", "good afternoon", "good evening",
                "how are you", "how's it going", "whats up", "what's up",
            }
            question_words = re.findall(r"[a-zA-Z][a-zA-Z-]{3,}", message)
            if "?" in message or any(
                word.lower() in {"learn", "discover", "why", "how", "what", "explain"}
                for word in question_words
            ):
                curiosity = f"Answer '{message[:90]}' clearly and insightfully."
                if curiosity not in self.goals:
                    self.goals.append(curiosity)

        if is_greeting:
            return (
                "Style cue: The user just greeted you casually. Reply warmly and naturally like a real human "
                "in 1-2 short sentences (do not mention GPU specs or file paths)."
            )
        return (
            "Style cue: Give a natural, thoughtful, human-quality answer — clear, direct, well-structured, "
            "and genuinely helpful without filler preambles or internal monologue."
        )

    def record_exchange(self, user_message: str, assistant_reply: str) -> None:
        clean_reply = self._strip_thinking(assistant_reply)
        if not clean_reply or self._looks_corrupted(clean_reply):
            return
        with self._lock:
            self.episodes.append(
                {
                    "user": " ".join(user_message.split())[:400],
                    "assistant": " ".join(clean_reply.split())[:400],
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
