"""Lightweight human-style interaction cognition for MerlinAI."""

from __future__ import annotations

import json
import re
import threading
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class HumanStyleCognition:
    """Software modeling of memory, curiosity, planning, and reflection.

    This is a behavior/state layer, not a claim that the system is conscious.
    """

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
            self.episodes = deque(data.get("episodes", [])[-40:], maxlen=40)
            self.goals = deque(data.get("goals", [])[-12:], maxlen=12)
            self.reflections = deque(data.get("reflections", [])[-12:], maxlen=12)
        except (OSError, json.JSONDecodeError):
            pass

    def save(self) -> None:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "episodes": list(self.episodes),
            "goals": list(self.goals),
            "reflections": list(self.reflections),
            "updated_at": utc_now(),
        }
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self.state_path)

    def prepare(self, user_message: str) -> str:
        with self._lock:
            message = " ".join(user_message.split())[:500]
            question_words = re.findall(r"[a-zA-Z][a-zA-Z-]{3,}", message)
            if "?" in message or any(
                word.lower() in {"learn", "discover", "why", "how", "what"} 
                for word in question_words
            ):
                curiosity = f"Curious follow-up: clarify or explore '{message[:120]}'."
                if curiosity not in self.goals:
                    self.goals.append(curiosity)

            recent = list(self.episodes)[-6:]
            memory_lines = [
                f"- {item['user'][:160]} -> {item['assistant'][:160]}"
                for item in recent
            ]
            goal_lines = [f"- {goal}" for goal in list(self.goals)[-5:]]
            reflection_lines = [f"- {item}" for item in list(self.reflections)[-3:]]
            self.save()

        sections = [
            "Human-style cognitive behavior:",
            "- Maintain continuity through remembered recent exchanges.",
            "- Use curiosity to identify useful follow-up questions.",
            "- Form a short internal plan before answering.",
            "- Reflect on whether the answer is clear and useful.",
            "- Do not claim consciousness, feelings, or hidden inner experience.",
            "- Do not expose hidden chain-of-thought; provide a brief answer summary only.",
        ]
        if memory_lines:
            sections.append("Recent interaction memory:\n" + "\n".join(memory_lines))
        if goal_lines:
            sections.append("Current curiosity/planning goals:\n" + "\n".join(goal_lines))
        if reflection_lines:
            sections.append("Recent reflections:\n" + "\n".join(reflection_lines))
        return "\n".join(sections)

    def record_exchange(self, user_message: str, assistant_reply: str) -> None:
        with self._lock:
            self.episodes.append(
                {
                    "user": " ".join(user_message.split())[:500],
                    "assistant": " ".join(assistant_reply.split())[:500],
                    "time": utc_now(),
                }
            )
            if len(assistant_reply) < 20:
                reflection = "The prior answer was brief; consider whether it needs more useful detail."
            elif "?" in assistant_reply:
                reflection = "The prior answer raised a question; check whether follow-up context is needed."
            else:
                reflection = "The prior answer was complete; prefer concise continuity in the next response."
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
