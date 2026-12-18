"""Ollama-backed brain: runs a stronger quantized model (e.g. 3B) while keeping MerlinAI's brain interface.

The built-in 0.5B PyTorch model stays available as an automatic fallback (MERLINAI_BACKEND=local to force it).
Weights are NOT trained in this mode: knowledge comes from the FTS5 memory, which the auto-learner keeps filling.

Setup:  install Ollama, then   ollama pull qwen2.5:3b
Env:    MERLINAI_BACKEND=auto|ollama|local   MERLINAI_OLLAMA_MODEL   MERLINAI_OLLAMA_CODE_MODEL
        MERLINAI_OLLAMA_URL   MERLINAI_OLLAMA_CTX
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import time
from collections.abc import Iterator
from typing import Any

import httpx

from .brain import LocalAIBrain
from .config import AIConfig, CONFIG

OLLAMA_URL = os.environ.get("MERLINAI_OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/")
CHAT_MODEL = os.environ.get("MERLINAI_OLLAMA_MODEL", "qwen3:4b")
CODE_MODEL = os.environ.get("MERLINAI_OLLAMA_CODE_MODEL", "qwen2.5-coder:3b")
NUM_CTX = int(os.environ.get("MERLINAI_OLLAMA_CTX", "6144"))


def _fetch_ollama_models(timeout: float = 1.5) -> set[str] | None:
    try:
        resp = httpx.get(f"{OLLAMA_URL}/api/tags", timeout=timeout)
        if resp.status_code != 200:
            return None
        return {m.get("name", "") for m in resp.json().get("models", [])}
    except Exception:
        return None


def ollama_available(timeout: float = 1.5) -> bool:
    installed = _fetch_ollama_models(timeout=timeout)
    if installed is None:
        return False
    return CHAT_MODEL in installed or f"{CHAT_MODEL}:latest" in installed


def _strip_think_blocks(text: str) -> str:
    """Remove <think>...</think> reasoning blocks emitted by thinking models like Qwen3."""
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)
    cleaned = re.sub(r"<think>.*$", "", cleaned, flags=re.DOTALL | re.IGNORECASE)
    return cleaned.strip()


class OllamaBrain(LocalAIBrain):
    """Drop-in replacement for LocalAIBrain that streams from a local Ollama server."""

    supports_training = False
    supports_gated_search_replace = True

    def __init__(self, config: AIConfig = CONFIG) -> None:
        super().__init__(config)
        self.chat_model = CHAT_MODEL
        self.code_model = CODE_MODEL
        self.status_text = f"Ollama backend ({self.chat_model}) - not checked yet"
        self._smi_cache: tuple[float, tuple[str, float, float]] | None = None

    # ------------------------------------------------------------------ loading
    @staticmethod
    def _has_model(name: str, installed: set[str]) -> bool:
        return name in installed or f"{name}:latest" in installed

    def ensure_loaded(self) -> None:
        if self.is_loaded:
            return
        with self._gpu_lock:
            if self.is_loaded:
                return
            try:
                resp = httpx.get(f"{OLLAMA_URL}/api/tags", timeout=5.0)
                resp.raise_for_status()
                installed = {m.get("name", "") for m in resp.json().get("models", [])}
            except Exception as exc:
                self.status_text = "Ollama not reachable"
                raise RuntimeError(
                    f"Ollama is not reachable at {OLLAMA_URL}. Install/start Ollama, or set MERLINAI_BACKEND=local."
                ) from exc
            if not self._has_model(self.chat_model, installed):
                self.status_text = "Ollama model missing"
                raise RuntimeError(
                    f"Ollama chat model `{self.chat_model}` is not downloaded. Run: ollama pull {self.chat_model}"
                )
            if not self._has_model(self.code_model, installed):
                # Fall back cleanly to chat_model if separate coder model isn't pulled
                self.code_model = self.chat_model
            self.is_loaded = True
            self.status_text = f"Ready ({self.chat_model} via Ollama)"

    # ------------------------------------------------------------------ generation
    def _chat_stream(
        self, model: str, messages: list[dict[str, str]], temperature: float, max_tokens: int
    ) -> Iterator[str]:
        payload = {
            "model": model,
            "messages": messages,
            "stream": True,
            "think": False,
            "keep_alive": "10m",
            "options": {
                "temperature": temperature,
                "top_p": self.config.top_p,
                "num_predict": max_tokens,
                "num_ctx": NUM_CTX,
                "repeat_penalty": 1.1,
            },
        }
        self.status_text = "Generating reply..."
        try:
            with httpx.stream(
                "POST",
                f"{OLLAMA_URL}/api/chat",
                json=payload,
                timeout=httpx.Timeout(300.0, connect=10.0),
            ) as resp:
                if resp.status_code == 404 and model != self.chat_model:
                    self.code_model = self.chat_model
                    yield from self._chat_stream(self.chat_model, messages, temperature, max_tokens)
                    return
                if resp.status_code != 200:
                    body = resp.read().decode("utf-8", "replace")[:300]
                    raise RuntimeError(f"Ollama error {resp.status_code}: {body}")
                for line in resp.iter_lines():
                    if not line:
                        continue
                    data = json.loads(line)
                    if data.get("error"):
                        raise RuntimeError(f"Ollama error: {data['error']}")
                    chunk = (data.get("message") or {}).get("content", "")
                    if chunk:
                        yield chunk
                    if data.get("done"):
                        break
        finally:
            self.status_text = f"Ready ({self.chat_model} via Ollama)"

    def stream_chat(
        self,
        user_message: str,
        history: list[dict[str, str]] | None = None,
        retrieved_passages: list[dict[str, Any]] | None = None,
        local_context: str = "",
    ) -> Iterator[str]:
        self.ensure_loaded()
        messages = self._build_chat_messages(
            history or [], user_message, retrieved_passages or [], local_context
        )
        temp = 0.25 if local_context else self.config.temperature
        yield from self._chat_stream(self.chat_model, messages, temp, self.config.max_new_tokens)

    def generate_text(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.25,
        max_tokens: int = 1200,
    ) -> str:
        """Non-chat generation used for code writing (self-upgrades and gated rewrites)."""
        self.ensure_loaded()
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        raw = "".join(self._chat_stream(self.code_model, messages, temperature, max_tokens))
        return _strip_think_blocks(raw)

    # ------------------------------------------------------------------ no weight training in this mode
    def train_on_samples(self, samples: list[dict[str, Any]], epochs: int | None = None) -> None:
        return None

    def check_and_heal_conversational_sanity(self) -> tuple[bool, bool, str]:
        return True, False, f"Ollama model {self.chat_model}"

    def reset_lora_adapter(self) -> None:
        return None

    # ------------------------------------------------------------------ telemetry (no CUDA context in this process)
    def _gpu_smi(self) -> tuple[str, float, float]:
        now = time.monotonic()
        if self._smi_cache and now - self._smi_cache[0] < 3.0:
            return self._smi_cache[1]
        info = ("CPU / unknown GPU", 0.0, 0.0)
        try:
            out = subprocess.run(
                ["nvidia-smi", "--query-gpu=name,memory.total,memory.used", "--format=csv,noheader,nounits"],
                capture_output=True,
                text=True,
                timeout=3.0,
            )
            if out.returncode == 0 and out.stdout.strip():
                name, total, used = [x.strip() for x in out.stdout.strip().splitlines()[0].split(",")]
                info = (name, float(total), float(used))
        except Exception:
            pass
        self._smi_cache = (now, info)
        return info

    def get_hardware_telemetry(self) -> dict[str, Any]:
        name, total, used = self._gpu_smi()
        return {
            "device": "ollama",
            "gpu_name": name,
            "vram_total_mb": total,
            "vram_allocated_mb": used,
            "vram_reserved_mb": used,
            "is_loaded": self.is_loaded,
            "is_training": False,
            "status_text": self.status_text,
            "base_model_id": f"ollama:{self.chat_model}",
            "total_params": 0,
            "trainable_lora_params": 0,
            "last_loss": None,
            "total_train_steps": 0,
            "training_supported": False,
            "training_status": "Ollama knowledge ingestion active; LoRA weight training unavailable",
        }


def create_brain(config: AIConfig = CONFIG) -> LocalAIBrain:
    """Pick the best available backend: Ollama if running, otherwise the built-in 0.5B PyTorch model."""
    mode = os.environ.get("MERLINAI_BACKEND", "auto").lower()
    if mode == "local":
        return LocalAIBrain(config)
    if mode == "ollama" or ollama_available():
        print(f"[MerlinAI] Using Ollama backend: {CHAT_MODEL}")
        return OllamaBrain(config)
    print("[MerlinAI] Ollama not detected - using built-in 0.5B model. (Install Ollama + `ollama pull qwen2.5:3b` for a stronger brain.)")
    return LocalAIBrain(config)
