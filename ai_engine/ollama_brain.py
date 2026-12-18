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
    """Remove <think>...</think> or template-prefilled ...</think> reasoning blocks."""
    cleaned = text
    if "</think>" in cleaned.lower():
        cleaned = re.sub(r"^[\s\S]*?</think>\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"<think>[\s\S]*?</think>\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"<think>[\s\S]*$", "", cleaned, flags=re.IGNORECASE)
    return cleaned.strip()


def _is_thinking_model(model_name: str) -> bool:
    low = model_name.lower()
    return any(tag in low for tag in ("qwen3", "qwq", "deepseek-r1", "-r1"))


def _prepare_messages_no_think(model: str, messages: list[dict[str, str]]) -> list[dict[str, str]]:
    """Append Qwen3's native /no_think soft-switch so older Ollama templates skip chain-of-thought."""
    if "qwen3" not in model.lower() or not messages:
        return messages
    cloned = [dict(m) for m in messages]
    for idx in range(len(cloned) - 1, -1, -1):
        if cloned[idx].get("role") == "user":
            content = cloned[idx].get("content", "")
            if "/no_think" not in content and "/think" not in content:
                cloned[idx]["content"] = f"{content}\n/no_think"
            break
    return cloned


def _filter_thinking_stream(chunks: Iterator[str], model: str) -> Iterator[str]:
    """Stream clean reply tokens while stripping <think>...</think> and prefilled ...</think> blocks."""
    thinking_capable = _is_thinking_model(model)
    buffer = ""
    header_resolved = not thinking_capable
    in_explicit_think = False

    meta_monologue_re = re.compile(
        r"^\s*(?:we are in a|the user (?:said|asked|wants|just|is)|okay,\s*(?:let'?s|the user)|"
        r"hmm,\s*let|let me (?:think|analyze|craft|respond)|first,\s*the user)",
        re.IGNORECASE,
    )

    for chunk in chunks:
        if not chunk:
            continue
        if header_resolved and not in_explicit_think:
            if "<think>" in chunk.lower():
                idx = chunk.lower().find("<think>")
                before = chunk[:idx]
                if before:
                    yield before
                buffer = chunk[idx + 7 :]
                in_explicit_think = True
                continue
            yield chunk
            continue

        buffer += chunk
        low_buf = buffer.lower()

        if in_explicit_think:
            end_idx = low_buf.find("</think>")
            if end_idx != -1:
                after = buffer[end_idx + 8 :].lstrip()
                buffer = ""
                in_explicit_think = False
                header_resolved = True
                if after:
                    yield after
            continue

        # Header resolution for thinking-capable models (handles `<think>...</think>` AND prefilled `...</think>`)
        if "</think>" in low_buf:
            end_idx = low_buf.rfind("</think>")
            after = buffer[end_idx + 8 :].lstrip()
            buffer = ""
            header_resolved = True
            if after:
                yield after
            continue

        stripped_low = low_buf.lstrip()
        if stripped_low.startswith("<think>"):
            open_idx = low_buf.find("<think>")
            buffer = buffer[open_idx + 7 :]
            in_explicit_think = True
            continue

        # Wait at least 36 chars so `/no_think`'s immediate `\n</think>\n\n` is always caught;
        # if no tag appeared and text does not look like internal meta-monologue, flush live!
        if len(buffer) >= 36 and not stripped_low.startswith("<") and not meta_monologue_re.match(buffer):
            header_resolved = True
            out = buffer
            buffer = ""
            yield out

    # End of stream fallback: strip any residual tags and flush if non-empty
    if buffer and not in_explicit_think:
        cleaned_tail = _strip_think_blocks(buffer)
        if cleaned_tail:
            yield cleaned_tail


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
    def _raw_ollama_chunks(
        self, model: str, messages: list[dict[str, str]], temperature: float, max_tokens: int
    ) -> Iterator[str]:
        prepared_messages = _prepare_messages_no_think(model, messages)
        payload = {
            "model": model,
            "messages": prepared_messages,
            "stream": True,
            "think": False,
            "keep_alive": "10m",
            "options": {
                "temperature": temperature,
                "top_p": self.config.top_p,
                "num_predict": max_tokens,
                "num_ctx": NUM_CTX,
                "repeat_penalty": 1.08,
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
                    yield from self._raw_ollama_chunks(self.chat_model, messages, temperature, max_tokens)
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

    def _chat_stream(
        self, model: str, messages: list[dict[str, str]], temperature: float, max_tokens: int
    ) -> Iterator[str]:
        yield from _filter_thinking_stream(
            self._raw_ollama_chunks(model, messages, temperature, max_tokens),
            model,
        )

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
