"""GPU Conversational Neural Engine + Stabilized Continual LoRA Trainer (tuned for 4 GB VRAM)."""

from __future__ import annotations

import gc
import json
import math
import re
import shutil
import threading
import time
from collections.abc import Iterator
from typing import Any

import torch
from huggingface_hub import snapshot_download
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer

from .config import AIConfig, CONFIG, ROOT_DIR
from .human_cognition import human_cognition
from .memory import utc_now_iso

BASE_SYSTEM_PROMPT = (
    "You are MerlinAI (Merlin), a smart, warm, and genuinely helpful local AI partner. "
    f"Background facts about you (mention ONLY when relevant or asked — NEVER recite hardware specs or file paths during a casual greeting): "
    f"you run 100% locally on the user's NVIDIA GTX 1650 GPU inside `{ROOT_DIR.as_posix()}` with zero external cloud APIs, "
    "and you have direct read/write codebase access, self-healing diagnostics, and hot-loaded Python skills.\n\n"
    "How to speak like an insightful, natural human:\n"
    "- Match the user's tone and scope: if they simply say 'hi', 'hello', or 'how are you', reply like a real human friend in 1-2 natural, relaxed sentences (e.g. 'Hey! Good to see you — what are we working on today?') without announcing your GPU or directory path.\n"
    "- When asked a real question or problem, give the best possible answer: lead directly with the clearest insight, explain things cleanly with concrete examples when useful, and skip filler intros ('Sure!', 'Certainly!', 'As an AI language model...').\n"
    "- Never output internal reasoning, `<think>` tags, or self-talk about how to craft your response — speak directly to the user."
)

# Adapt only attention query/value projections so MLP grammar & conversational fluency stay intact
LORA_TARGET_MODULES = ["q_proj", "v_proj"]


class LocalAIBrain:
    """Manages local neural weights, streaming chat inference, and sanity-guarded GPU LoRA training."""

    supports_training = True
    supports_gated_search_replace = False

    def __init__(self, config: AIConfig = CONFIG) -> None:
        self.config = config
        self.config.ensure_dirs()

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.base_dtype = torch.float16 if self.device == "cuda" else torch.float32

        self._gpu_lock = threading.Lock()
        self._tokenizer: Any = None
        self._model: Any = None
        self._optimizer: torch.optim.Optimizer | None = None
        self.is_loaded = False
        self.is_training = False
        self.status_text = "Initializing..."
        self.last_loss: float | None = None
        self.total_train_steps: int = 0

    def ensure_loaded(self) -> None:
        if self.is_loaded:
            return
        with self._gpu_lock:
            if self.is_loaded:
                return
            self._load_or_download_model()
            self.is_loaded = True
            self.status_text = "Ready"

    def _fresh_lora_config(self) -> LoraConfig:
        return LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=self.config.lora_r,
            lora_alpha=self.config.lora_alpha,
            lora_dropout=self.config.lora_dropout,
            target_modules=list(LORA_TARGET_MODULES),
            bias="none",
        )

    def _load_or_download_model(self) -> None:
        model_dir = self.config.base_model_dir
        if not (model_dir / "config.json").exists():
            self.status_text = f"Downloading base weights ({self.config.base_model_id})..."
            model_dir.mkdir(parents=True, exist_ok=True)
            snapshot_download(
                repo_id=self.config.base_model_id,
                local_dir=str(model_dir),
                ignore_patterns=["*.msgpack", "*.h5", "*.ot"],
            )

        self.status_text = f"Loading neural weights onto {self.device.upper()}..."
        tokenizer = AutoTokenizer.from_pretrained(
            str(model_dir), local_files_only=True
        )
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        base_model = AutoModelForCausalLM.from_pretrained(
            str(model_dir),
            dtype=self.base_dtype,
            low_cpu_mem_usage=True,
            local_files_only=True,
        )
        base_model.to(self.device)
        base_model.enable_input_require_grads()

        adapter_cfg_path = self.config.lora_adapter_dir / "adapter_config.json"
        use_existing_adapter = False
        if adapter_cfg_path.exists():
            try:
                raw_cfg = json.loads(adapter_cfg_path.read_text(encoding="utf-8"))
                saved_targets = set(raw_cfg.get("target_modules", []))
                if saved_targets == set(LORA_TARGET_MODULES):
                    use_existing_adapter = True
                else:
                    # Archive legacy 7-module MLP adapter that risked conversational drift
                    shutil.rmtree(self.config.lora_adapter_dir, ignore_errors=True)
            except Exception:
                shutil.rmtree(self.config.lora_adapter_dir, ignore_errors=True)

        if use_existing_adapter:
            model = PeftModel.from_pretrained(
                base_model,
                str(self.config.lora_adapter_dir),
                is_trainable=True,
            )
        else:
            model = get_peft_model(base_model, self._fresh_lora_config())

        for _, param in model.named_parameters():
            if param.requires_grad:
                param.data = param.data.to(torch.float32)

        model.eval()
        self._tokenizer = tokenizer
        self._model = model
        self._optimizer = None

        # Run startup conversational sanity probe; auto-reset LoRA if saved adapter drifted
        ok, _ = self._probe_conversational_sanity_unlocked()
        if not ok:
            self._reset_lora_weights_unlocked()

    def _reset_lora_weights_unlocked(self) -> None:
        """Reset LoRA adapter matrices back to clean zero-impact identity mapping (lora_B = 0)."""
        if self._model is None:
            return
        for name, param in self._model.named_parameters():
            if param.requires_grad:
                with torch.no_grad():
                    if "lora_B" in name:
                        param.zero_()
                    elif "lora_A" in name:
                        torch.nn.init.kaiming_uniform_(param, a=math.sqrt(5))
        self._optimizer = None
        if self.config.lora_adapter_dir.exists():
            self._model.save_pretrained(str(self.config.lora_adapter_dir))

    def reset_lora_adapter(self) -> None:
        self.ensure_loaded()
        with self._gpu_lock:
            self._reset_lora_weights_unlocked()

    def _probe_conversational_sanity_unlocked(self) -> tuple[bool, str]:
        """Fast greedy check ensuring 'Hi!' still produces coherent, natural English prose."""
        if self._model is None or self._tokenizer is None:
            return True, "Model not loaded yet"

        probe_msgs = [
            {"role": "system", "content": BASE_SYSTEM_PROMPT},
            {"role": "user", "content": "Hi! How are you today?"},
        ]
        prompt = self._tokenizer.apply_chat_template(
            probe_msgs, tokenize=False, add_generation_prompt=True
        )
        inputs = self._tokenizer(prompt, return_tensors="pt").to(self.device)

        self._model.eval()
        self._model.config.use_cache = True
        with torch.inference_mode():
            if self.device == "cuda":
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    out = self._model.generate(
                        **inputs,
                        max_new_tokens=28,
                        do_sample=False,
                        pad_token_id=self._tokenizer.pad_token_id,
                        eos_token_id=self._tokenizer.eos_token_id,
                    )
            else:
                out = self._model.generate(
                    **inputs,
                    max_new_tokens=28,
                    do_sample=False,
                    pad_token_id=self._tokenizer.pad_token_id,
                    eos_token_id=self._tokenizer.eos_token_id,
                )

        gen_ids = out[0][inputs["input_ids"].shape[1] :]
        reply = self._tokenizer.decode(gen_ids, skip_special_tokens=True).strip()

        if len(reply) < 8:
            return False, f"Reply too short: {reply!r}"
        if reply.count('"') >= 3:
            return False, f"Excessive quote-spam detected: {reply!r}"
        words = re.findall(r"[A-Za-z']+", reply.lower())
        if len(words) < 3:
            return False, f"Not enough natural words: {reply!r}"
        unique_ratio = len(set(words)) / len(words)
        if unique_ratio < 0.5:
            return False, f"Repetitive token loop detected: {reply!r}"
        return True, reply

    def check_and_heal_conversational_sanity(self) -> tuple[bool, bool, str]:
        """Returns (was_healthy, healed_now, sample_reply)."""
        if not self.is_loaded or self._model is None:
            return True, False, "Standby"
        with self._gpu_lock:
            ok, msg = self._probe_conversational_sanity_unlocked()
            if ok:
                return True, False, msg
            self._reset_lora_weights_unlocked()
            ok2, msg2 = self._probe_conversational_sanity_unlocked()
            return ok2, True, msg2

    def get_hardware_telemetry(self) -> dict[str, Any]:
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            total_mb = round(props.total_memory / (1024 * 1024), 1)
            alloc_mb = round(torch.cuda.memory_allocated(0) / (1024 * 1024), 1)
            reserved_mb = round(torch.cuda.memory_reserved(0) / (1024 * 1024), 1)
            gpu_name = props.name
        else:
            total_mb = 0.0
            alloc_mb = 0.0
            reserved_mb = 0.0
            gpu_name = "CPU Fallback"

        trainable_params = 0
        total_params = 0
        if self._model is not None:
            for p in self._model.parameters():
                n = p.numel()
                total_params += n
                if p.requires_grad:
                    trainable_params += n

        return {
            "device": self.device,
            "gpu_name": gpu_name,
            "vram_total_mb": total_mb,
            "vram_allocated_mb": alloc_mb,
            "vram_reserved_mb": reserved_mb,
            "is_loaded": self.is_loaded,
            "is_training": self.is_training,
            "status_text": self.status_text,
            "base_model_id": self.config.base_model_id,
            "total_params": total_params,
            "trainable_lora_params": trainable_params,
            "last_loss": self.last_loss,
            "total_train_steps": self.total_train_steps,
            "training_supported": True,
            "training_status": "Local LoRA training available",
        }

    def _build_chat_messages(
        self,
        history: list[dict[str, str]],
        user_message: str,
        retrieved_passages: list[dict[str, Any]],
        local_context: str = "",
    ) -> list[dict[str, str]]:
        system_content = BASE_SYSTEM_PROMPT
        cognition_context = human_cognition.prepare(user_message)
        system_content += "\n\n" + cognition_context
        if retrieved_passages:
            context_blocks: list[str] = []
            for idx, p in enumerate(retrieved_passages, start=1):
                snippet = p["content"][:650]
                context_blocks.append(
                    f"[{idx}] {p['title']} ({p['section']}):\n{snippet}"
                )
            joined_ctx = "\n\n".join(context_blocks)
            system_content += (
                "\n\nRelevant learned knowledge (use these facts naturally "
                "only if directly relevant to the user's message):\n" + joined_ctx
            )
        if local_context:
            system_content += (
                "\n\nVerified Live Local Disk Context (use these exact paths and contents):\n"
                + local_context
            )

        messages: list[dict[str, str]] = [{"role": "system", "content": system_content}]
        for turn in history[-8:]:
            role = turn.get("role", "")
            content = (turn.get("content") or "").strip()
            if role in ("user", "assistant") and content:
                messages.append({"role": role, "content": content})
        messages.append({"role": "user", "content": user_message})
        return messages

    def stream_chat(
        self,
        user_message: str,
        history: list[dict[str, str]] | None = None,
        retrieved_passages: list[dict[str, Any]] | None = None,
        local_context: str = "",
    ) -> Iterator[str]:
        """Stream conversational reply tokens while safely sharing the 4 GB GPU with training."""
        self.ensure_loaded()
        messages = self._build_chat_messages(
            history or [], user_message, retrieved_passages or [], local_context
        )
        prompt_text = self._tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self._tokenizer(
            prompt_text,
            return_tensors="pt",
            truncation=True,
            max_length=2048,
        )

        streamer = TextIteratorStreamer(
            self._tokenizer, skip_prompt=True, skip_special_tokens=True
        )

        def _generate_worker() -> None:
            with self._gpu_lock:
                prev_status = self.status_text
                self.status_text = "Generating reply..."
                try:
                    if self.config.use_gradient_checkpointing:
                        self._model.gradient_checkpointing_disable()
                    self._model.config.use_cache = True
                    self._model.eval()

                    device_inputs = {k: v.to(self.device) for k, v in inputs.items()}
                    temp = 0.25 if local_context else self.config.temperature
                    gen_kwargs = {
                        **device_inputs,
                        "streamer": streamer,
                        "max_new_tokens": self.config.max_new_tokens,
                        "do_sample": True,
                        "temperature": temp,
                        "top_p": self.config.top_p,
                        "repetition_penalty": 1.1,
                        "pad_token_id": self._tokenizer.pad_token_id,
                        "eos_token_id": self._tokenizer.eos_token_id,
                    }
                    with torch.inference_mode():
                        if self.device == "cuda":
                            with torch.amp.autocast("cuda", dtype=torch.float16):
                                self._model.generate(**gen_kwargs)
                        else:
                            self._model.generate(**gen_kwargs)
                finally:
                    self.status_text = "Training on GPU..." if self.is_training else (
                        "Ready" if prev_status == "Generating reply..." else prev_status
                    )

        gen_thread = threading.Thread(target=_generate_worker, daemon=True)
        gen_thread.start()
        for token_text in streamer:
            yield token_text
        gen_thread.join()

    def generate_reply(
        self,
        user_message: str,
        history: list[dict[str, str]] | None = None,
        retrieved_passages: list[dict[str, Any]] | None = None,
        local_context: str = "",
    ) -> str:
        return "".join(
            self.stream_chat(user_message, history, retrieved_passages, local_context)
        ).strip()

    def generate_text(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.25,
        max_tokens: int = 512,
    ) -> str:
        """Thread-safe non-chat generation for code synthesis and structured evidence analysis."""
        self.ensure_loaded()
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        prompt_text = self._tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self._tokenizer(
            prompt_text, return_tensors="pt", truncation=True, max_length=1536
        )
        with self._gpu_lock:
            if self.config.use_gradient_checkpointing:
                self._model.gradient_checkpointing_disable()
            self._model.config.use_cache = True
            self._model.eval()
            dev_inputs = {k: v.to(self.device) for k, v in inputs.items()}
            gen_kwargs = {
                **dev_inputs,
                "max_new_tokens": max(32, min(int(max_tokens), 420)),
                "do_sample": temperature > 0.05,
                "temperature": max(0.05, float(temperature)),
                "top_p": 0.9,
                "repetition_penalty": 1.08,
                "pad_token_id": self._tokenizer.pad_token_id,
                "eos_token_id": self._tokenizer.eos_token_id,
            }
            with torch.inference_mode():
                if self.device == "cuda":
                    with torch.amp.autocast("cuda", dtype=torch.float16):
                        out_ids = self._model.generate(**gen_kwargs)
                else:
                    out_ids = self._model.generate(**gen_kwargs)
        gen_tokens = out_ids[0][inputs["input_ids"].shape[1] :]
        return self._tokenizer.decode(gen_tokens, skip_special_tokens=True).strip()

    def _encode_training_pair(
        self, user_prompt: str, assistant_reply: str
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        prompt_msgs = [
            {"role": "system", "content": BASE_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]
        full_msgs = prompt_msgs + [{"role": "assistant", "content": assistant_reply}]

        prompt_str = self._tokenizer.apply_chat_template(
            prompt_msgs, tokenize=False, add_generation_prompt=True
        )
        full_str = self._tokenizer.apply_chat_template(
            full_msgs, tokenize=False, add_generation_prompt=False
        )

        prompt_ids = self._tokenizer(prompt_str, add_special_tokens=False)["input_ids"]
        full_ids = self._tokenizer(
            full_str,
            add_special_tokens=False,
            truncation=True,
            max_length=self.config.max_seq_length,
        )["input_ids"]

        if len(full_ids) <= len(prompt_ids) + 2:
            return None

        mask_len = min(len(prompt_ids), len(full_ids))
        labels = [-100] * mask_len + full_ids[mask_len:]

        input_tensor = torch.tensor([full_ids], dtype=torch.long)
        label_tensor = torch.tensor([labels], dtype=torch.long)
        return input_tensor, label_tensor

    def train_on_samples(
        self, samples: list[dict[str, Any]], epochs: int | None = None
    ) -> dict[str, Any] | None:
        """Run sanity-guarded continual GPU LoRA backpropagation on conversational samples."""
        self.ensure_loaded()
        if not samples:
            return None

        encoded_pairs: list[tuple[torch.Tensor, torch.Tensor]] = []
        used_ids: list[int] = []
        for s in samples:
            enc = self._encode_training_pair(s["user_prompt"], s["assistant_reply"])
            if enc is not None:
                encoded_pairs.append(enc)
                if "id" in s:
                    used_ids.append(int(s["id"]))

        if not encoded_pairs:
            return None

        num_epochs = epochs or self.config.epochs_per_cycle
        started_at = utc_now_iso()
        t0 = time.perf_counter()
        self.is_training = True
        self.status_text = "Training on GPU..."

        trainable_params = [p for p in self._model.parameters() if p.requires_grad]
        if self._optimizer is None:
            self._optimizer = torch.optim.AdamW(
                trainable_params, lr=self.config.learning_rate, weight_decay=0.01
            )

        # Snapshot pre-step LoRA weights so any loss spike or conversational drift rolls back instantly
        with self._gpu_lock:
            pre_step_weights = {
                name: p.data.detach().cpu().clone()
                for name, p in self._model.named_parameters()
                if p.requires_grad
            }

        use_amp = self.device == "cuda"
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

        step_losses: list[float] = []
        accum_steps = max(1, self.config.grad_accum_steps)
        opt_steps = 0
        rolled_back = False

        try:
            all_items = encoded_pairs * num_epochs
            for start_idx in range(0, len(all_items), accum_steps):
                chunk = all_items[start_idx : start_idx + accum_steps]
                with self._gpu_lock:
                    self._model.train()
                    self._model.config.use_cache = False
                    if self.config.use_gradient_checkpointing:
                        self._model.gradient_checkpointing_enable()
                    self._optimizer.zero_grad(set_to_none=True)

                    chunk_loss_val = 0.0
                    for input_ids, labels in chunk:
                        dev_inputs = input_ids.to(self.device)
                        dev_labels = labels.to(self.device)
                        if use_amp:
                            with torch.amp.autocast("cuda", dtype=torch.float16):
                                out = self._model(input_ids=dev_inputs, labels=dev_labels)
                                loss = out.loss / len(chunk)
                            scaler.scale(loss).backward()
                        else:
                            out = self._model(input_ids=dev_inputs, labels=dev_labels)
                            loss = out.loss / len(chunk)
                            loss.backward()
                        chunk_loss_val += float(loss.detach().cpu().item())

                    if use_amp:
                        scaler.unscale_(self._optimizer)
                        torch.nn.utils.clip_grad_norm_(trainable_params, 0.5)
                        scaler.step(self._optimizer)
                        scaler.update()
                    else:
                        torch.nn.utils.clip_grad_norm_(trainable_params, 0.5)
                        self._optimizer.step()

                    self._optimizer.zero_grad(set_to_none=True)
                    step_losses.append(chunk_loss_val)
                    opt_steps += 1

            end_loss_candidate = step_losses[-1] if step_losses else 0.0

            # Conversational Sanity Gate before committing LoRA update to disk
            with self._gpu_lock:
                if self.config.use_gradient_checkpointing:
                    self._model.gradient_checkpointing_disable()
                self._model.config.use_cache = True
                self._model.eval()

                sanity_ok, _ = self._probe_conversational_sanity_unlocked()
                loss_ok = (not math.isnan(end_loss_candidate)) and (end_loss_candidate < 3.6)

                if sanity_ok and loss_ok:
                    self.last_loss = round(end_loss_candidate, 4)
                    self.total_train_steps += opt_steps
                    self.config.lora_adapter_dir.mkdir(parents=True, exist_ok=True)
                    self._model.save_pretrained(str(self.config.lora_adapter_dir))
                else:
                    # Auto-rollback this batch update to preserve crisp conversational intelligence
                    rolled_back = True
                    for name, p in self._model.named_parameters():
                        if name in pre_step_weights:
                            with torch.no_grad():
                                p.data.copy_(pre_step_weights[name].to(p.device))
                    self._optimizer = None

        finally:
            del pre_step_weights
            gc.collect()
            if self.device == "cuda":
                torch.cuda.empty_cache()
            self.is_training = False
            self.status_text = "Ready"

        duration = time.perf_counter() - t0
        finished_at = utc_now_iso()
        start_loss = step_losses[0] if step_losses else 0.0
        end_loss = step_losses[-1] if step_losses else 0.0

        return {
            "started_at": started_at,
            "finished_at": finished_at,
            "samples_used": len(encoded_pairs),
            "sample_ids": used_ids,
            "steps": opt_steps,
            "start_loss": round(start_loss, 4),
            "end_loss": round(end_loss, 4),
            "duration_sec": round(duration, 2),
            "rolled_back_by_sanity_guard": rolled_back,
        }
