"""Central configuration tuned for local offline operation + GTX 1650 (4 GB VRAM)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
MODELS_DIR = ROOT_DIR / "models"


@dataclass
class AIConfig:
    # Directories
    data_dir: Path = DATA_DIR
    models_dir: Path = MODELS_DIR
    db_path: Path = DATA_DIR / "knowledge.db"
    base_model_dir: Path = MODELS_DIR / "base_model"
    lora_adapter_dir: Path = DATA_DIR / "lora_adapter"

    # Base open-weights neural network (100% local execution, zero cloud AI APIs).
    # Qwen2.5-0.5B-Instruct (~0.99 GB FP16 VRAM) fits both live chat AND GPU LoRA
    # backpropagation comfortably inside a 4 GB GTX 1650 without OOM crashes.
    base_model_id: str = os.environ.get(
        "MERLINAI_BASE_MODEL",
        os.environ.get("OWNAI_BASE_MODEL", "huihui-ai/Qwen2.5-0.5B-Instruct-abliterated-v3"),
    )

    # LoRA GPU Continual Training hyperparameters (tuned for 4 GB VRAM + zero catastrophic forgetting)
    lora_r: int = 8
    lora_alpha: int = 8
    lora_dropout: float = 0.05
    learning_rate: float = 2.5e-5
    max_seq_length: int = 512
    micro_batch_size: int = 1
    grad_accum_steps: int = 4
    use_gradient_checkpointing: bool = False
    min_samples_per_train_cycle: int = 16
    max_samples_per_train_cycle: int = 12
    epochs_per_cycle: int = 1

    # Generation / Chat parameters
    max_new_tokens: int = 1024
    temperature: float = 0.55
    top_p: float = 0.9
    rag_top_k: int = 3

    # Autonomous Internet Harvester settings
    user_agent: str = "MerlinAI-LocalSelfLearner/1.0 (+http://localhost:8000; educational local AI)"
    http_timeout_sec: float = 12.0
    auto_learn_on_startup: bool = True
    crawl_interval_sec: float = 60.0
    max_discovered_topics_per_page: int = 3

    # Starter seed topics when database boots for the first time
    seed_topics: list[str] = field(
        default_factory=lambda: [
            "Artificial intelligence",
            "Machine learning",
            "Python (programming language)",
            "Solar System",
            "Computer science",
            "Internet",
            "Renewable energy",
            "Neuroscience",
            "Robotics",
            "World history",
            "Quantum computing",
            "Climate change",
        ]
    )

    # Local Server settings
    host: str = os.environ.get("MERLINAI_HOST", os.environ.get("OWNAI_HOST", "127.0.0.1"))
    port: int = int(os.environ.get("MERLINAI_PORT", os.environ.get("OWNAI_PORT", "8000")))

    def ensure_dirs(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.models_dir.mkdir(parents=True, exist_ok=True)


CONFIG = AIConfig()
