"""End-to-end verification: Internet harvest -> FTS5 memory -> GTX 1650 GPU LoRA training -> Grounded Chat."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch
from fastapi.testclient import TestClient

from server import app, brain, learner, memory


def main() -> None:
    print("=== 1. Hardware Check ===")
    assert torch.cuda.is_available(), "CUDA GPU must be available!"
    print("GPU:", torch.cuda.get_device_name(0))

    # Pause background thread during deterministic verification
    learner.set_enabled(False)

    print("\n=== 2. Loading / Downloading Local Base Neural Weights ===")
    brain.ensure_loaded()
    hw = brain.get_hardware_telemetry()
    print(
        f"Loaded {hw['base_model_id']} on {hw['device']} | "
        f"Params: {hw['total_params']:,} total, {hw['trainable_lora_params']:,} trainable LoRA | "
        f"VRAM allocated: {hw['vram_allocated_mb']} MB / {hw['vram_total_mb']} MB"
    )

    print("\n=== 3. Live Internet Harvesting + GTX 1650 GPU Neural Training ===")
    res = learner.learn_topic_now("Artificial intelligence", train_immediately=True)
    print("Harvest & Train Result:", res)
    assert res["docs_added"] >= 1, "Expected at least 1 document harvested from internet"
    assert res["samples_added"] >= 2, "Expected conversational Q&A pairs synthesized"
    assert res["trained"] is not None, "Expected GPU LoRA training run to execute"

    peak_mb = round(torch.cuda.max_memory_allocated(0) / (1024 * 1024), 1)
    print(f"Peak GPU VRAM during training: {peak_mb} MB / {hw['vram_total_mb']} MB")
    assert peak_mb < 3600, f"Peak VRAM {peak_mb} MB too close to 4096 MB limit!"
    assert (ROOT / "data" / "lora_adapter" / "adapter_config.json").exists(), "LoRA adapter not saved!"

    print("\n=== 4. FastAPI Endpoints & Streaming Conversational Reply ===")
    with TestClient(app) as client:
        status_resp = client.get("/api/status")
        assert status_resp.status_code == 200
        status_json = status_resp.json()
        print(
            "API Status -> Docs learned:",
            status_json["knowledge"]["documents_learned"],
            "| Training runs:",
            status_json["knowledge"]["training_runs_count"],
        )

        chat_resp = client.post(
            "/api/chat",
            json={
                "message": "Hello! In two short sentences, what is artificial intelligence?",
                "history": [],
                "auto_discover": False,
            },
        )
        assert chat_resp.status_code == 200
        chat_data = chat_resp.json()
        print("AI Reply:", chat_data["reply"])
        print("Grounded Sources:", [s["title"] for s in chat_data["sources"]])
        assert len(chat_data["reply"]) > 15, "Expected coherent conversational response"

    # Re-enable auto-learning for normal operation
    learner.set_enabled(True)
    print("\nALL END-TO-END CHECKS PASSED!")


if __name__ == "__main__":
    main()
