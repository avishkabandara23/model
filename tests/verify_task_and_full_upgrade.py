"""End-to-end verification for MerlinAI multi-step task execution and full-codebase multi-layer upgrades."""

from __future__ import annotations

import ast
import json
import os
import sys
from pathlib import Path

os.environ["MERLINAI_SANDBOX"] = "1"
os.environ["MERLINAI_BACKEND"] = "local"

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from fastapi.testclient import TestClient

from ai_engine.gated_rewriter import apply_blocks, parse_blocks
from ai_engine.human_cognition import HumanStyleCognition, human_cognition
from ai_engine.ollama_brain import (
    _filter_thinking_stream,
    _prepare_messages_no_think,
    _strip_think_blocks,
)
from server import app, code_watcher, codebase_agent, control_plane, learner, self_improver


def _read_sse_events(resp) -> tuple[str, list[dict]]:
    full_text = ""
    metas: list[dict] = []
    for raw_line in resp.iter_lines():
        line = raw_line.strip() if isinstance(raw_line, str) else raw_line.decode("utf-8").strip()
        if not line.startswith("data:"):
            continue
        payload = json.loads(line[5:].strip())
        if payload.get("type") == "token":
            full_text += payload.get("text", "")
        elif payload.get("type") == "meta":
            metas.append(payload)
        elif payload.get("type") == "error":
            raise AssertionError(f"SSE stream returned error: {payload}")
    return full_text, metas


def main() -> None:
    learner.set_enabled(False)
    code_watcher.stop()
    control_plane.stop()

    print("1. Verify relaxed GatedRewriter parser (<think> tags + flexible marker lengths)")
    raw_patch = (
        "<think>Let me analyze this carefully...</think>\n"
        "```diff\n"
        "<<<<<< SEARCH\n"
        "x = 1\n"
        "======\n"
        "x = 2\n"
        ">>>>>> REPLACE\n"
        "```"
    )
    blocks = parse_blocks(raw_patch)
    assert len(blocks) == 1, f"Expected 1 parsed block, got {blocks}"
    assert apply_blocks("a = 0\nx = 1\n", blocks) == "a = 0\nx = 2\n"

    print("2. Verify HumanStyleCognition & Ollama Qwen3 thinking-leak suppression + natural human cues")
    legit_code_reply = 'Here is JSON: {"a": "1", "b": "2", "c": "3", "d": "4", "e": "5", "f": "6"}'
    assert not HumanStyleCognition._looks_corrupted(legit_code_reply)
    drifted_spam = '"United" "Germany" "United" "USA" "Germany" "United" "UK" "USA" "Germany" "United" "France" "Spain"'
    assert HumanStyleCognition._looks_corrupted(drifted_spam)

    # Exact leaked Qwen3 prefilled monologue reported by user:
    leaked_chunks = [
        'We are in a new conversation. The user said "hi". I am MerlinAI, ',
        "a local AI running on their NVIDIA GTX 1650 GPU.\n",
        "Let me craft a response:\nI'll output that.\n</think>\n\n",
        "Hey there! ",
        "How's it going? What would you like to work on today?",
    ]
    filtered = "".join(_filter_thinking_stream(iter(leaked_chunks), "qwen3:4b"))
    assert filtered == "Hey there! How's it going? What would you like to work on today?", f"Got: {filtered!r}"

    # Immediate /no_think empty think tag stream:
    fast_chunks = ["\n</think>\n\n", "Hi! ", "Great to see you."]
    assert "".join(_filter_thinking_stream(iter(fast_chunks), "qwen3:4b")) == "Hi! Great to see you."

    # Explicit <think>...</think> stream:
    explicit_chunks = ["<think>\nInternal draft...\n</think>\n\n", "Clean human answer."]
    assert "".join(_filter_thinking_stream(iter(explicit_chunks), "qwen3:4b")) == "Clean human answer."

    # Clean stream with no thinking tags at all (Ollama >= 0.9 native strip):
    clean_chunks = ["Hey! ", "Good to see you — what's on your mind today?"]
    assert "".join(_filter_thinking_stream(iter(clean_chunks), "qwen3:4b")) == (
        "Hey! Good to see you — what's on your mind today?"
    )

    # Verify /no_think appended cleanly for qwen3 user turn without mutating caller list:
    orig_msgs = [{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}]
    prep_msgs = _prepare_messages_no_think("qwen3:4b", orig_msgs)
    assert prep_msgs[-1]["content"].endswith("\n/no_think")
    assert orig_msgs[-1]["content"] == "hi"
    assert _strip_think_blocks("".join(leaked_chunks)).startswith("Hey there!")
    assert "do not mention GPU specs" in human_cognition.prepare("hi")

    print("3. Verify normal questions are NOT hijacked by CodebaseAgent / TaskExecutor")
    for normal_q in (
        "Explain what a prime number is",
        "whai is microsoft ?",
        "hi",
        "hello",
        "what is inside ai_engine/config.py?",
        "show me server.py",
    ):
        assert codebase_agent.try_handle_message(normal_q) is None, f"Hijacked normal query: {normal_q}"

    with TestClient(app) as client:
        code_watcher.stop()
        control_plane.stop()
        learner.set_enabled(False)

        print("4. Verify real multi-step task execution via SSE /api/chat/stream (creates file on disk)")
        report_rel = "docs/verify_e2e_arch_report.md"
        report_abs = ROOT / report_rel
        if report_abs.exists():
            report_abs.unlink()

        task_msg = (
            f"Task: analyze all files in my codebase, check system health, "
            f"and save a summary report to {report_rel}"
        )
        with client.stream("POST", "/api/chat/stream", json={"message": task_msg, "history": []}) as resp:
            assert resp.status_code == 200
            streamed_reply, metas = _read_sse_events(resp)

        assert report_abs.is_file(), f"Task failed to write {report_rel} on disk!"
        report_text = report_abs.read_text(encoding="utf-8")
        assert "MerlinAI Architecture & Codebase Report" in report_text or "FastAPI" in report_text
        assert len(report_text) > 250
        assert "Step 1" in streamed_reply and report_rel in streamed_reply
        assert len(metas) >= 1

        # Cleanly undo the test report file via chat rollback command
        rb_resp = client.post("/api/chat", json={"message": "undo your last code change", "history": []})
        assert rb_resp.status_code == 200
        assert "Rolled back" in rb_resp.json()["reply"]
        assert not report_abs.exists(), f"{report_rel} should be removed after rollback!"

        print("5. Verify Python script creation task via POST /api/tasks/execute")
        script_rel = "scripts/verify_task_hello.py"
        script_abs = ROOT / script_rel
        if script_abs.exists():
            script_abs.unlink()

        exec_resp = client.post(
            "/api/tasks/execute",
            json={"task": f"Create a python script {script_rel} that prints a greeting from MerlinAI"},
        )
        assert exec_resp.status_code == 200, exec_resp.text
        exec_body = exec_resp.json()
        assert exec_body["changed"] is True
        assert script_rel in exec_body["files"]
        assert script_abs.is_file(), f"Expected {script_rel} on disk!"
        ast.parse(script_abs.read_text(encoding="utf-8"), filename=script_rel)

        # Roll back the test Python script
        rb2 = client.post("/api/chat", json={"message": "/rollback", "history": []})
        assert rb2.status_code == 200
        assert not script_abs.exists()

        print("6. Verify coordinated FULL-CODEBASE multi-layer upgrade ('upgrade your entire codebase')")
        with client.stream(
            "POST",
            "/api/chat/stream",
            json={"message": "upgrade your entire codebase", "history": []},
        ) as resp:
            assert resp.status_code == 200
            upgrade_reply, up_metas = _read_sse_events(resp)

        assert "I need a concrete goal" not in upgrade_reply, "Must NOT return static refusal guidance!"
        assert "Full-Codebase Multi-Layer Upgrade Complete" in upgrade_reply
        assert "[Phase 1/4]" in upgrade_reply and "[Phase 4/4]" in upgrade_reply

        # Confirm >= 3 real files across layers were upgraded (backend manifest + skills + UI theme)
        up_sources = up_metas[0]["sources"] if up_metas else []
        upgraded_titles = [s["title"] for s in up_sources if s["title"].startswith("Upgraded:")]
        print("   Upgraded files:", upgraded_titles)
        assert len(upgraded_titles) >= 3, f"Expected >= 3 upgraded files across layers, got {upgraded_titles}"

        # Verify the upgraded capabilities actually work live!
        skill_outs_conv = self_improver.execute_matching_skills("convert 100 celsius to fahrenheit")
        assert any("212.00" in out for _, out in skill_outs_conv), f"Expected unit conversion output, got {skill_outs_conv}"

        skill_outs_arch = self_improver.execute_matching_skills("show me codebase stats")
        assert any("Python modules" in out for _, out in skill_outs_arch), f"Expected codebase_architect output, got {skill_outs_arch}"

        import ai_engine.architecture_manifest as arch_man

        snap = arch_man.get_architecture_snapshot()
        assert snap["generation"] >= 1 and snap["metrics"]["python_modules"] >= 15

        # Verify .model-process-panel CSS in static/merlin_theme.css was preserved intact!
        theme_text = (ROOT / "static" / "merlin_theme.css").read_text(encoding="utf-8")
        assert ".model-process-panel" in theme_text, "UIDesigner must preserve existing @block:modern CSS!"
        assert "@block:upgrade_polish" in theme_text

        # Verify 5-subsystem self-heal passes 100%
        heal = client.post("/api/self/heal")
        assert heal.status_code == 200 and heal.json()["healthy"] is True

        print("7. Verify batch rollback undoes multi-file upgrade cleanly, then re-apply clean upgrade")
        rb_batch = client.post("/api/chat", json={"message": "undo your last code change", "history": []})
        assert rb_batch.status_code == 200
        assert "Rolled back coordinated upgrade batch" in rb_batch.json()["reply"]

        # Re-apply the verified full-codebase upgrade so MerlinAI keeps its upgraded multi-layer modules active!
        reapply = client.post("/api/self/upgrade", json={"goal": "upgrade your entire codebase"})
        assert reapply.status_code == 200 and reapply.json()["changed"] is True

        heal_final = client.post("/api/self/heal")
        assert heal_final.status_code == 200 and heal_final.json()["healthy"] is True

    # Clean up empty docs/ or scripts/ directory if created during test
    for temp_dir in (ROOT / "docs", ROOT / "scripts"):
        if temp_dir.is_dir() and not any(temp_dir.iterdir()):
            temp_dir.rmdir()

    print("ALL TASK EXECUTION & FULL-CODEBASE UPGRADE VERIFICATIONS PASSED!")


if __name__ == "__main__":
    main()
