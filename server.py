"""Local FastAPI Server for MerlinAI: Chat + Local Codebase Access + Self-Healing & Self-Upgrade + Internet Learning."""

from __future__ import annotations

import asyncio
import json
import os
import queue
import re
import subprocess
import sys
import threading
import time
import traceback
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from ai_engine.auto_learner import AutoInternetLearner
from ai_engine.brain import LocalAIBrain
from ai_engine.codebase_agent import CodebaseAgent
from ai_engine.config import CONFIG, ROOT_DIR
from ai_engine.control_plane import ControlPlane
from ai_engine.live_reloader import LiveCodeWatcher
from ai_engine.local_files import LocalDirectoryManager
from ai_engine.human_cognition import human_cognition
from ai_engine.analysis_journal import AnalysisJournal
from ai_engine.memory import KnowledgeMemory
from ai_engine.ollama_brain import create_brain
from ai_engine.self_improver import SelfImproverEngine
from ai_engine.web_harvester import WebHarvester

STATIC_DIR = Path(__file__).resolve().parent / "static"

memory = KnowledgeMemory(CONFIG.db_path, seed_topics=CONFIG.seed_topics)
analysis_journal = AnalysisJournal(CONFIG.db_path)
local_files = LocalDirectoryManager(memory=memory)
harvester = WebHarvester(CONFIG)
brain = create_brain(CONFIG)
self_improver = SelfImproverEngine(
    memory=memory, brain=brain, local_manager=local_files
)
codebase_agent = CodebaseAgent(
    self_improver=self_improver,
    local_files=local_files,
    harvester=harvester,
    analysis_journal=analysis_journal,
)
learner = AutoInternetLearner(
    brain=brain,
    memory=memory,
    harvester=harvester,
    local_manager=local_files,
    self_improver=self_improver,
    config=CONFIG,
)
learner.analysis_journal = analysis_journal
learner.enable_playground(ROOT_DIR)
control_plane = ControlPlane(
    root_dir=ROOT_DIR,
    self_improver=self_improver,
    memory=memory,
    learner=learner,
    task_executor=codebase_agent.task_executor,
)
learner.control_plane = control_plane
code_watcher = LiveCodeWatcher(
    memory=memory,
    brain=brain,
    learner=learner,
    self_improver=self_improver,
    local_files=local_files,
)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    memory.log_event("system", "MerlinAI local server starting up with Live Auto-Reload & Self-Healing.")
    local_files.scan_and_ingest_all()
    self_improver.run_self_diagnostics_and_heal()
    learner.start_background_loop()
    control_plane.start()
    code_watcher.start()
    yield
    code_watcher.stop()
    control_plane.stop()
    learner.stop()


app = FastAPI(
    title="MerlinAI Local Self-Healing & Auto-Reloading Server",
    description="100% local GPU conversational AI with automatic live code reload, self-healing, and internet training.",
    version="1.4.0",
    lifespan=lifespan,
)


@app.middleware("http")
async def disable_static_cache(request: Request, call_next):
    response = await call_next(request)
    if request.url.path == "/" or request.url.path.startswith("/static/"):
        response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
        response.headers["Pragma"] = "no-cache"
    return response


app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


class ChatTurn(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=4000)
    history: list[ChatTurn] = Field(default_factory=list)
    auto_discover: bool = True


class LearnRequest(BaseModel):
    topic_or_url: str = Field(..., min_length=1, max_length=500)
    train_now: bool = True


class LocalDirRequest(BaseModel):
    path: str = Field(..., min_length=1, max_length=500)
    train_now: bool = False


class LocalScanRequest(BaseModel):
    train_now: bool = False


class TeachRequest(BaseModel):
    prompt: str = Field(..., min_length=2, max_length=1000)
    reply: str = Field(..., min_length=2, max_length=2000)
    train_now: bool = True


class ToggleAutoLearnRequest(BaseModel):
    enabled: bool


class SelfUpgradeRequest(BaseModel):
    goal: str = Field(..., min_length=4, max_length=1000)


class SelfPatchRequest(BaseModel):
    rel_path: str = Field(..., min_length=2, max_length=260)
    new_content: str = Field(..., min_length=1, max_length=200000)
    reason: str = Field(default="Manual verified codebase patch", max_length=300)


class RollbackRequest(BaseModel):
    upgrade_id: int


class TaskExecuteRequest(BaseModel):
    task: str = Field(..., min_length=3, max_length=3000)


class ControlPlaneTaskRequest(BaseModel):
    kind: str = Field(default="execute_task", min_length=3, max_length=80)
    payload: dict[str, Any] = Field(default_factory=dict)


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/status")
async def api_status() -> dict[str, Any]:
    hw = brain.get_hardware_telemetry()
    stats = memory.get_stats()
    entries = local_files.list_accessible_files(max_files=200)
    return {
        "hardware": hw,
        "learner": {
            "enabled": learner.enabled,
            "current_activity": learner.current_activity,
            "skills_created": learner._skills_created,
            "topics_since_skill": learner._topics_since_skill,
            "architecture_upgrades": learner._architecture_upgrades,
            "topics_since_architecture": learner._topics_since_architecture,
            "topics_since_analysis": learner._topics_since_analysis,
            "playground_runs": learner.playground_runs,
            "heartbeat_age_sec": round(
                max(0.0, time.monotonic() - learner.last_heartbeat),
                1,
            ),
            "last_error": learner.last_error,
        },
        "local": {
            "allowed_dirs": local_files.get_allowed_dirs(),
            "visible_files_count": len(entries),
            "sample_files": [e.rel_path for e in entries[:40]],
        },
        "self_improver": self_improver.get_status_summary(),
        "live_reload": code_watcher.get_telemetry(),
        "control_plane": control_plane.status(),
        "knowledge": stats,
        "human_cognition": human_cognition.status(),
        "analysis_journal": analysis_journal.recent(10),
    }


@app.get("/api/control-plane")
async def api_control_plane_status() -> dict[str, Any]:
    return control_plane.status()


@app.get("/api/control-plane/tasks")
async def api_control_plane_tasks() -> dict[str, Any]:
    status = control_plane.status()
    return {"tasks": status["tasks"], "recent_events": status["recent_events"]}


@app.post("/api/control-plane/tasks")
async def api_submit_control_plane_task(req: ControlPlaneTaskRequest) -> dict[str, Any]:
    try:
        task_id = control_plane.submit(req.kind, req.payload)
        return {"task_id": task_id, "kind": req.kind, "status": "queued"}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/tasks/execute")
async def api_execute_task(req: TaskExecuteRequest) -> dict[str, Any]:
    try:
        return await asyncio.to_thread(
            codebase_agent.task_executor.execute_task, req.task
        )
    except Exception as exc:
        self_improver.record_incident(
            component="task_executor",
            error=str(exc),
            tb=traceback.format_exc(),
            auto_heal=False,
        )
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/analysis")
async def api_analysis(limit: int = Query(20, ge=1, le=100)) -> dict[str, Any]:
    return {"entries": analysis_journal.recent(limit)}


@app.post("/api/analysis")
async def api_record_analysis(req: dict[str, Any]) -> dict[str, Any]:
    required = ("subject", "question", "known", "found", "evidence", "decision", "rationale")
    missing = [key for key in required if key not in req]
    if missing:
        raise HTTPException(status_code=422, detail=f"Missing fields: {', '.join(missing)}")
    entry_id = analysis_journal.record(
        subject=str(req["subject"]),
        question=str(req["question"]),
        known=list(req["known"]),
        found=list(req["found"]),
        evidence=list(req["evidence"]),
        decision=str(req["decision"]),
        rationale=str(req["rationale"]),
        confidence=float(req.get("confidence", 0.5)),
    )
    return {"id": entry_id}


@app.post("/api/analysis/analyze")
async def api_analyze_topic(req: dict[str, Any]) -> dict[str, Any]:
    subject = str(req.get("subject", "")).strip()
    question = str(req.get("question", subject)).strip()
    if not subject or not question:
        raise HTTPException(status_code=422, detail="subject and question are required")

    passages = memory.search_passages(question or subject, top_k=8)
    evidence = [
        {
            "title": p.get("title", ""),
            "section": p.get("section", ""),
            "url": p.get("url", ""),
            "content": str(p.get("content", ""))[:1200],
        }
        for p in passages
    ]
    if not evidence:
        entry_id = analysis_journal.record(
            subject=subject,
            question=question,
            known=[],
            found=["No sufficiently relevant stored evidence was found."],
            evidence=[],
            decision="Defer decision; gather relevant evidence before concluding.",
            rationale="The knowledge store returned no relevant passages.",
            confidence=0.1,
        )
        return {"id": entry_id}

    system_prompt = (
        "Analyze only the supplied evidence. Return valid JSON with exactly these keys: "
        "known (string array), found (string array), decision (string), rationale (string), "
        "confidence (number 0 to 1). Do not claim evidence that is absent."
    )
    evidence_text = json.dumps(evidence, ensure_ascii=False)[:12000]
    user_prompt = (
        f"Subject: {subject}\nQuestion: {question}\nEvidence:\n{evidence_text}\n\n"
        "Known should be prior/store-supported facts. Found should be conclusions supported "
        "by the evidence. Decision should be an actionable conclusion or explicit deferral."
    )
    raw = await asyncio.to_thread(
        brain.generate_text,
        system_prompt,
        user_prompt,
        0.2,
        900,
    )
    try:
        parsed_text = raw.strip()
        if "```" in parsed_text:
            parts = parsed_text.split("```")
            parsed_text = next(
                (part.strip().removeprefix("json").strip() for part in parts if "{" in part),
                parsed_text,
            )
        parsed = json.loads(parsed_text)
    except (json.JSONDecodeError, StopIteration):
        raise HTTPException(status_code=502, detail="Model did not return valid analysis JSON")

    known = [str(x) for x in parsed.get("known", [])]
    found = [str(x) for x in parsed.get("found", [])]
    decision = str(parsed.get("decision", "")).strip()
    rationale = str(parsed.get("rationale", "")).strip()
    try:
        confidence = float(parsed.get("confidence", 0.5))
    except (TypeError, ValueError):
        confidence = 0.5
    if not decision or not rationale:
        raise HTTPException(status_code=502, detail="Model analysis omitted decision or rationale")

    entry_id = analysis_journal.record(
        subject=subject,
        question=question,
        known=known,
        found=found,
        evidence=evidence,
        decision=decision,
        rationale=rationale,
        confidence=confidence,
    )
    return {"id": entry_id}


@app.post("/api/control-plane/workers")
async def api_spawn_control_plane_workers(count: int = Query(1, ge=1, le=8)) -> dict[str, Any]:
    status = control_plane.status()
    target = min(status["alive_workers"] + count, control_plane.max_workers)
    control_plane.ensure_workers(target)
    return control_plane.status()


@app.get("/api/local")
async def api_local_info() -> dict[str, Any]:
    entries = local_files.list_accessible_files(max_files=200)
    return {
        "allowed_dirs": local_files.get_allowed_dirs(),
        "files": [
            {
                "rel_path": e.rel_path,
                "abs_path": str(e.abs_path),
                "size_bytes": e.size_bytes,
            }
            for e in entries
        ],
    }


@app.post("/api/local/dirs")
async def api_add_local_dir(req: LocalDirRequest) -> dict[str, Any]:
    try:
        added_path = local_files.add_directory(req.path)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    scan_res = await asyncio.to_thread(local_files.scan_and_ingest_all)
    trained = None
    if req.train_now:
        trained = await asyncio.to_thread(learner.run_manual_training)
    return {
        "added_dir": str(added_path),
        "allowed_dirs": local_files.get_allowed_dirs(),
        "scan": scan_res,
        "trained": trained,
    }


@app.post("/api/local/scan")
async def api_scan_local_dirs(req: LocalScanRequest) -> dict[str, Any]:
    scan_res = await asyncio.to_thread(local_files.scan_and_ingest_all)
    trained = None
    if req.train_now:
        trained = await asyncio.to_thread(learner.run_manual_training)
    return {
        "allowed_dirs": local_files.get_allowed_dirs(),
        "scan": scan_res,
        "trained": trained,
    }


# -------------------------------------------------------------------------
# Self-Healing & Self-Upgrading Endpoints
# -------------------------------------------------------------------------
@app.post("/api/self/heal")
async def api_self_heal() -> dict[str, Any]:
    return await asyncio.to_thread(self_improver.run_self_diagnostics_and_heal)


@app.post("/api/self/upgrade")
async def api_self_upgrade(req: SelfUpgradeRequest) -> dict[str, Any]:
    try:
        return await asyncio.to_thread(
            codebase_agent.run_upgrade_goal, req.goal
        )
    except Exception as exc:
        self_improver.record_incident(
            component="self_upgrade",
            error=str(exc),
            tb=traceback.format_exc(),
            auto_heal=False,
        )
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/chat/clear")
async def api_chat_clear() -> dict[str, Any]:
    human_cognition.clear()
    return {"cleared": True}


@app.get("/api/self/file")
async def api_read_project_file(path: str = Query(..., min_length=1)) -> dict[str, Any]:
    norm = path.strip().replace("\\", "/").lstrip("/")
    target = (ROOT_DIR / norm).resolve()
    if not target.is_relative_to(ROOT_DIR.resolve()) or not target.is_file():
        raise HTTPException(status_code=404, detail="Project file not found.")
    content = local_files.read_text_safely(target, max_chars=120000)
    return {"rel_path": norm, "content": content}


@app.post("/api/self/patch")
async def api_self_patch(req: SelfPatchRequest) -> dict[str, Any]:
    try:
        return await asyncio.to_thread(
            self_improver.apply_verified_edit,
            rel_path=req.rel_path,
            new_content=req.new_content,
            reason=req.reason,
            origin="verified_code_editor",
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/self/rollback")
async def api_self_rollback(req: RollbackRequest) -> dict[str, Any]:
    try:
        return await asyncio.to_thread(self_improver.rollback_by_id, req.upgrade_id)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/self/restart")
async def api_self_restart() -> dict[str, Any]:
    """Exit with code 42 so start.bat supervisor immediately hot-restarts the upgraded server."""
    memory.log_event("upgrade", "Triggering hot-restart (exit code 42) to load core upgrades.")

    def _delayed_exit() -> None:
        import time

        time.sleep(0.6)
        learner.stop()
        os._exit(42)

    threading.Thread(target=_delayed_exit, daemon=True).start()
    return {"restarting": True, "exit_code": 42}


# -------------------------------------------------------------------------
# Chat & Learning Endpoints
# -------------------------------------------------------------------------
def _prepare_context_and_curiosity(
    user_msg: str, auto_discover: bool
) -> tuple[str, list[dict[str, Any]], list[dict[str, str]], str | None, list[str]]:
    local_ctx, local_sources = local_files.build_live_chat_context(user_msg)
    skill_outputs = self_improver.execute_matching_skills(user_msg)

    sources = list(local_sources)
    media_tags: list[str] = []
    if skill_outputs:
        skill_block = "\n".join(
            f"[Active Skill `{name}` Output]: {out}" for name, out in skill_outputs
        )
        local_ctx = (local_ctx + "\n\n" + skill_block).strip()
        for name, out in skill_outputs:
            sources.append(
                {"title": f"Skill: {name}", "section": "Executed Locally", "url": f"skill://{name}"}
            )
            for m in re.finditer(r"!\[[^\]]*\]\(/static/captures/[A-Za-z0-9_.\-]+\)", out):
                media_tags.append(m.group(0))

    raw_passages = memory.search_passages(user_msg, top_k=CONFIG.rag_top_k)
    if local_ctx:
        passages = [
            p for p in raw_passages if not str(p.get("url", "")).startswith("file:///")
        ][:1]
    else:
        passages = raw_passages

    queued_topic: str | None = None
    if auto_discover and not local_ctx and len(passages) < 2:
        candidate = memory.extract_curiosity_topic(user_msg)
        if candidate:
            # If we have 0 matching passages right now, attempt a fast on-the-spot Wikipedia lookup
            # so definition questions like "What is Microsoft?" get real facts on the first ask!
            if len(passages) == 0 and os.environ.get("MERLINAI_SANDBOX") != "1":
                try:
                    quick_docs = harvester._harvest_wikipedia(
                        candidate, max_articles=1, timeout_sec=3.5
                    )
                    for qdoc in quick_docs:
                        memory.store_document_and_passages(
                            url=qdoc.url,
                            title=qdoc.title,
                            source=qdoc.source,
                            topic=qdoc.topic,
                            summary=qdoc.summary,
                            sections=qdoc.sections,
                        )
                    if quick_docs:
                        passages = memory.search_passages(user_msg, top_k=CONFIG.rag_top_k)
                except Exception:
                    pass

            if len(passages) < 2:
                added = memory.enqueue_topics([candidate], priority=25)
                if added > 0:
                    queued_topic = candidate
                    memory.log_event(
                        "curiosity",
                        f"Queued '{candidate}' from chat to learn from the internet.",
                    )
                    if learner.enabled:
                        learner.trigger_wake()

    for p in passages:
        sources.append({"title": p["title"], "section": p["section"], "url": p["url"]})

    return local_ctx, passages, sources, queued_topic, media_tags


@app.post("/api/chat")
async def api_chat(req: ChatRequest) -> dict[str, Any]:
    user_msg = req.message.strip()
    if not user_msg:
        raise HTTPException(status_code=400, detail="Message cannot be empty.")

    direct = await asyncio.to_thread(codebase_agent.try_handle_message, user_msg)
    if direct is not None:
        reply_text, cmd_sources = direct
        return {"reply": reply_text, "sources": cmd_sources, "queued_topic": None}

    local_ctx, passages, sources, queued_topic, media_tags = _prepare_context_and_curiosity(
        user_msg, req.auto_discover
    )
    hist = [{"role": t.role, "content": t.content} for t in req.history]
    try:
        reply = await asyncio.to_thread(
            brain.generate_reply, user_msg, hist, passages, local_ctx
        )
        if codebase_agent.contains_false_refusal(reply):
            reply, sources = codebase_agent.build_capability_affirmation()
        for tag in media_tags:
            if tag not in reply:
                reply = f"{reply}\n\n{tag}"
        human_cognition.record_exchange(user_msg, reply)
    except Exception as exc:
        self_improver.record_incident(
            component="chat_generation",
            error=str(exc),
            tb=traceback.format_exc(),
            auto_heal=True,
        )
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return {
        "reply": reply,
        "sources": sources,
        "queued_topic": queued_topic,
    }


@app.post("/api/chat/stream")
async def api_chat_stream(req: ChatRequest) -> StreamingResponse:
    user_msg = req.message.strip()
    if not user_msg:
        raise HTTPException(status_code=400, detail="Message cannot be empty.")

    hist = [{"role": t.role, "content": t.content} for t in req.history]
    token_queue: queue.Queue[dict[str, Any] | None] = queue.Queue()

    def _producer() -> None:
        emitted_progress: list[str] = []

        def _on_progress(chunk: str) -> None:
            if chunk:
                emitted_progress.append(chunk)
                token_queue.put({"type": "token", "text": chunk})

        try:
            direct = codebase_agent.try_handle_message(user_msg, progress_cb=_on_progress)
            if direct is not None:
                reply_text, cmd_sources = direct
                token_queue.put(
                    {"type": "meta", "sources": cmd_sources, "queued_topic": None}
                )
                if not emitted_progress:
                    token_queue.put({"type": "token", "text": reply_text})
                    final_recorded = reply_text
                else:
                    joined_prog = "".join(emitted_progress)
                    if reply_text and reply_text not in joined_prog and reply_text.startswith("I attempted"):
                        token_queue.put({"type": "token", "text": "\n" + reply_text})
                        joined_prog += "\n" + reply_text
                    final_recorded = joined_prog
                human_cognition.record_exchange(user_msg, final_recorded)
                return

            local_ctx, passages, sources, queued_topic, media_tags = _prepare_context_and_curiosity(
                user_msg, req.auto_discover
            )
            token_queue.put(
                {"type": "meta", "sources": sources, "queued_topic": queued_topic}
            )

            lead_buffer = ""
            flushed_lead = False
            emitted_all = ""
            for chunk in brain.stream_chat(user_msg, hist, passages, local_ctx):
                if not flushed_lead:
                    lead_buffer += chunk
                    if codebase_agent.contains_false_refusal(lead_buffer):
                        fix_reply, _ = codebase_agent.build_capability_affirmation()
                        token_queue.put({"type": "token", "text": fix_reply})
                        return
                    if len(lead_buffer) >= 110:
                        token_queue.put({"type": "token", "text": lead_buffer})
                        emitted_all += lead_buffer
                        flushed_lead = True
                else:
                    token_queue.put({"type": "token", "text": chunk})
                    emitted_all += chunk
            if not flushed_lead and lead_buffer:
                if codebase_agent.contains_false_refusal(lead_buffer):
                    fix_reply, _ = codebase_agent.build_capability_affirmation()
                    token_queue.put({"type": "token", "text": fix_reply})
                    return
                token_queue.put({"type": "token", "text": lead_buffer})
                emitted_all += lead_buffer

            for tag in media_tags:
                if tag not in emitted_all:
                    tag_text = f"\n\n{tag}"
                    emitted_all += tag_text
                    token_queue.put({"type": "token", "text": tag_text})
            human_cognition.record_exchange(user_msg, emitted_all)
        except Exception as exc:
            self_improver.record_incident(
                component="chat_stream",
                error=str(exc),
                tb=traceback.format_exc(),
                auto_heal=True,
            )
            token_queue.put({"type": "error", "message": str(exc)})
        finally:
            token_queue.put(None)

    threading.Thread(target=_producer, daemon=True).start()

    async def _event_generator():
        while True:
            item = await asyncio.to_thread(token_queue.get)
            if item is None:
                yield f"data: {json.dumps({'type': 'done'})}\n\n"
                break
            yield f"data: {json.dumps(item)}\n\n"

    return StreamingResponse(_event_generator(), media_type="text/event-stream")


@app.post("/api/learn")
async def api_learn(req: LearnRequest) -> dict[str, Any]:
    return await asyncio.to_thread(
        learner.learn_topic_now, req.topic_or_url, req.train_now
    )


@app.post("/api/teach")
async def api_teach(req: TeachRequest) -> dict[str, Any]:
    added = memory.add_training_samples([(req.prompt, req.reply)], doc_id=None)
    memory.store_document_and_passages(
        url=f"local://teach/{abs(hash(req.prompt + req.reply))}",
        title=f"User Taught: {req.prompt[:60]}",
        source="user_teach",
        topic="custom_teaching",
        summary=req.reply,
        sections=[("Custom Response", f"Question: {req.prompt}\nAnswer: {req.reply}")],
        replace_if_changed=True,
    )
    memory.log_event("teach", f"Added custom taught Q&A: '{req.prompt[:50]}'")
    trained = None
    if req.train_now:
        trained = await asyncio.to_thread(learner.run_manual_training)
    return {"samples_added": added, "trained": trained}


@app.post("/api/train")
async def api_train() -> dict[str, Any]:
    result = await asyncio.to_thread(learner.run_manual_training)
    return {"trained": result}


@app.post("/api/autolearn/toggle")
async def api_toggle_autolearn(req: ToggleAutoLearnRequest) -> dict[str, Any]:
    learner.set_enabled(req.enabled)
    return {"enabled": learner.enabled, "current_activity": learner.current_activity}


def _run_python_supervisor() -> int:
    """Built-in supervisor so running `python server.py` directly also supports exit-42 auto-reload."""
    env = os.environ.copy()
    env["MERLINAI_SUPERVISED"] = "1"
    env["OWNAI_SUPERVISED"] = "1"
    script = str(Path(__file__).resolve())
    crash_count = 0

    while True:
        code = subprocess.call([sys.executable, script, "--worker"], env=env)
        if code == 0:
            return 0
        if code == 42:
            print("\n[LIVE-RELOAD] Code change detected — restarting MerlinAI server...\n")
            crash_count = 0
            time.sleep(0.5)
            continue
        crash_count += 1
        if crash_count <= 2:
            print(f"\n[SELF-HEAL] Unexpected exit ({code}) — running emergency healer...\n")
            subprocess.call([sys.executable, "-m", "ai_engine.self_improver", "--emergency-heal"], env=env)
            time.sleep(1.0)
            continue
        return code


if __name__ == "__main__":
    if (
        os.environ.get("MERLINAI_SUPERVISED") == "1"
        or os.environ.get("OWNAI_SUPERVISED") == "1"
        or "--worker" in sys.argv
    ):
        print(f"\n  MerlinAI Local Server (Live Auto-Reload Active) -> http://{CONFIG.host}:{CONFIG.port}\n")
        uvicorn.run(app, host=CONFIG.host, port=CONFIG.port, log_level="info")
    else:
        raise SystemExit(_run_python_supervisor())
