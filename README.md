# MerlinAI — Local Self-Learning & Self-Healing GPU AI
## Automatic live code review

Core backend file changes trigger a bounded automatic review and the existing verified
hot-loaded skill upgrade pipeline. This is enabled by default:

```powershell
$env:MERLINAI_AUTO_UPGRADE="1"
$env:MERLINAI_AUTO_UPGRADE_COOLDOWN_SEC="30"
```

Set `MERLINAI_AUTO_UPGRADE=0` to disable it. Automatic reviews may create only
hot-loaded skills; protected immune-system files are not rewritten automatically. — Local Self-Learning & Self-Healing GPU AI

## Autonomous skill creation

While internet learning is enabled, MerlinAI can propose, synthesize, verify, and
hot-load its own useful skills. By default, this runs after every 5 successfully
learned topics:

```powershell
$env:MERLINAI_AUTO_SKILLS="1"
$env:MERLINAI_AUTO_SKILL_INTERVAL="5"
```

Set `MERLINAI_AUTO_SKILLS=0` to disable autonomous skill creation. Skills still pass
the existing syntax, safety, backup, and hot-load verification pipeline. — Local Self-Learning & Self-Healing GPU AI

## Gated autonomous architecture upgrades

While internet learning is enabled, MerlinAI can make conservative gated upgrades to
selected core architecture components after a configurable number of learned topics.
Candidates include the live reloader, memory, learner, neural brain, and server.
Each proposal uses the sandboxed gate pipeline, backup/rollback support, AST and
safety checks, and `tests/gate_smoke.py`.

```powershell
$env:MERLINAI_AUTO_ARCHITECTURE="1"
$env:MERLINAI_AUTO_ARCHITECTURE_INTERVAL="20"
```

Set `MERLINAI_AUTO_ARCHITECTURE=0` to disable architecture upgrades. Protected
immune-system files are never selected for autonomous rewrites. — Local Self-Learning & Self-Healing GPU AI

## Worker control plane

The control plane supervises a bounded in-process worker pool and receives
architecture-review work from the learner. It creates workers according to
`MERLINAI_CONTROL_WORKERS` (default `2`, maximum `8`) and executes architecture
tasks only through the gated rewriter and application smoke gate.

- Status: `GET /api/control-plane`
- Task registry: `GET /api/control-plane/tasks`
- Add workers up to the configured maximum: `POST /api/control-plane/workers?count=1` — Local Self-Learning & Self-Healing GPU AI

A **100% private, self-hosted conversational AI** engineered for an **NVIDIA GeForce GTX 1650 (4 GB VRAM)** laptop server — with **zero Gemini, ChatGPT, or cloud AI APIs**.

MerlinAI runs its own neural network weights locally on your GPU, **automatically learns and fine-tunes itself from the internet**, and **inspects, self-heals, and self-upgrades its own codebase live**.

---

## How It Works

1. **Self-Healing Watchdog & Autonomous Code Self-Upgrader (`ai_engine/self_improver.py` + `ai_engine/skills/`)**  
   - **5-Subsystem Self-Healing:** Automatically audits and repairs Python AST syntax across its own codebase, SQLite + FTS5 index integrity, GPU VRAM fragmentation & `NaN` LoRA weight corruption (restoring healthy LoRA checkpoints automatically), and dynamic skills health.
   - **3-Gate Transactional Code Patcher:** Every self-upgrade or codebase edit creates a timestamped snapshot in `data/code_backups/`, verifies Python AST + safety policies, runs an isolated subprocess compile/smoke execution test, and **automatically rolls back** if anything fails.
   - **Autonomous GPU Skill Synthesis:** Ask `/upgrade <goal>` in chat (or use the **Self-Heal & Code Upgrade** studio panel) and your local GPU model writes, verifies, auto-fixes, and hot-loads a new Python module into `ai_engine/skills/` with 1-click rollback and unified diff history.
   - **Supervisor Auto-Recovery (`start.bat`):** Supports zero-downtime hot-restarts (exit code `42`) and automatic emergency `--emergency-heal` recovery on unexpected exits.

2. **Direct Local Directory & File Access (`ai_engine/local_files.py`)**  
   Reads, lists, and indexes your local workspace (`C:/Users/avish/Documents/GitHub/model`) plus any additional local folders you grant access to in the dashboard, giving your AI real-time disk awareness and local-codebase training pairs.

2. **Polite Internet Harvester (`ai_engine/web_harvester.py`)**  
   Continuously reads clean educational knowledge from open web sources (Wikipedia API, DuckDuckGo Instant summaries, ArXiv research abstracts, Hacker News open article search, and direct `robots.txt`-compliant web URLs) while automatically discovering related topics to explore next.

3. **Dual-Stage Brain Memory (`ai_engine/memory.py` + `ai_engine/dataset_builder.py`)**  
   - **Instant Knowledge Memory:** Indexes harvested passages into a local SQLite **FTS5 BM25** database (`data/knowledge.db`) for millisecond fact recall during conversations.
   - **Conversational Dataset Synthesis:** Converts learned articles into natural Question & Answer pairs buffered with experience replay to prevent catastrophic forgetting.

4. **Continual GPU Neural Training (`ai_engine/brain.py` + `ai_engine/auto_learner.py`)**  
   - Runs a local `Qwen/Qwen2.5-0.5B-Instruct` base neural network (`models/base_model/`) in `float16` (~1.0 GB VRAM) paired with a persistent **LoRA neural adapter** (`data/lora_adapter/`).
   - Automatically runs **PyTorch CUDA backpropagation** on your **GTX 1650** in the background while sharing the 4 GB GPU safely with live streaming chat.

5. **Local Server & Live Training Studio (`server.py` + `static/`)**  
   - Web chat interface with streaming replies and source badges showing both local files read and internet pages learned.
   - Live GPU VRAM meter, Local Directory Access manager, LoRA training loss sparkline, topic queue, **Feed Topic/URL/Local Folder** input, and **Teach Custom Q&A** controls.

---

## Quick Start (Windows)

Double-click **`start.bat`**, or run in PowerShell:

```powershell
.\.venv\Scripts\python.exe server.py
```

Then open **http://127.0.0.1:8000** in your browser.

---

## Project Structure

- `server.py` — FastAPI server (streaming chat SSE, `/api/self/*`, `/api/local`, `/api/learn`, `/api/teach`, `/api/train`, `/api/status`)
- `ai_engine/live_reloader.py` — 3-tier automatic code watcher (instant browser UI refresh, in-memory skill hot-reload, and AST-verified backend auto-restart)
- `ai_engine/self_improver.py` — Self-healing watchdog, transactional code patcher, backup vault, and GPU skill upgrader
- `ai_engine/skills/` — Hot-reloadable Python skills written and upgraded by MerlinAI
- `ai_engine/local_files.py` — Safe local directory reader, workspace scanner, and local file Q&A builder
- `ai_engine/config.py` — VRAM-tuned hyperparameters, paths, and seed topics
- `ai_engine/brain.py` — PyTorch CUDA conversational inference + continual LoRA GPU trainer
- `ai_engine/web_harvester.py` — Autonomous multi-source internet crawler
- `ai_engine/dataset_builder.py` — Conversational training pair synthesizer
- `ai_engine/memory.py` — SQLite + FTS5 BM25 knowledge store & replay buffer
- `ai_engine/auto_learner.py` — Background internet-learning and GPU-training loop
- `static/` — Offline-ready dark-mode chat UI & live GPU studio
- `start.bat` — One-click Windows server launcher
