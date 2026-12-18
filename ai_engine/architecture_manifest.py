"""Auto-maintained live architecture manifest generated during full-codebase upgrades."""

from __future__ import annotations

from typing import Any

UPGRADE_GENERATION: int = 1
LAST_UPGRADED_UTC: str = "2026-12-18T22:52:51Z"
LAST_UPGRADE_GOAL: str = "autonomous full-stack audit and multi-layer architecture upgrade"

CODEBASE_METRICS: dict[str, int] = {
    "python_modules": 31,
    "python_lines": 10021,
    "classes": 34,
    "functions": 266,
    "frontend_files": 4,
    "frontend_lines": 2613,
    "api_endpoints": 26,
}

API_ROUTES: list[str] = [
    "GET /",
    "GET /api/status",
    "GET /api/control-plane",
    "GET /api/control-plane/tasks",
    "POST /api/control-plane/tasks",
    "POST /api/tasks/execute",
    "GET /api/analysis",
    "POST /api/analysis",
    "POST /api/analysis/analyze",
    "POST /api/control-plane/workers",
    "GET /api/local",
    "POST /api/local/dirs",
    "POST /api/local/scan",
    "POST /api/self/heal",
    "POST /api/self/upgrade",
    "POST /api/chat/clear",
    "GET /api/self/file",
    "POST /api/self/patch",
    "POST /api/self/rollback",
    "POST /api/self/restart",
    "POST /api/chat",
    "POST /api/chat/stream",
    "POST /api/learn",
    "POST /api/teach",
    "POST /api/train",
    "POST /api/autolearn/toggle"
]

ACTIVE_SKILLS: list[str] = ["math_and_clock", "codebase_architect", "webcam_vision"]

MODULES_INDEX: dict[str, dict[str, Any]] = {
    "ai_engine/__init__.py": {
        "lines": 4,
        "classes": [],
        "functions": 0
    },
    "ai_engine/analysis_journal.py": {
        "lines": 122,
        "classes": [
            "AnalysisJournal"
        ],
        "functions": 6
    },
    "ai_engine/auto_learner.py": {
        "lines": 508,
        "classes": [
            "AutoInternetLearner"
        ],
        "functions": 12
    },
    "ai_engine/brain.py": {
        "lines": 596,
        "classes": [
            "LocalAIBrain"
        ],
        "functions": 15
    },
    "ai_engine/codebase_agent.py": {
        "lines": 723,
        "classes": [
            "CodebaseAgent"
        ],
        "functions": 17
    },
    "ai_engine/config.py": {
        "lines": 84,
        "classes": [
            "AIConfig"
        ],
        "functions": 1
    },
    "ai_engine/control_plane.py": {
        "lines": 252,
        "classes": [
            "ControlPlane"
        ],
        "functions": 13
    },
    "ai_engine/dataset_builder.py": {
        "lines": 108,
        "classes": [],
        "functions": 3
    },
    "ai_engine/decision_playground.py": {
        "lines": 93,
        "classes": [
            "DecisionPlayground"
        ],
        "functions": 3
    },
    "ai_engine/gated_rewriter.py": {
        "lines": 242,
        "classes": [
            "PatchError",
            "GateFailure",
            "GatedRewriter"
        ],
        "functions": 7
    },
    "ai_engine/human_cognition.py": {
        "lines": 148,
        "classes": [
            "HumanStyleCognition"
        ],
        "functions": 10
    },
    "ai_engine/live_reloader.py": {
        "lines": 308,
        "classes": [
            "LiveCodeWatcher"
        ],
        "functions": 15
    },
    "ai_engine/local_files.py": {
        "lines": 390,
        "classes": [
            "LocalFileEntry",
            "LocalDirectoryManager"
        ],
        "functions": 12
    },
    "ai_engine/memory.py": {
        "lines": 655,
        "classes": [
            "KnowledgeMemory"
        ],
        "functions": 22
    },
    "ai_engine/ollama_brain.py": {
        "lines": 343,
        "classes": [
            "OllamaBrain"
        ],
        "functions": 19
    },
    "ai_engine/self_improver.py": {
        "lines": 1244,
        "classes": [
            "SelfImproverEngine"
        ],
        "functions": 28
    },
    "ai_engine/skills/__init__.py": {
        "lines": 1,
        "classes": [],
        "functions": 0
    },
    "ai_engine/skills/builtin_tools.py": {
        "lines": 127,
        "classes": [],
        "functions": 3
    },
    "ai_engine/skills/skill_codebase_architect.py": {
        "lines": 55,
        "classes": [],
        "functions": 1
    },
    "ai_engine/skills/skill_webcam_vision.py": {
        "lines": 86,
        "classes": [],
        "functions": 1
    },
    "ai_engine/task_executor.py": {
        "lines": 1525,
        "classes": [
            "TaskExecutor",
            "HumanCorruptCheck"
        ],
        "functions": 20
    },
    "ai_engine/ui_designer.py": {
        "lines": 415,
        "classes": [
            "UIDesigner"
        ],
        "functions": 8
    },
    "ai_engine/web_harvester.py": {
        "lines": 476,
        "classes": [
            "HarvestedDocument",
            "WebHarvester"
        ],
        "functions": 11
    },
    "server.py": {
        "lines": 778,
        "classes": [
            "ChatTurn",
            "ChatRequest",
            "LearnRequest",
            "LocalDirRequest",
            "LocalScanRequest",
            "TeachRequest",
            "ToggleAutoLearnRequest",
            "SelfUpgradeRequest",
            "SelfPatchRequest",
            "RollbackRequest",
            "TaskExecuteRequest",
            "ControlPlaneTaskRequest"
        ],
        "functions": 30
    },
    "static/app.js": {
        "lines": 927,
        "classes": [],
        "functions": 0
    },
    "static/index.html": {
        "lines": 284,
        "classes": [],
        "functions": 0
    },
    "static/merlin_theme.css": {
        "lines": 491,
        "classes": [],
        "functions": 0
    },
    "static/styles.css": {
        "lines": 911,
        "classes": [],
        "functions": 0
    },
    "tests/gate_smoke.py": {
        "lines": 52,
        "classes": [],
        "functions": 1
    },
    "tests/verify_codebase_agent.py": {
        "lines": 72,
        "classes": [],
        "functions": 1
    },
    "tests/verify_e2e.py": {
        "lines": 78,
        "classes": [],
        "functions": 1
    },
    "tests/verify_live_reload.py": {
        "lines": 100,
        "classes": [],
        "functions": 2
    },
    "tests/verify_self_heal_upgrade.py": {
        "lines": 136,
        "classes": [],
        "functions": 1
    },
    "tests/verify_task_and_full_upgrade.py": {
        "lines": 231,
        "classes": [],
        "functions": 2
    },
    "tests/verify_webcam_and_imports.py": {
        "lines": 69,
        "classes": [],
        "functions": 1
    }
}


def get_architecture_snapshot() -> dict[str, Any]:
    """Return structured metadata describing MerlinAI's current multi-layer codebase."""
    return {
        "generation": UPGRADE_GENERATION,
        "last_upgraded_utc": LAST_UPGRADED_UTC,
        "last_goal": LAST_UPGRADE_GOAL,
        "metrics": dict(CODEBASE_METRICS),
        "api_routes": list(API_ROUTES),
        "active_skills": list(ACTIVE_SKILLS),
        "modules": dict(MODULES_INDEX),
    }
