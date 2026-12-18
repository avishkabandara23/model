"""Safety gate executed inside a throw-away sandbox copy before any self-rewrite is accepted."""

from __future__ import annotations

import os
import py_compile
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

SKIP = {".venv", ".tools", "venv", "env", "__pycache__", "data", "models", ".git", "logs", "node_modules"}


def main() -> None:
    print("gate 1: compile every Python file")
    for dirpath, dirnames, filenames in os.walk(ROOT):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP)
        for fname in sorted(filenames):
            if fname.endswith(".py"):
                py_compile.compile(str(Path(dirpath) / fname), doraise=True)

    print("gate 2: import server and boot the app")
    from fastapi.testclient import TestClient

    from server import app, code_watcher, codebase_agent, learner

    learner.set_enabled(False)
    code_watcher.stop()

    with TestClient(app) as client:
        code_watcher.stop()
        assert client.get("/").status_code == 200, "index page failed"
        status = client.get("/api/status")
        assert status.status_code == 200, "/api/status failed"
        body = status.json()
        for key in ("hardware", "learner", "knowledge", "self_improver"):
            assert key in body, f"/api/status missing {key}"

        print("gate 3: self-heal diagnostics")
        heal = client.post("/api/self/heal")
        assert heal.status_code == 200 and heal.json()["healthy"] is True, "self-heal reported unhealthy"

    print("gate 4: normal questions must not be hijacked by the code agent")
    assert codebase_agent.try_handle_message("Explain what a prime number is") is None

    print("GATE PASSED")


if __name__ == "__main__":
    main()
