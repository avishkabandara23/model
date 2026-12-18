"""Unit & integration verification for 3-tier LiveCodeWatcher and server no-cache live reload."""

from __future__ import annotations

import shutil
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from fastapi.testclient import TestClient

from ai_engine.live_reloader import LiveCodeWatcher
from server import app, learner


def test_watcher_tiers() -> None:
    tmp = Path(tempfile.mkdtemp(prefix="ownai_watcher_test_"))
    try:
        (tmp / "static").mkdir(parents=True)
        (tmp / "ai_engine" / "skills").mkdir(parents=True)

        (tmp / "static" / "styles.css").write_text("body { color: white; }\n", encoding="utf-8")
        (tmp / "ai_engine" / "skills" / "demo_skill.py").write_text(
            "def run(msg):\n    return None\n", encoding="utf-8"
        )
        (tmp / "server.py").write_text("X = 1\n", encoding="utf-8")
        (tmp / "ai_engine" / "config.py").write_text("Y = 2\n", encoding="utf-8")

        watcher = LiveCodeWatcher(root_dir=tmp, backend_debounce_sec=0.05)
        v0 = watcher.frontend_version

        # 1. Unchanged check -> 0 actions
        assert watcher.check_once()["actions"] == []

        # 2. Tier 1: Frontend change -> bumps frontend_version immediately
        (tmp / "static" / "styles.css").write_text("body { color: cyan; }\n", encoding="utf-8")
        r_front = watcher.check_once()
        assert "frontend_reload" in r_front["actions"]
        assert watcher.frontend_version != v0

        # 3. Tier 2: Skill edit with temporary SyntaxError -> holds safely, then reloads when fixed
        (tmp / "ai_engine" / "skills" / "demo_skill.py").write_text(
            "def run(msg:\n", encoding="utf-8"
        )
        r_bad_skill = watcher.check_once()
        assert r_bad_skill["actions"] == []
        assert r_bad_skill["pending_syntax_warning"] is not None

        (tmp / "ai_engine" / "skills" / "demo_skill.py").write_text(
            "def run(msg):\n    return 'ok'\n", encoding="utf-8"
        )
        r_good_skill = watcher.check_once()
        assert "skills_reload" in r_good_skill["actions"]
        assert r_good_skill["pending_syntax_warning"] is None

        # 4. Tier 3: Backend edit with SyntaxError -> pauses restart; valid syntax -> triggers backend_restart
        (tmp / "server.py").write_text("def broken(\n", encoding="utf-8")
        watcher.check_once()
        time.sleep(0.08)
        r_bad_back = watcher.check_once()
        assert "backend_restart" not in r_bad_back["actions"]
        assert r_bad_back["pending_syntax_warning"] is not None

        (tmp / "server.py").write_text("X = 2\n", encoding="utf-8")
        watcher.check_once()
        time.sleep(0.08)
        r_good_back = watcher.check_once()
        assert "backend_restart" in r_good_back["actions"]
        assert r_good_back["pending_syntax_warning"] is None
        print("3-Tier Watcher checks passed!")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_server_headers_and_telemetry() -> None:
    learner.set_enabled(False)
    with TestClient(app) as client:
        idx = client.get("/")
        assert idx.status_code == 200
        assert "no-store" in idx.headers.get("cache-control", "")

        css = client.get("/static/styles.css")
        assert css.status_code == 200
        assert "no-store" in css.headers.get("cache-control", "")

        st = client.get("/api/status").json()
        assert "live_reload" in st
        assert len(st["live_reload"]["boot_id"]) == 12
        assert len(st["live_reload"]["frontend_version"]) == 12
        print("Server live_reload telemetry & no-store headers passed!", st["live_reload"])


if __name__ == "__main__":
    test_watcher_tiers()
    test_server_headers_and_telemetry()
    print("ALL LIVE AUTO-RELOAD VERIFICATIONS PASSED!")
