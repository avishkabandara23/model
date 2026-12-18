"""End-to-end verification of natural-language CodebaseAgent (capability Q&A, live code rewrite, upgrade, rollback)."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from fastapi.testclient import TestClient

from server import app, code_watcher, learner


def main() -> None:
    learner.set_enabled(False)
    code_watcher.stop()

    with TestClient(app) as client:
        code_watcher.stop()

        print("=== 1. Exact User Question: 'can you access and re write your own codebase ?' ===")
        r1 = client.post(
            "/api/chat",
            json={"message": "can you access and re write your own codebase ?", "history": []},
        ).json()
        print(r1["reply"][:350], "...\n")
        assert "as an ai language model" not in r1["reply"].lower()
        assert "Yes — I have direct read and verified write access" in r1["reply"]

        print("=== 2. Natural-Language Live CSS Code Rewrite from Chat ===")
        css_file = ROOT / "static" / "styles.css"
        orig_css = css_file.read_text(encoding="utf-8")
        r2 = client.post(
            "/api/chat",
            json={"message": "change user chat bubble color to purple in styles.css", "history": []},
        ).json()
        print(r2["reply"])
        assert "#7c3aed" in css_file.read_text(encoding="utf-8")

        print("\n=== 3. Natural-Language Undo / Rollback from Chat ===")
        r3 = client.post(
            "/api/chat",
            json={"message": "undo your last code change", "history": []},
        ).json()
        print(r3["reply"])
        assert css_file.read_text(encoding="utf-8") == orig_css

        print("\n=== 4. Natural-Language Autonomous Python Codebase Upgrade (No Slash Command) ===")
        r4 = client.post(
            "/api/chat",
            json={
                "message": "rewrite your codebase to check free disk space when asked about disk space",
                "history": [],
            },
        ).json()
        print(r4["reply"])
        assert "ai_engine/skills/skill_" in r4["reply"]

        # Cleanly undo test upgrade via natural language too!
        r5 = client.post(
            "/api/chat",
            json={"message": "rollback your last upgrade", "history": []},
        ).json()
        print("Cleanup rollback:", r5["reply"])

    print("\nALL NATURAL-LANGUAGE CODEBASE AGENT TESTS PASSED!")


if __name__ == "__main__":
    main()
