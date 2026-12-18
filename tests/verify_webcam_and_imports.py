"""Verify webcam/vision self-upgrade, fake-import guard, and open-ended GPU skill synthesis."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from fastapi.testclient import TestClient

from server import app, code_watcher, learner, self_improver


def main() -> None:
    learner.set_enabled(False)
    code_watcher.stop()

    with TestClient(app) as client:
        code_watcher.stop()

        print("=== 1. Fake ai_engine.* Import Blocker ===")
        blocked = False
        try:
            self_improver._precheck_and_heal_skill_code(
                "from ai_engine.schemas import WBCAM_ACCESS_RESPONSES\ndef run(m): return None\n",
                slug="test_fake",
                goal="test",
                trigger_hint=["test"],
            )
        except ImportError as exc:
            blocked = True
            print("Blocked hallucinated import cleanly:", exc)
        assert blocked, "Expected ImportError on fake ai_engine.schemas import"

        print("\n=== 2. User Request: 'upgrade your codebase to access my wbcam' ===")
        r_cam = client.post(
            "/api/chat",
            json={"message": "upgrade your codebase to access my wbcam", "history": []},
        ).json()
        print(r_cam["reply"][:450])
        assert "skill_webcam_vision.py" in r_cam["reply"]
        assert (ROOT / "ai_engine" / "skills" / "skill_webcam_vision.py").exists()

        print("\n=== 3. Open-Ended GPU Skill Synthesis + AST Auto-Healer ===")
        r_open = client.post(
            "/api/chat",
            json={
                "message": "upgrade your codebase to roll a dice number between 1 and 6 when asked to roll dice",
                "history": [],
            },
        ).json()
        print(r_open["reply"][:500])
        assert "ai_engine/skills/skill_" in r_open["reply"]

        # Undo only the temporary dice test skill, leaving webcam_vision installed for the user!
        r_undo = client.post(
            "/api/chat",
            json={"message": "undo your last code change", "history": []},
        ).json()
        print("Undo dice test skill:", r_undo["reply"])
        assert (ROOT / "ai_engine" / "skills" / "skill_webcam_vision.py").exists()

    print("\nALL WEBCAM & IMPORT GUARD TESTS PASSED!")


if __name__ == "__main__":
    main()
