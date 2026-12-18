"""End-to-end verification of OwnAI Self-Healing Watchdog, Rollback Vault, and GPU Self-Upgrading."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from fastapi.testclient import TestClient

from server import app, learner, self_improver


def main() -> None:
    learner.set_enabled(False)

    with TestClient(app) as client:
        print("=== 1. Test 5-Subsystem Self-Heal Diagnostics ===")
        heal_resp = client.post("/api/self/heal")
        assert heal_resp.status_code == 200
        heal_data = heal_resp.json()
        print("Diagnostics Summary:", heal_data["summary"])
        for c in heal_data["checks"]:
            print(f"  - {c['subsystem']}: healthy={c['healthy']} ({c['detail']})")
        assert heal_data["healthy"] is True

        print("\n=== 2. Test Built-in Hot-Loaded Skill Execution ===")
        skill_out = self_improver.execute_matching_skills("Please calculate 245 * 18")
        print("Skill Output:", skill_out)
        assert any("4410" in out for _, out in skill_out), "Expected verified 245 * 18 = 4410"

        print("\n=== 3. Test Guard Against Broken Syntax & Runtime Crashes ===")
        bad_syntax = client.post(
            "/api/self/patch",
            json={
                "rel_path": "ai_engine/skills/test_temp_skill.py",
                "new_content": "def broken_syntax(:\n    pass\n",
                "reason": "Simulated bad syntax edit",
            },
        )
        assert bad_syntax.status_code == 400
        print("Blocked broken syntax cleanly:", bad_syntax.json()["detail"][:90])

        bad_runtime = client.post(
            "/api/self/patch",
            json={
                "rel_path": "ai_engine/skills/test_temp_skill.py",
                "new_content": "def run(msg):\n    return 1 / 0\n",
                "reason": "Simulated runtime division by zero",
            },
        )
        assert bad_runtime.status_code == 400
        assert not (ROOT / "ai_engine" / "skills" / "test_temp_skill.py").exists()
        print("Blocked & auto-rolled back crashing skill cleanly:", bad_runtime.json()["detail"][:90])

        print("\n=== 4. Test Self-Healing Recovery From Disk Corruption + Rollback ===")
        good_patch = client.post(
            "/api/self/patch",
            json={
                "rel_path": "ai_engine/skills/skill_unit_ping.py",
                "new_content": (
                    'SKILL_NAME = "unit_ping"\n'
                    'SKILL_DESCRIPTION = "Responds to ping check"\n'
                    'TRIGGERS = ["pingtest"]\n\n'
                    "def run(user_message: str):\n"
                    '    return "PONG_OK" if "pingtest" in user_message.lower() else None\n'
                ),
                "reason": "Install unit ping skill",
            },
        )
        assert good_patch.status_code == 200
        up_id = good_patch.json()["upgrade_id"]
        target_skill = ROOT / "ai_engine" / "skills" / "skill_unit_ping.py"
        assert target_skill.exists()

        # Update once more so there is a file backup snapshot, then corrupt on disk!
        good_patch_v2 = client.post(
            "/api/self/patch",
            json={
                "rel_path": "ai_engine/skills/skill_unit_ping.py",
                "new_content": (
                    'SKILL_NAME = "unit_ping"\n'
                    'SKILL_DESCRIPTION = "Responds to ping check v2"\n'
                    'TRIGGERS = ["pingtest"]\n\n'
                    "def run(user_message: str):\n"
                    '    return "PONG_V2_OK" if "pingtest" in user_message.lower() else None\n'
                ),
                "reason": "Upgrade unit ping skill to v2",
            },
        )
        assert good_patch_v2.status_code == 200
        up_id_v2 = good_patch_v2.json()["upgrade_id"]

        # Simulate external disk corruption of skill_unit_ping.py
        target_skill.write_text("CORRUPTED PYTHON FILE @@@ !!!\n", encoding="utf-8")
        heal_after_corrupt = client.post("/api/self/heal").json()
        print("Self-Heal after simulated corruption:", heal_after_corrupt["actions_taken"])
        assert heal_after_corrupt["healthy"] is True
        assert len(heal_after_corrupt["actions_taken"]) >= 1

        # Clean up temporary ping skill via rollback
        client.post("/api/self/rollback", json={"upgrade_id": up_id})
        if target_skill.exists():
            target_skill.unlink()
        self_improver.reload_skills()

        print("\n=== 5. Test Real GTX 1650 GPU Autonomous Skill Self-Upgrade ===")
        old_gen = ROOT / "ai_engine" / "skills" / "skill_generate_random_12_character.py"
        if old_gen.exists():
            old_gen.unlink()
            self_improver.reload_skills()

        up_resp = client.post(
            "/api/self/upgrade",
            json={"goal": "generate a random 12 character password when asked for a password"},
        )
        assert up_resp.status_code == 200, f"GPU self-upgrade failed: {up_resp.text}"
        up_json = up_resp.json()
        print(
            f"GPU Self-Upgrade Created `{up_json['file']}` in {up_json['attempts']} attempt(s)!"
        )
        print("Generated Code:\n" + up_json["code"])
        assert (ROOT / up_json["file"]).exists()

        # Execute the newly self-written skill live!
        live_pw = self_improver.execute_matching_skills("Can you generate a password for me?")
        print("Live execution of newly self-upgraded skill:", live_pw)
        assert len(live_pw) >= 1, "Expected newly self-upgraded password skill to trigger and return a password!"

    print("\nALL SELF-HEALING & SELF-UPGRADING TESTS PASSED!")


if __name__ == "__main__":
    main()
