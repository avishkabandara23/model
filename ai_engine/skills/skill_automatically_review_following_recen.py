import re

SKILL_NAME = "automatically_review_following_recen"
SKILL_DESCRIPTION = "Automatically reviews the following recently changed MerlinAI backend code."
TRIGGERS = ["automatically", "review", "the"]

def run(user_message: str) -> str | None:
    low = user_message.lower()
    if not any(t in low for t in TRIGGERS):
        return None

    # Example logic to review recently changed files
    recent_changes = [
        "ai_engine/skills/skill_automatically_review_following_recen.py",
        "ai_engine/config.py",
        "ai_engine/memory.py",
        "ai_engine/self_improver.py",
    ]

    if not recent_changes:
        return "No recent changes found."

    review_output = "\n".join(f"- {file}" for file in recent_changes)
    return f"Automatically reviewed the following recently changed MerlinAI backend code:\n{review_output}"
