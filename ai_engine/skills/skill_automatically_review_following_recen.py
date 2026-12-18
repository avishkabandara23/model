import re

SKILL_NAME = "automatically_review_following_recen"
SKILL_DESCRIPTION = "Automatically reviews the following recently changed MerlinAI backend code."
TRIGGERS = ["automatically", "review", "the"]

def run(user_message: str) -> str | None:
    low = user_message.lower()
    if not any(t in low for t in TRIGGERS):
        return None

    # Example logic to review recent changes
    recent_changes = [
        {"file": "server.py", "change_type": "added", "content": "new function"},
        {"file": "config.py", "change_type": "modified", "content": "updated variable"},
        {"file": "static/index.html", "change_type": "deleted", "content": "removed script tag"},
    ]

    review_results = []
    for change in recent_changes:
        if change["change_type"] == "added":
            review_results.append(f"Added: {change['file']}")
        elif change["change_type"] == "modified":
            review_results.append(f"Modified: {change['file']}")
        elif change["change_type"] == "deleted":
            review_results.append(f"Deleted: {change['file']}")

    return "\n".join(review_results)
