import re
import secrets

SKILL_NAME = "choose_and_one_useful"
SKILL_DESCRIPTION = "Chooses a random topic from a list of computer science topics"
TRIGGERS = ["choose", "and", "one"]

def run(user_message: str) -> str | None:
    low = user_message.lower()
    if not any(t in low for t in TRIGGERS):
        return None
    topics = [
        "computer architecture",
        "data structures and algorithms",
        "programming languages",
        "web development",
        "machine learning",
        "artificial intelligence",
        "networking",
        "cybersecurity",
        "database management",
        "software engineering"
    ]
    chosen_topic = secrets.choice(topics)
    return f"Chosen topic: {chosen_topic}"
