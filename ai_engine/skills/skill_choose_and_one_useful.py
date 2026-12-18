import re
import random

SKILL_NAME = "choose_and_one_useful"
SKILL_DESCRIPTION = "Chooses and returns one useful item from a list of items"
TRIGGERS = ["choose", "and", "one"]

def run(user_message: str) -> str | None:
    low = user_message.lower()
    if not any(t in low for t in TRIGGERS):
        return None

    # Example list of items
    items = ["apple", "banana", "cherry", "date", "elderberry"]

    chosen_item = random.choice(items)
    return f"Chosen item: {chosen_item}"
