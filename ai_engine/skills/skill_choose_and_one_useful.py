import re
import secrets

SKILL_NAME = "choose_and_one_useful"
SKILL_DESCRIPTION = "Chooses one useful item from a list of options"
TRIGGERS = ["choose", "and", "one"]

def run(user_message: str) -> str | None:
    low = user_message.lower()
    if not any(t in low for t in TRIGGERS):
        return None

    # Example list of useful items
    useful_items = [
        "a book",
        "a pen",
        "a calculator",
        "a ruler",
        "a notebook",
        "a flashlight",
        "a scarf",
        "a hat",
        "a jacket",
        "a coat"
    ]

    # Choose a random item from the list
    chosen_item = secrets.choice(useful_items)

    return f"Chosen useful item: {chosen_item}"
