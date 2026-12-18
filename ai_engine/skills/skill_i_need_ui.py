import re

SKILL_NAME = "i_need_ui"
SKILL_DESCRIPTION = "Updates the interface with new features"
TRIGGERS = ["need", "upgrade", "the"]

def run(user_message: str) -> str | None:
    low = user_message.lower()
    if not any(t in low for t in TRIGGERS):
        return None
    # Example logic to update the interface
    updated_interface = {
        "new feature": "Added new feature",
        "updated interface": "Interface has been updated with new features."
    }
    return updated_interface.get("updated interface")
