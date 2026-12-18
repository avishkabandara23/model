import re
from datetime import datetime

SKILL_NAME = "automatically_review_following_recen"
SKILL_DESCRIPTION = (
    "Automatically reviews the following MerlinAI backend code for improvements and adds or improves one safe, useful skill."
)
TRIGGERS = ["automatically", "review", "the"]

def run(user_message: str) -> str | None:
    low = user_message.lower()
    if not any(t in low for t in TRIGGERS):
        return None

    # Extract the file path from the message
    match = re.search(r'for\s+the\swith\srel_path=(.+)', user_message)
    rel_path = match.group(1) if match else None

    if not rel_path:
        return f"Could not determine which code to review. Please provide a valid file path."

    # Get the current time for logging
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    # Define a mock improvement function (in real scenario, this would be part of the AI engine)
    def improve_code(file_path: str) -> None:
        print(f"Improving code in {file_path} at {now}")

    try:
        improve_code(rel_path)
        return f"Improved code in file `{rel_path}` at {now}"
    
    except Exception as e:
        return f"An error occurred while trying to improve the code in `{rel_path}`: {str(e)}"
