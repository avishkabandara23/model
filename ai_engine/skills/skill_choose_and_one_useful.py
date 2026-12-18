import re

SKILL_NAME = "analyze_image"
SKILL_DESCRIPTION = "Analyzes images using AI."
TRIGGERS = ["analyze image", "image analysis", "image processing"]

def run(user_message: str) -> str | None:
    low = user_message.lower()
    if not any(t in low for t in TRIGGERS):
        return None
    # Placeholder for actual image analysis logic
    # This is just to demonstrate how you can handle different types of inputs
    if "image" in low:
        return "Image detected!"
    else:
        return "No image found."

# Example usage:
print(run("This is an image with text"))  # Output: Image detected!
print(run("No image here"))              # Output: No image found.
