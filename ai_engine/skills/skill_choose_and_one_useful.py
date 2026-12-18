import re
import math

SKILL_NAME = "choose_and_one_useful"
SKILL_DESCRIPTION = "Chooses and provides a useful information about one of the objects or concepts."
TRIGGERS = ["choose", "and", "one"]

def run(user_message: str) -> str | None:
    low = user_message.lower()
    
    if not any(t in low for t in TRIGGERS):
        return None
    
    # Example useful information - calculating the number of digits in a large integer
    example_number = 2010 * 79 + 179  # 2010 JO179 reference, slightly modified to fit the skill's purpose
    num_digits = int(math.log10(example_number)) + 1
    
    return f"The number {example_number} has {num_digits} digits."
