"""Built-in starter skill: safe math evaluation & local system clock."""

from __future__ import annotations

import ast
import datetime
import operator
import re

SKILL_NAME = "math_and_clock"
SKILL_DESCRIPTION = "Evaluates arithmetic expressions and reports exact local date/time."
TRIGGERS = ["calculate", "compute", "what time", "current time", "today's date", "what date"]

_SAFE_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
}


def _eval_node(node: ast.AST) -> float:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_OPS:
        left = _eval_node(node.left)
        right = _eval_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 100:
            raise ValueError("Exponent too large")
        return float(_SAFE_OPS[type(node.op)](left, right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_OPS:
        return float(_SAFE_OPS[type(node.op)](_eval_node(node.operand)))
    raise ValueError("Unsupported expression")


def run(user_message: str) -> str | None:
    low = user_message.lower()
    if any(k in low for k in ("what time", "current time", "today's date", "what date")):
        now = datetime.datetime.now().astimezone()
        return f"Current local system time: {now.strftime('%Y-%m-%d %H:%M:%S %Z')}"

    # Detect explicit math expression like 245 * 18 or (100 + 50) / 3
    m = re.search(r"([0-9]+(?:\.[0-9]+)?(?:\s*[\+\-\*\/\%]\s*[0-9\(\)\.]+)+)", user_message)
    if m:
        expr = m.group(1).strip()
        try:
            tree = ast.parse(expr, mode="eval")
            val = _eval_node(tree.body)
            formatted = int(val) if val.is_integer() else round(val, 6)
            return f"Verified calculation result: {expr} = {formatted}"
        except Exception:
            return None
    return None
