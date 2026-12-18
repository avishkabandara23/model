"""Built-in core skill: safe math/scientific expressions, unit conversions, and local system clock."""

from __future__ import annotations

import ast
import datetime
import math
import operator
import re

SKILL_NAME = "math_and_clock"
SKILL_DESCRIPTION = "Evaluates math/scientific expressions, common unit conversions, and local date/time."
TRIGGERS = [
    "what time",
    "current time",
    "today's date",
    "what date",
    "calculate",
    "compute",
    "convert",
    "sqrt",
]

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

_SAFE_FUNCS = {
    "sqrt": math.sqrt,
    "abs": abs,
    "round": round,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "log": math.log,
    "log10": math.log10,
    "ceil": math.ceil,
    "floor": math.floor,
}


def _eval_node(node: ast.AST) -> float:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.Name) and node.id in {"pi", "e"}:
        return float(math.pi if node.id == "pi" else math.e)
    if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_OPS:
        left = _eval_node(node.left)
        right = _eval_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 100:
            raise ValueError("Exponent too large")
        return float(_SAFE_OPS[type(node.op)](left, right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_OPS:
        return float(_SAFE_OPS[type(node.op)](_eval_node(node.operand)))
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in _SAFE_FUNCS
        and len(node.args) == 1
    ):
        return float(_SAFE_FUNCS[node.func.id](_eval_node(node.args[0])))
    raise ValueError("Unsupported expression")


def _try_unit_conversion(text: str) -> str | None:
    low = text.lower()
    m = re.search(
        r"(-?\d+(?:\.\d+)?)\s*(?:°\s*)?(celsius|c|fahrenheit|f|km|kilometers?|miles?|mi|kg|kilograms?|lbs?|pounds?)\s+(?:to|in|into)\s+(?:°\s*)?(celsius|c|fahrenheit|f|km|kilometers?|miles?|mi|kg|kilograms?|lbs?|pounds?)\b",
        low,
    )
    if not m:
        return None
    val = float(m.group(1))
    src, dst = m.group(2), m.group(3)
    if src in ("celsius", "c") and dst in ("fahrenheit", "f"):
        return f"Verified conversion: {val:g} °C = {(val * 9 / 5) + 32:.2f} °F"
    if src in ("fahrenheit", "f") and dst in ("celsius", "c"):
        return f"Verified conversion: {val:g} °F = {(val - 32) * 5 / 9:.2f} °C"
    if src.startswith(("km", "kilometer")) and dst.startswith(("mi", "mile")):
        return f"Verified conversion: {val:g} km = {val * 0.621371:.3f} miles"
    if src.startswith(("mi", "mile")) and dst.startswith(("km", "kilometer")):
        return f"Verified conversion: {val:g} miles = {val * 1.60934:.3f} km"
    if src.startswith(("kg", "kilogram")) and dst.startswith(("lb", "pound")):
        return f"Verified conversion: {val:g} kg = {val * 2.20462:.2f} lbs"
    if src.startswith(("lb", "pound")) and dst.startswith(("kg", "kilogram")):
        return f"Verified conversion: {val:g} lbs = {val / 2.20462:.2f} kg"
    return None


def run(user_message: str) -> str | None:
    low = user_message.lower()
    if any(k in low for k in ("what time", "current time", "today's date", "what date")):
        now = datetime.datetime.now().astimezone()
        return f"Current local system time: {now.strftime('%Y-%m-%d %H:%M:%S %Z')}"

    conv = _try_unit_conversion(user_message)
    if conv is not None:
        return conv

    fn_m = re.search(r"\b((?:sqrt|sin|cos|tan|log10|log|ceil|floor)\s*\([^)]+\))", low)
    if fn_m:
        expr = fn_m.group(1).strip()
        try:
            val = _eval_node(ast.parse(expr, mode="eval").body)
            formatted = int(val) if val.is_integer() else round(val, 6)
            return f"Verified calculation result: {expr} = {formatted}"
        except Exception:
            pass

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
