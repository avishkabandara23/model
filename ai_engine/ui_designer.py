"""MerlinAI UI Designer: turns plain-English UI requests into real, reversible edits to the interface.

All changes are written to `static/merlin_theme.css` (loaded after `styles.css`) as named blocks,
so every change is visible, cumulative, verified, backed up, and undoable.
"""

from __future__ import annotations

import re
from pathlib import Path

from .config import ROOT_DIR

THEME_REL_PATH = "static/merlin_theme.css"
THEME_HEADER = (
    "/* MerlinAI managed UI theme — written by MerlinAI's UI designer.\n"
    "   Say \"reset the UI\" in chat to restore the default design. */\n"
)

UI_NOUN_RE = re.compile(
    r"\b(?:ui|u\.i\.|interface|design|theme|layout|appearance|look|looks|style|styling|"
    r"sidebar|side\s*panel|bubbles?|font|fonts|text\s+size|dark\s+mode|light\s+mode|"
    r"colou?rs?|background|front\s*-?\s*end|dashboard|page|corners?|chat\s+window|animations?)\b"
)
UI_ACTION_RE = re.compile(
    r"\b(?:upgrade|improve|change|make|set|update|modify|redesign|refresh|edit|give|switch|turn|"
    r"use|add|need|want|hide|show|move|reset|restore|increase|decrease|enlarge|shrink|bigger|"
    r"larger|smaller|wider|narrower|polish|beautify|modernize|modernise|fix|apply|put|go)\b"
)

NAMED_COLORS: dict[str, str] = {
    "emerald": "#10b981",
    "green": "#16a34a",
    "teal": "#0d9488",
    "cyan": "#0891b2",
    "sky": "#0ea5e9",
    "blue": "#2563eb",
    "navy": "#1e3a8a",
    "indigo": "#4f46e5",
    "purple": "#7c3aed",
    "violet": "#8b5cf6",
    "pink": "#db2777",
    "rose": "#e11d48",
    "red": "#dc2626",
    "orange": "#ea580c",
    "amber": "#d97706",
    "gold": "#ca8a04",
    "yellow": "#eab308",
    "gray": "#4b5563",
    "grey": "#4b5563",
    "slate": "#334155",
    "black": "#050608",
    "white": "#ffffff",
}

DEFAULT_VARS: dict[str, str] = {
    "--bg-root": "#0b0e14",
    "--bg-panel": "#111622",
    "--bg-card": "#161d2e",
    "--bg-input": "#0d121d",
    "--border": "#232e47",
    "--text-main": "#e6edf7",
    "--text-muted": "#8b9bb8",
    "--primary": "#4f8cff",
    "--accent": "#10b981",
    "--user-bubble": "#2563eb",
    "--ai-bubble": "#182136",
}

THEME_PRESETS: dict[str, tuple[str, dict[str, str]]] = {
    "light": (
        "Light theme",
        {
            "--bg-root": "#f4f6fb",
            "--bg-panel": "#ffffff",
            "--bg-card": "#f0f3f9",
            "--bg-input": "#ffffff",
            "--border": "#d6deea",
            "--text-main": "#1c2333",
            "--text-muted": "#5b6780",
            "--primary": "#2563eb",
            "--accent": "#10b981",
            "--user-bubble": "#2563eb",
            "--ai-bubble": "#ffffff",
        },
    ),
    "purple": (
        "Midnight purple theme",
        {
            "--bg-root": "#0d0a1a",
            "--bg-panel": "#140f26",
            "--bg-card": "#1b1533",
            "--bg-input": "#0f0b1f",
            "--border": "#2d2550",
            "--primary": "#8b5cf6",
            "--accent": "#a78bfa",
            "--user-bubble": "#7c3aed",
            "--ai-bubble": "#1d1638",
        },
    ),
    "ocean": (
        "Ocean blue theme",
        {
            "--bg-root": "#06121f",
            "--bg-panel": "#0a1a2c",
            "--bg-card": "#0f2236",
            "--bg-input": "#071524",
            "--border": "#1b3a5a",
            "--primary": "#38bdf8",
            "--accent": "#22d3ee",
            "--user-bubble": "#0284c7",
            "--ai-bubble": "#0f2236",
        },
    ),
    "forest": (
        "Forest green theme",
        {
            "--bg-root": "#07120c",
            "--bg-panel": "#0b1a12",
            "--bg-card": "#10231a",
            "--bg-input": "#08140e",
            "--border": "#1d3b2b",
            "--primary": "#22c55e",
            "--accent": "#4ade80",
            "--user-bubble": "#15803d",
            "--ai-bubble": "#10231a",
        },
    ),
    "sunset": (
        "Sunset orange theme",
        {
            "--bg-root": "#160d0a",
            "--bg-panel": "#1f130e",
            "--bg-card": "#2a1a12",
            "--bg-input": "#140b08",
            "--border": "#4a2b1d",
            "--primary": "#f97316",
            "--accent": "#fb923c",
            "--user-bubble": "#ea580c",
            "--ai-bubble": "#2a1a12",
        },
    ),
}

MODERN_REFRESH_CSS = """.topbar {
  background: linear-gradient(120deg, var(--bg-panel) 0%, color-mix(in srgb, var(--primary) 18%, var(--bg-panel)) 100%);
  box-shadow: 0 6px 24px rgba(0, 0, 0, 0.25);
}
.brand-logo {
  box-shadow: 0 0 18px color-mix(in srgb, var(--primary) 55%, transparent);
}
.msg-row {
  animation: merlinFadeUp 0.28s ease-out both;
}
@keyframes merlinFadeUp {
  from { opacity: 0; transform: translateY(8px); }
  to { opacity: 1; transform: translateY(0); }
}
.msg-bubble {
  border-radius: 18px;
  box-shadow: 0 4px 16px rgba(0, 0, 0, 0.22);
}
.msg-row.user .msg-bubble {
  background: linear-gradient(135deg, var(--user-bubble), color-mix(in srgb, var(--user-bubble) 65%, var(--primary)));
}
.composer-box textarea {
  border-radius: 22px;
  padding: 12px 18px;
}
.composer-box .btn-primary {
  border-radius: 22px;
}
.card {
  border-radius: 14px;
  transition: transform 0.15s ease, box-shadow 0.15s ease;
}
.card:hover {
  transform: translateY(-1px);
  box-shadow: 0 8px 22px rgba(0, 0, 0, 0.28);
}
.chip {
  transition: transform 0.12s ease, border-color 0.15s, background 0.15s;
}
.chip:hover {
  transform: translateY(-1px);
}"""


def has_ui_intent(message: str, require_action: bool = True) -> bool:
    low = message.lower()
    if re.search(
        r"\b(?:bigger|larger|smaller)\s+(?:text|font|letters)\b|\b(?:text|font)\s+(?:bigger|larger|smaller)\b", low
    ):
        return True
    if not UI_NOUN_RE.search(low):
        return False
    return (not require_action) or bool(UI_ACTION_RE.search(low))


class UIDesigner:
    """Parses UI requests and produces the new contents of `static/merlin_theme.css`."""

    def __init__(self, root_dir: Path = ROOT_DIR) -> None:
        self.root_dir = root_dir.resolve()
        self.theme_path = self.root_dir / THEME_REL_PATH

    # ------------------------------------------------------------------
    # Theme file block management
    # ------------------------------------------------------------------
    def _read_blocks(self) -> dict[str, str]:
        if not self.theme_path.exists():
            return {}
        text = self.theme_path.read_text(encoding="utf-8").replace("\r\n", "\n")
        blocks: dict[str, str] = {}
        for m in re.finditer(r"/\* @block:([a-z_]+) \*/\r?\n(.*?)\r?\n/\* @end:\1 \*/", text, flags=re.DOTALL):
            blocks[m.group(1)] = m.group(2).strip()
        return blocks

    @staticmethod
    def _render(blocks: dict[str, str]) -> str:
        parts = [THEME_HEADER]
        for name, css in blocks.items():
            if css.strip():
                parts.append(f"/* @block:{name} */\n{css.strip()}\n/* @end:{name} */\n")
        return "\n".join(parts)

    @staticmethod
    def _parse_vars(css: str) -> dict[str, str]:
        return {m.group(1): m.group(2).strip() for m in re.finditer(r"(--[a-z\-]+)\s*:\s*([^;]+);", css)}

    @staticmethod
    def _vars_css(vars_map: dict[str, str]) -> str:
        if not vars_map:
            return ""
        lines = "\n".join(f"  {k}: {v};" for k, v in vars_map.items())
        return f":root {{\n{lines}\n}}"

    # ------------------------------------------------------------------
    # Request parsing
    # ------------------------------------------------------------------
    @staticmethod
    def _find_color(msg: str) -> tuple[str, str] | None:
        hex_m = re.search(r"(#[0-9a-fA-F]{6}|#[0-9a-fA-F]{3})\b", msg)
        if hex_m:
            return hex_m.group(1), hex_m.group(1)
        low = msg.lower()
        for name, hx in NAMED_COLORS.items():
            if re.search(rf"\b{name}\b", low):
                return hx, f"{name} ({hx})"
        return None

    def plan_changes(self, message: str) -> tuple[str | None, list[str]]:
        """Return (new_theme_css or None if nothing to do, list of human-readable change notes)."""
        low = message.lower()
        blocks = self._read_blocks()
        notes: list[str] = []

        # 0. Reset everything
        if re.search(r"\b(?:reset|restore|default|original|revert)\b", low) and re.search(
            r"\b(?:ui|interface|design|theme|look|style|layout|appearance)\b", low
        ):
            return self._render({}), ["Restored the original default MerlinAI design"]

        color_vars = self._parse_vars(blocks.get("colors", ""))

        # 1. Theme presets
        preset_key: str | None = None
        if re.search(r"\b(?:theme|mode|scheme|palette|colou?rs)\b", low):
            if re.search(r"\b(?:light|white|bright)\b", low):
                preset_key = "light"
            elif re.search(r"\b(?:dark|night|black)\b", low) and not re.search(r"\b(?:purple|blue|ocean|green|forest|orange|sunset)\b", low):
                preset_key = "dark"
            elif re.search(r"\b(?:purple|violet|midnight)\b", low):
                preset_key = "purple"
            elif re.search(r"\b(?:ocean|blue|sea|sky)\b", low):
                preset_key = "ocean"
            elif re.search(r"\b(?:forest|green|matrix|nature)\b", low):
                preset_key = "forest"
            elif re.search(r"\b(?:sunset|orange|warm|fire)\b", low):
                preset_key = "sunset"

        if preset_key == "dark":
            color_vars = {}
            notes.append("Switched to the default dark theme")
        elif preset_key:
            label, pvars = THEME_PRESETS[preset_key]
            color_vars = dict(pvars)
            notes.append(f"Applied the {label}")
        else:
            # 2. Specific element colour change
            color = self._find_color(message)
            if color and re.search(
                r"\b(?:colou?r|bubble|background|bg|button|accent|sidebar|text|border|primary|make|change|set)\b", low
            ):
                hx, label = color
                if re.search(r"\b(?:user|my)\b.*\b(?:bubbles?|messages?)\b|\buser\b", low):
                    var, desc = "--user-bubble", "your chat bubbles"
                elif re.search(r"\b(?:ai|assistant|merlin'?s?|your|reply|replies|bot)\b.*\b(?:bubbles?|messages?)\b", low):
                    var, desc = "--ai-bubble", "MerlinAI's reply bubbles"
                elif re.search(r"\bsidebar|side\s*panel\b", low):
                    var, desc = "--bg-panel", "the sidebar and header"
                elif re.search(r"\b(?:background|bg)\b", low):
                    var, desc = "--bg-root", "the app background"
                elif re.search(r"\b(?:button|buttons|accent)\b", low):
                    var, desc = "--accent", "the accent buttons"
                elif re.search(r"\btext\b", low):
                    var, desc = "--text-main", "the main text"
                elif re.search(r"\bborder", low):
                    var, desc = "--border", "the borders"
                elif re.search(r"\bbubble", low):
                    var, desc = "--user-bubble", "your chat bubbles"
                else:
                    var, desc = "--primary", "the primary highlight colour"
                color_vars[var] = hx
                notes.append(f"Changed {desc} to {label}")

        blocks["colors"] = self._vars_css(color_vars)

        # 3. Font size
        size_m = re.search(r"\b(?:font|text)\s*size\s*(?:to\s*)?(\d{2})\b", low) or re.search(r"\b(\d{2})\s*px\b", low)
        if size_m:
            px = max(11, min(24, int(size_m.group(1))))
            blocks["font_size"] = f".msg-bubble {{ font-size: {px}px; }}\n.composer-box textarea {{ font-size: {max(12, px - 0.5)}px; }}"
            notes.append(f"Set chat text size to {px}px")
        elif re.search(r"\b(?:bigger|larger|increase|enlarge|big)\b.*\b(?:text|font|letters)\b|\b(?:text|font)\b.*\b(?:bigger|larger)\b", low):
            blocks["font_size"] = ".msg-bubble { font-size: 16.5px; line-height: 1.62; }\n.composer-box textarea { font-size: 15.5px; }"
            notes.append("Made chat text larger (16.5px)")
        elif re.search(r"\b(?:smaller|decrease|shrink|tiny|small)\b.*\b(?:text|font|letters)\b|\b(?:text|font)\b.*\bsmaller\b", low):
            blocks["font_size"] = ".msg-bubble { font-size: 13px; }\n.composer-box textarea { font-size: 13px; }"
            notes.append("Made chat text smaller (13px)")

        # 4. Font family
        if re.search(r"\b(?:monospace|mono|code\s+font|terminal\s+font|hacker)\b", low):
            blocks["font_family"] = 'body, textarea, input, button { font-family: Consolas, "Cascadia Code", "Courier New", monospace; }'
            notes.append("Switched to a monospace (terminal-style) font")
        elif re.search(r"(?<!sans-)\bserif\b", low):
            blocks["font_family"] = 'body, textarea, input, button { font-family: Georgia, "Times New Roman", serif; }'
            notes.append("Switched to a serif font")
        elif re.search(r"\b(?:default|normal|sans)\s*(?:-serif\s*)?font\b", low):
            blocks.pop("font_family", None)
            notes.append("Restored the default font")

        # 5. Message width
        if re.search(r"\b(?:wider|full[\s-]*width|wide)\b", low):
            blocks["width"] = ".msg-row { max-width: 94%; }"
            notes.append("Made chat messages wider (94% width)")
        elif re.search(r"\bnarrow(?:er)?\b", low):
            blocks["width"] = ".msg-row { max-width: 64%; }"
            notes.append("Made chat messages narrower (64% width)")

        # 6. Sidebar visibility / position
        if re.search(r"\b(?:hide|remove|close|collapse)\b.*\b(?:sidebar|side\s*panel)\b|\bfocus\s+mode\b", low):
            blocks["sidebar"] = ".app-layout { grid-template-columns: minmax(0, 1fr) !important; }\n.studio-sidebar { display: none !important; }"
            notes.append("Hid the sidebar (focus mode) — say \"show the sidebar\" to bring it back")
        elif re.search(r"\b(?:sidebar|side\s*panel)\b.*\bleft\b|\bleft\b.*\b(?:sidebar|side\s*panel)\b", low):
            blocks["sidebar"] = (
                ".app-layout { grid-template-columns: 390px minmax(0, 1fr); }\n"
                ".studio-sidebar { order: -1; border-right: 1px solid var(--border); }\n"
                ".chat-panel { border-right: none; }"
            )
            notes.append("Moved the sidebar to the left side")
        elif re.search(r"\b(?:show|restore|bring\s+back)\b.*\b(?:sidebar|side\s*panel)\b|\b(?:sidebar|side\s*panel)\b.*\bright\b", low):
            if "sidebar" in blocks:
                blocks.pop("sidebar", None)
                notes.append("Restored the sidebar on the right")

        # 7. Corners
        if re.search(r"\b(?:rounded|round|rounder|curvy)\b", low):
            blocks["corners"] = ".msg-bubble { border-radius: 22px; }\n.card, .welcome-card { border-radius: 18px; }\n.btn, .composer-box textarea { border-radius: 16px; }"
            notes.append("Made corners more rounded")
        elif re.search(r"\b(?:square|sharp|boxy)\b", low):
            blocks["corners"] = ".msg-bubble, .card, .welcome-card, .btn, .composer-box textarea, .chip { border-radius: 3px; }"
            notes.append("Made corners square and sharp")

        # 8. Compact spacing
        if re.search(r"\b(?:compact|dense|tighter)\b|\bless\s+spacing\b", low):
            blocks["compact"] = (
                ".chat-messages { padding: 14px; gap: 9px; }\n.msg-bubble { padding: 8px 12px; }\n"
                ".studio-sidebar { gap: 8px; padding: 10px; }\n.card { padding: 10px; }\n.topbar { padding: 9px 16px; }"
            )
            notes.append("Switched to a compact layout with tighter spacing")
        elif re.search(r"\b(?:spacious|roomy|more\s+spacing|airy)\b", low):
            blocks.pop("compact", None)
            notes.append("Restored the regular spacing")

        # 9. Modern refresh — explicit, or when the request is a vague "upgrade/improve the UI"
        wants_modern = bool(
            re.search(r"\b(?:modern|moderni[sz]e|better|nicer|beautiful|beautify|prettier|pretty|polish|fancy|sleek|cool|redesign|refresh|animat\w*|fade)\b", low)
        )
        if wants_modern or not notes:
            if "modern" not in blocks:
                blocks["modern"] = MODERN_REFRESH_CSS
                notes.append(
                    "Applied a modern refresh: gradient glowing header, fade-in message animation, "
                    "rounded shadowed bubbles, gradient user bubbles, pill-shaped input, and hover effects on cards"
                )
            elif not notes:
                notes.append("The modern refresh is already applied")

        new_css = self._render(blocks)
        current = self.theme_path.read_text(encoding="utf-8").replace("\r\n", "\n") if self.theme_path.exists() else ""
        if new_css.replace("\r\n", "\n") == current:
            return None, notes
        return new_css, notes


UI_CAPABILITIES_HELP = (
    "Here is what I can change in my interface right now (just ask in plain English):\n"
    "- **Themes:** light mode, dark mode, purple / ocean / forest / sunset theme\n"
    "- **Colours:** \"make my chat bubbles pink\", \"change the background to #101820\", \"accent buttons orange\"\n"
    "- **Text:** bigger / smaller text, \"font size 17\", monospace or serif font\n"
    "- **Layout:** wider or narrower messages, hide the sidebar (focus mode), move the sidebar to the left, compact layout\n"
    "- **Style:** rounded or square corners, modern refresh with animations\n"
    "- **Undo:** \"undo your last code change\" or \"reset the UI\""
)
