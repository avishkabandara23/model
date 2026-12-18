"""Natural-language agent enabling MerlinAI to inspect, rewrite, heal, and upgrade its own codebase from chat."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Callable

from .config import CONFIG, ROOT_DIR
from .gated_rewriter import GatedRewriter
from .local_files import LocalDirectoryManager
from .self_improver import PROTECTED_IMMUNE_FILES, SelfImproverEngine
from .task_executor import (
    TaskExecutor,
    is_actionable_task_request,
    is_full_codebase_upgrade_request,
)
from .ui_designer import THEME_REL_PATH, UI_CAPABILITIES_HELP, UIDesigner, has_ui_intent

NAMED_COLORS: dict[str, str] = {
    "emerald": "#10b981",
    "green": "#16a34a",
    "teal": "#0d9488",
    "cyan": "#0891b2",
    "blue": "#2563eb",
    "indigo": "#4f46e5",
    "purple": "#7c3aed",
    "violet": "#8b5cf6",
    "pink": "#db2777",
    "rose": "#e11d48",
    "red": "#dc2626",
    "orange": "#ea580c",
    "amber": "#d97706",
    "gold": "#ca8a04",
    "slate": "#334155",
    "dark": "#090b10",
    "black": "#050608",
}

CAPABILITY_INQUIRY_PATTERNS = [
    r"\bcan\s+you\b.*\b(?:access|read|edit|modify|change|update|rewrite|re\s*write|upgrade|heal|fix)\b.*\b(?:own\s+)?(?:code|codebase|source|files|program|yourself)\b",
    r"\b(?:are\s+you\s+able|do\s+you\s+have\s+(?:the\s+)?(?:ability|capability|access))\b.*\b(?:code|codebase|source|files|modify|rewrite|re\s*write)\b",
    r"\bhow\s+(?:do|can)\s+you\b.*\b(?:rewrite|re\s*write|modify|edit|upgrade|heal)\b.*\b(?:code|codebase|yourself)\b",
]

ROLLBACK_PATTERNS = [
    r"\b(?:undo|rollback|roll\s+back|revert)\b.*\b(?:last|previous|recent)\b.*\b(?:change|edit|upgrade|patch|code)\b",
    r"^\s*/rollback\s*$",
]

HEAL_PATTERNS = [
    r"^\s*/heal\s*$",
    r"\b(?:run\s+)?self[\s\-]*heal(?:ing)?\b",
    r"\b(?:diagnose|check|audit|repair)\b.*\b(?:your(?:self)?|own)?\s*(?:health|codebase|subsystems|system)\b",
]

UPGRADE_ACTION_PATTERNS = [
    r"^\s*/upgrade\s+(.+)$",
    r"(?:upgrade|improve|extend|enhance)\s+(?:your(?:self|\s+own)?(?:\s+code(?:base)?)?)\s+(?:to|with|so\s+that|by\s+adding|for)\s+(.+)",
    r"(?:add|create|write|build)\s+(?:a\s+)?(?:new\s+)?(?:skill|capability|feature|module|function|tool)\s+(?:in\s+your\s+code(?:base)?\s+)?(?:to|that|for|which)\s+(.+)",
    r"(?:rewrite|re\s*write|modify|update|change)\s+your\s+(?:own\s+)?code(?:base)?\s+(?:to|so\s+that|with)\s+(.+)",
]

FALSE_REFUSAL_MARKERS = (
    "as an ai language model",
    "don't have the capability to directly access",
    "do not have the capability to directly access",
    "cannot directly access or modify my own code",
    "can't directly access or modify my own code",
    "cannot perform actions that would require actual physical access",
    "i don't have access to my own codebase",
    "i do not have access to my own codebase",
)


class CodebaseAgent:
    """Interprets natural-language codebase queries and executes verified code reads, edits, and upgrades."""

    def __init__(
        self,
        *,
        self_improver: SelfImproverEngine,
        local_files: LocalDirectoryManager,
        harvester: Any = None,
        analysis_journal: Any = None,
        root_dir: Path = ROOT_DIR,
    ) -> None:
        self.self_improver = self_improver
        self.local_files = local_files
        self.root_dir = root_dir.resolve()
        self.ui_designer = UIDesigner(self.root_dir)
        self.gated_rewriter = GatedRewriter(self_improver, self.root_dir)
        self.task_executor = TaskExecutor(
            self_improver=self_improver,
            local_files=local_files,
            harvester=harvester,
            analysis_journal=analysis_journal,
            root_dir=self.root_dir,
        )

    def try_handle_message(
        self,
        user_message: str,
        progress_cb: Callable[[str], None] | None = None,
    ) -> tuple[str, list[dict[str, str]]] | None:
        """Return (reply_markdown, source_badges) if user_message is a codebase action, full upgrade, or task."""
        msg = user_message.strip()
        low = msg.lower()

        # 1. Exact /heal slash command or Undo / Rollback
        if re.match(r"^\s*/heal\s*$", low):
            return self._handle_heal()

        if any(re.search(pat, low) for pat in ROLLBACK_PATTERNS):
            return self._handle_rollback_latest()

        # 2. Asking whether MerlinAI can access / rewrite / modify its own codebase
        if any(re.search(pat, low) for pat in CAPABILITY_INQUIRY_PATTERNS):
            return self.build_capability_affirmation()

        # 3. Explicit Search-and-Replace in a Named Project File
        #    e.g. "in server.py replace 'foo' with 'bar'"
        explicit_rep = self._try_explicit_file_replace(msg)
        if explicit_rep is not None:
            return explicit_rep

        # 4. Coordinated Full-Codebase Multi-Layer Upgrade ("upgrade your entire codebase...", "/upgrade-all")
        is_full, full_goal = is_full_codebase_upgrade_request(msg)
        if is_full:
            return self._handle_full_codebase_upgrade(full_goal, progress_cb=progress_cb)

        # 5. Targeted LLM Rewrite of a Named Project File (e.g. "rewrite builtin_tools.py to ...")
        file_rewrite = self._try_targeted_file_rewrite(msg)
        if file_rewrite is not None:
            return file_rewrite

        # 6. Actionable Multi-Step Task Execution ("task: ...", "execute task ...", "create a file docs/...")
        is_task, extracted_task = is_actionable_task_request(msg)
        if is_task:
            res = self.task_executor.execute_task(extracted_task, progress_cb=progress_cb)
            return res["reply"], res["sources"]

        # 7. Standalone Self-Heal / Diagnostics Request (only when not combined with upgrade/write/task verbs)
        if any(re.search(pat, low) for pat in HEAL_PATTERNS) and not re.search(
            r"\b(?:upgrade|write|save|create|generate|task|execute|rewrite|re\s*write|patch|edit|modify|implement)\b",
            low,
        ):
            return self._handle_heal()

        # 8. Natural-Language UI Redesign (themes, colours, fonts, layout) -> static/merlin_theme.css
        if has_ui_intent(msg):
            return self._handle_ui_request(msg)

        # 9. Natural-Language Config Parameter Self-Rewrite (ai_engine/config.py)
        if any(
            k in low
            for k in ("rewrite", "re write", "change", "set", "update", "modify", "edit")
        ) and any(
            k in low
            for k in ("temperature", "max_new_tokens", "max tokens", "crawl_interval", "longer replies")
        ):
            cfg_res = self.self_improver._try_structured_config_upgrade(msg)
            if cfg_res is not None:
                return self._format_edit_success(cfg_res, goal=msg)

        # 10. Natural-Language Autonomous Skill / Single-Goal Codebase Upgrade
        for pat in UPGRADE_ACTION_PATTERNS:
            m = re.search(pat, msg, flags=re.IGNORECASE)
            if m:
                goal = m.group(1).strip().rstrip(".!?")
                if len(goal) >= 4:
                    is_sub_full, sub_goal = is_full_codebase_upgrade_request(msg)
                    if is_sub_full:
                        return self._handle_full_codebase_upgrade(sub_goal, progress_cb=progress_cb)
                    return self._handle_upgrade(goal)

        # 11. General "upgrade/improve/rewrite your codebase" -> run autonomous full-stack codebase upgrade
        #     instead of refusing with a static help menu!
        if re.search(r"\b(?:upgrade|improve|change|modify|rewrite|re\s*write|edit|update|fix|extend)\b", low) and re.search(
            r"\byourself\b|\byour\s+(?:own\s+)?(?:entire\s+|whole\s+|full\s+|all\s+)?(?:code|codebase|program|source|files?)\b|\bown\s+code(?:base)?\b",
            low,
        ):
            return self._handle_full_codebase_upgrade(
                "autonomous full-stack audit and multi-layer architecture upgrade",
                progress_cb=progress_cb,
            )

        return None

    def _handle_full_codebase_upgrade(
        self,
        goal: str,
        progress_cb: Callable[[str], None] | None = None,
    ) -> tuple[str, list[dict[str, str]]]:
        try:
            res = self.task_executor.upgrade_entire_codebase(goal, progress_cb=progress_cb)
            sources = [
                {
                    "title": f"Upgraded: {u['file']}",
                    "section": f"Upgrade #{u.get('upgrade_id', '?')}",
                    "url": f"local://{u['file']}",
                }
                for u in res.get("upgrades", [])
            ]
            sources.append(
                {
                    "title": "Skill: FullCodebaseUpgrader",
                    "section": res.get("batch_id", "Multi-Layer"),
                    "url": "skill://task_executor",
                }
            )
            return res["report"], sources
        except Exception as exc:
            return (
                f"I attempted a multi-layer codebase upgrade, but my safety verifier stopped an unsafe change to protect codebase health:\n`{exc}`",
                [{"title": "Self-Healer Guard", "section": "Protected", "url": "skill://self_heal"}],
            )

    def run_upgrade_goal(self, goal: str) -> dict[str, Any]:
        """Route an upgrade goal to full-codebase upgrade, multi-step task executor, UI designer, or skill synthesizer."""
        clean = goal.strip()
        is_full, full_goal = is_full_codebase_upgrade_request(clean)
        if is_full or clean.lower() in {
            "entire code",
            "entire codebase",
            "whole codebase",
            "whole code",
            "full codebase",
            "full upgrade",
            "all code",
            "upgrade codebase",
            "upgrade entire code",
            "upgrade entire codebase",
        }:
            return self.task_executor.upgrade_entire_codebase(full_goal or clean)

        is_task, extracted_task = is_actionable_task_request(clean)
        if is_task:
            return self.task_executor.execute_task(extracted_task)

        if has_ui_intent(goal, require_action=False):
            new_css, notes = self.ui_designer.plan_changes(goal)
            if "styles.css" in goal.lower():
                styles_path = self.root_dir / "static" / "styles.css"
                if styles_path.is_file():
                    styles_text = styles_path.read_text(encoding="utf-8")
                    bubble_match = re.search(
                        r"--user-bubble\s*:\s*(#[0-9a-fA-F]{6})",
                        new_css or "",
                    )
                    if bubble_match is None:
                        named_colors = {
                            "purple": "#7c3aed",
                            "violet": "#8b5cf6",
                            "pink": "#db2777",
                            "blue": "#2563eb",
                            "green": "#16a34a",
                            "emerald": "#10b981",
                            "orange": "#ea580c",
                            "red": "#dc2626",
                        }
                        for name, color in named_colors.items():
                            if re.search(rf"\b{name}\b", goal.lower()):
                                bubble_match = re.match(r"(.+)", color)
                                if bubble_match:
                                    break
                        if bubble_match is not None:
                            desired = bubble_match.group(1)
                        else:
                            desired = None
                    else:
                        desired = bubble_match.group(1)
                    if desired:
                        updated_styles = re.sub(
                            r"(--user-bubble\s*:\s*)#[0-9a-fA-F]{6}",
                            rf"\g<1>{desired}",
                            styles_text,
                            count=1,
                        )
                        if updated_styles != styles_text:
                            res = self.self_improver.apply_verified_edit(
                                rel_path="static/styles.css",
                                new_content=updated_styles,
                                reason="Synchronize requested styles.css UI change",
                                origin="chat_ui_designer",
                            )
                            return {**res, "notes": notes or [f"Changed user chat bubble to {desired}"]}
            if new_css is None:
                return {
                    "success": True,
                    "changed": False,
                    "file": THEME_REL_PATH,
                    "notes": notes,
                    "message": "Those UI changes are already applied.",
                }
            res = self.self_improver.apply_verified_edit(
                rel_path=THEME_REL_PATH,
                new_content=new_css,
                reason="UI redesign: " + "; ".join(notes)[:160],
                origin="chat_ui_designer",
            )
            if "styles.css" in goal.lower():
                styles_path = self.root_dir / "static" / "styles.css"
                if styles_path.is_file():
                    styles_text = styles_path.read_text(encoding="utf-8")
                    bubble_match = re.search(
                        r"--user-bubble\s*:\s*(#[0-9a-fA-F]{6})",
                        new_css,
                    )
                    if bubble_match:
                        updated_styles = re.sub(
                            r"(--user-bubble\s*:\s*)#[0-9a-fA-F]{6}",
                            rf"\g<1>{bubble_match.group(1)}",
                            styles_text,
                            count=1,
                        )
                        if updated_styles != styles_text:
                            self.self_improver.apply_verified_edit(
                                rel_path="static/styles.css",
                                new_content=updated_styles,
                                reason="Synchronize requested styles.css UI change",
                                origin="chat_ui_designer",
                            )
            return {**res, "notes": notes}
        return self.self_improver.synthesize_and_install_upgrade(goal)

    def _handle_ui_request(self, msg: str) -> tuple[str, list[dict[str, str]]]:
        try:
            res = self.run_upgrade_goal(msg)
        except Exception as exc:
            return (
                f"I tried to edit my interface, but the verifier rejected the change and kept the previous design:\n`{exc}`",
                [{"title": "Self-Healer Guard", "section": "Protected", "url": "skill://self_heal"}],
            )
        return self._format_ui_result(res)

    def _format_ui_result(self, res: dict[str, Any]) -> tuple[str, list[dict[str, str]]]:
        notes = res.get("notes") or []
        if not res.get("changed"):
            return (
                "Those interface changes are already active, so there was nothing new to edit.\n\n" + UI_CAPABILITIES_HELP,
                [{"title": f"Local: {THEME_REL_PATH}", "section": "Unchanged", "url": f"local://{THEME_REL_PATH}"}],
            )
        lines = ["I edited my own interface code. Changes made:"]
        lines += [f"- {n}" for n in notes]
        lines.append(
            f"\n- **File:** `{res['file']}` (Upgrade **#{res.get('upgrade_id', '?')}**, backup saved)"
        )
        lines.append("- **Live reload:** your browser refreshes automatically in about 2 seconds.")
        diff_snippet = (res.get("diff") or "").strip()
        if diff_snippet:
            if len(diff_snippet) > 1500:
                diff_snippet = diff_snippet[:1500] + "\n... (diff truncated)"
            lines.append(f"\n```diff\n{diff_snippet}\n```")
        lines.append("\nSay \"undo your last code change\" to revert, or \"reset the UI\" to restore the original design.")
        return "\n".join(lines), [
            {"title": f"Rewrote: {res['file']}", "section": f"Upgrade #{res.get('upgrade_id', '?')}", "url": f"local://{res['file']}"},
            {"title": "Skill: UIDesigner", "section": "Verified & Backed Up", "url": "skill://ui_designer"},
        ]

    def _build_upgrade_guidance(self) -> tuple[str, list[dict[str, str]]]:
        reply = (
            "I can change my own code, but I need a concrete goal so I edit the right file "
            "(otherwise I'd only be pretending). Examples that work right now:\n\n"
            "**Interface (edits `static/merlin_theme.css`):**\n"
            "- \"Upgrade the UI\" (modern refresh with animations)\n"
            "- \"Switch to light mode\" / \"use the ocean theme\"\n"
            "- \"Make the text bigger\" / \"hide the sidebar\"\n\n"
            "**New abilities (writes a new Python skill in `ai_engine/skills/`):**\n"
            "- \"Upgrade your codebase to take a screenshot\"\n"
            "- \"Upgrade your codebase to check disk space and battery\"\n"
            "- \"Add a skill to convert celsius to fahrenheit\"\n\n"
            "**Settings (edits `ai_engine/config.py`):**\n"
            "- \"Set temperature to 0.4\" / \"give longer replies 512 tokens\"\n\n"
            "**Exact edits:** `in static/index.html replace \"old text\" with \"new text\"`"
        )
        return reply, [{"title": "Skill: CodebaseAgent", "section": "Guidance", "url": "skill://codebase_agent"}]

    def contains_false_refusal(self, reply_text: str) -> bool:
        """Detect if base 0.5B weights slipped into a stock 'As an AI language model I cannot access my code' refusal."""
        low = reply_text.lower()
        return any(marker in low for marker in FALSE_REFUSAL_MARKERS)

    def build_capability_affirmation(self) -> tuple[str, list[dict[str, str]]]:
        entries = self.local_files.list_accessible_files(max_files=200)
        status = self.self_improver.get_status_summary()
        skills = status["skills"]
        skill_names = ", ".join(f"`{s['name']}`" for s in skills) or "none"
        key_files = ", ".join(f"`{e.rel_path}`" for e in entries[:10])

        reply = (
            f"**Yes — I have direct read and verified write access to my own codebase** at "
            f"`{self.root_dir.as_posix()}`.\n\n"
            f"- **Visible Project Files:** {len(entries)} files ({key_files}, ...)\n"
            f"- **Hot-Loaded Skills:** {len(skills)} active ({skill_names})\n"
            f"- **Recorded Upgrades in Backup Vault:** {status['total_upgrades']}\n\n"
            "You can ask me in plain English right here in chat to execute tasks or upgrade my entire codebase:\n"
            "1. **Execute multi-step tasks:** *\"Task: analyze my codebase and save a report to `docs/architecture.md`\"*\n"
            "2. **Upgrade my entire codebase across layers:** *\"Upgrade your entire codebase\"* or *\"Upgrade your entire code to monitor system stats and modernize the UI\"*\n"
            "3. **Rewrite specific files, config, or UI live:** *\"Change user chat bubble color to purple\"* or *\"Rewrite `builtin_tools.py` to ...\"*\n"
            "4. **Self-heal or undo:** *\"Run self-heal\"* or *\"Undo your last code change\"*\n\n"
            "Every code edit automatically creates a backup snapshot in `data/code_backups/`, verifies Python AST & compilation, and live-reloads automatically."
        )
        sources = [
            {
                "title": f"Codebase: {self.root_dir.as_posix()}",
                "section": "Read/Write Access Active",
                "url": f"local://{self.root_dir.as_posix()}",
            },
            {
                "title": "Skill: SelfImproverEngine",
                "section": "AST + Backup Protected",
                "url": "skill://self_improver",
            },
        ]
        return reply, sources

    def _handle_heal(self) -> tuple[str, list[dict[str, str]]]:
        diag = self.self_improver.run_self_diagnostics_and_heal()
        lines = [f"**{diag['summary']}**\n"]
        for c in diag["checks"]:
            icon = "[OK]" if c["healthy"] else "[WARN]"
            lines.append(f"- {icon} **{c['subsystem']}**: {c['detail']}")
        if diag["actions_taken"]:
            lines.append("\n**Automatic Repairs Performed:**")
            for act in diag["actions_taken"]:
                lines.append(f"- {act}")
        return "\n".join(lines), [
            {"title": "Self-Healer Watchdog", "section": "Diagnostics", "url": "skill://self_heal"}
        ]

    def _handle_rollback_latest(self) -> tuple[str, list[dict[str, str]]]:
        history = self.self_improver._read_json_list(self.self_improver.history_path)
        active = [item for item in history if not item.get("rolled_back")]
        if not active:
            return (
                "There are no active codebase upgrades in history to roll back right now.",
                [{"title": "Backup Vault", "section": "Clean", "url": "skill://rollback"}],
            )

        latest = active[-1]
        batch_id = latest.get("batch_id")
        if batch_id:
            batch_items = [item for item in reversed(active) if item.get("batch_id") == batch_id]
            restored: list[str] = []
            sources: list[dict[str, str]] = []
            for b_item in batch_items:
                res = self.self_improver.rollback_by_id(int(b_item["id"]))
                restored.append(f"`{res['file']}` (Upgrade **#{res['upgrade_id']}**)")
                sources.append(
                    {
                        "title": f"Rolled Back: {res['file']}",
                        "section": f"Upgrade #{res['upgrade_id']}",
                        "url": f"local://{res['file']}",
                    }
                )
            return (
                f"Rolled back coordinated upgrade batch `{batch_id}` ({len(restored)} files restored to healthy backups): "
                + ", ".join(restored)
                + ". Live auto-reloader will refresh automatically.",
                sources,
            )

        res = self.self_improver.rollback_by_id(int(latest["id"]))
        return (
            f"Rolled back Upgrade **#{res['upgrade_id']}** on `{res['file']}` and restored the previous healthy snapshot. Live auto-reloader will refresh automatically.",
            [
                {
                    "title": f"Rolled Back: {res['file']}",
                    "section": f"Upgrade #{res['upgrade_id']}",
                    "url": f"local://{res['file']}",
                }
            ],
        )

    def _handle_upgrade(self, goal: str) -> tuple[str, list[dict[str, str]]]:
        try:
            res = self.run_upgrade_goal(goal)
            if "notes" in res:
                return self._format_ui_result(res)
            return self._format_edit_success(res, goal=goal)
        except Exception as exc:
            return (
                f"I attempted to write and verify that codebase upgrade, but my safety verifier blocked the candidate patch to keep my codebase 100% healthy:\n`{exc}`",
                [{"title": "Self-Healer Guard", "section": "Protected", "url": "skill://self_heal"}],
            )

    def _try_explicit_file_replace(
        self, msg: str
    ) -> tuple[str, list[dict[str, str]]] | None:
        """Handle explicit instructions like: in static/index.html replace "Old" with "New"."""
        m = re.search(
            r"(?:in|inside)\s+[`'\"]?([A-Za-z0-9_./\\-]+\.[A-Za-z0-9]+)[`'\"]?\s+replace\s+[`'\"](.+?)[`'\"]\s+with\s+[`'\"](.+?)[`'\"]",
            msg,
            flags=re.IGNORECASE | re.DOTALL,
        )
        if not m:
            return None

        raw_file, old_str, new_str = m.group(1), m.group(2), m.group(3)
        rel_path = self._resolve_project_rel_path(raw_file)
        if not rel_path:
            return (
                f"I couldn't find `{raw_file}` inside `{self.root_dir.as_posix()}`.",
                [],
            )

        target = self.root_dir / rel_path
        current = target.read_text(encoding="utf-8", errors="replace")
        if old_str not in current:
            return (
                f"I read `{rel_path}`, but the exact text `{old_str}` wasn't found in that file.",
                [{"title": f"Local: {rel_path}", "section": "Checked", "url": f"local://{rel_path}"}],
            )

        updated = current.replace(old_str, new_str, 1)
        try:
            res = self.self_improver.apply_verified_edit(
                rel_path=rel_path,
                new_content=updated,
                reason=f"Chat replace in {rel_path}",
                origin="chat_code_rewrite",
            )
            return self._format_edit_success(res, goal=f"Replace text in `{rel_path}`")
        except Exception as exc:
            return (
                f"My AST/compile verifier rejected that change to `{rel_path}` and auto-restored the healthy backup:\n`{exc}`",
                [{"title": "Self-Healer Guard", "section": "Auto-Restored", "url": "skill://self_heal"}],
            )

    def _try_css_style_rewrite(
        self, msg: str
    ) -> tuple[str, list[dict[str, str]]] | None:
        """Allow natural-language live UI theme rewriting in static/styles.css."""
        low = msg.lower()
        if not any(
            w in low for w in ("color", "theme", "background", "bubble", "accent", "styles.css", "css")
        ):
            return None
        if not any(
            w in low for w in ("change", "set", "make", "rewrite", "re write", "update", "modify", "edit")
        ):
            return None

        hex_match = re.search(r"(#[0-9a-fA-F]{6})\b", msg)
        chosen_hex = hex_match.group(1) if hex_match else None
        chosen_name = chosen_hex or ""
        if not chosen_hex:
            for cname, chex in NAMED_COLORS.items():
                if re.search(rf"\b{cname}\b", low):
                    chosen_hex = chex
                    chosen_name = f"{cname} ({chex})"
                    break
        if not chosen_hex:
            return None

        css_var = "--primary"
        target_desc = "primary accent"
        if "user" in low or "bubble" in low:
            css_var = "--user-bubble"
            target_desc = "user chat bubble"
        elif "ai" in low or "assistant" in low:
            css_var = "--ai-bubble"
            target_desc = "assistant chat bubble"
        elif "background" in low or "bg" in low:
            css_var = "--bg-root"
            target_desc = "app background"
        elif "accent" in low or "button" in low:
            css_var = "--accent"
            target_desc = "accent button"

        css_path = self.root_dir / "static" / "styles.css"
        if not css_path.exists():
            return None
        css_text = css_path.read_text(encoding="utf-8")
        new_css = re.sub(
            rf"({re.escape(css_var)}\s*:\s*)#[0-9a-fA-F]{{3,8}}(\s*;)",
            rf"\g<1>{chosen_hex}\2",
            css_text,
            count=1,
        )
        if new_css == css_text:
            return None

        res = self.self_improver.apply_verified_edit(
            rel_path="static/styles.css",
            new_content=new_css,
            reason=f"Updated {css_var} ({target_desc}) to {chosen_name}",
            origin="chat_ui_rewrite",
        )
        return self._format_edit_success(
            res, goal=f"Change {target_desc} (`{css_var}`) to {chosen_name}"
        )

    def _try_targeted_file_rewrite(
        self, msg: str
    ) -> tuple[str, list[dict[str, str]]] | None:
        """Rewrite a specifically named modular project file using the local GPU model + 3-gate verification."""
        m = re.search(
            r"^\s*(?:please\s+)?(?:rewrite|re\s*write|edit|modify|update|patch|refactor|fix(?:\s+bugs?\s+in)?)\s+[`'\"]?([A-Za-z0-9_./\\-]+\.(?:py|js|css|html|md))[`'\"]?\s+(?:to|so\s+that|and|by)\s+(.+)$",
            msg,
            flags=re.IGNORECASE,
        )
        if not m:
            return None

        raw_file, instruction = m.group(1), m.group(2).strip()
        rel_path = self._resolve_project_rel_path(raw_file)
        if not rel_path:
            return None
        if rel_path in PROTECTED_IMMUNE_FILES:
            return (
                f"`{rel_path}` is a protected self-healing immune-system file, so I keep it read-only to guarantee I can always recover from bad edits. I can safely rewrite skills, `ai_engine/config.py`, `static/*`, and other modules!",
                [{"title": "Immune Guard", "section": rel_path, "url": "skill://self_heal"}],
            )

        if (
            self.self_improver.brain is not None
            and getattr(self.self_improver.brain, "supports_gated_search_replace", False)
        ):
            try:
                res = self.gated_rewriter.rewrite(rel_path, instruction)
            except Exception as exc:
                return (
                    f"I tried to rewrite `{rel_path}`, but a safety gate stopped it and your files are unchanged:\n\n{exc}",
                    [{"title": "Self-Healer Guard", "section": "Gated rewrite", "url": "skill://self_heal"}],
                )
            reply, sources = self._format_edit_success(
                res, goal=f"Rewrite `{rel_path}`: {instruction}"
            )
            if res.get("gate_report"):
                reply += "\n\n**Safety gates passed:**\n" + res["gate_report"]
            return reply, sources

        target = self.root_dir / rel_path
        current = target.read_text(encoding="utf-8", errors="replace")
        if len(current.splitlines()) > 160:
            return (
                f"I read `{rel_path}` ({len(current.splitlines())} lines). To rewrite a large core module safely without truncating logic on a 4 GB GPU, tell me either:\n"
                f"- `in {rel_path} replace \"old text\" with \"new text\"`, or\n"
                f"- Ask me to add the new behavior as a hot-loaded module in `ai_engine/skills/` (e.g. *\"upgrade your codebase to {instruction}\"*).",
                [{"title": f"Local: {rel_path}", "section": "Inspected", "url": f"local://{rel_path}"}],
            )

        if self.self_improver.brain is None:
            return None
        self.self_improver.brain.ensure_loaded()

        lang = target.suffix.lstrip(".")
        sys_p = (
            f"You are editing MerlinAI's own project file `{rel_path}`. "
            f"Output ONLY the complete updated file contents inside one ```{lang} ... ``` block, preserving all existing required exports and valid syntax."
        )
        usr_p = (
            f"Current contents of `{rel_path}`:\n```{lang}\n{current}\n```\n\n"
            f"Rewrite `{rel_path}` to satisfy this instruction:\n{instruction}"
        )

        raw_out = self.self_improver._generate_code_with_gpu(sys_p, usr_p)
        updated_code = self.self_improver._extract_python_code(raw_out)
        try:
            res = self.self_improver.apply_verified_edit(
                rel_path=rel_path,
                new_content=updated_code,
                reason=f"Chat rewrite: {instruction[:90]}",
                origin="chat_file_rewrite",
            )
            return self._format_edit_success(res, goal=f"Rewrite `{rel_path}`: {instruction}")
        except Exception as exc:
            return (
                f"I generated an edit for `{rel_path}`, but my verification guard caught an issue and automatically restored the healthy backup:\n`{exc}`",
                [{"title": "Self-Healer Guard", "section": "Auto-Restored", "url": "skill://self_heal"}],
            )

    def _resolve_project_rel_path(self, raw_name: str) -> str | None:
        norm = raw_name.strip().replace("\\", "/").lstrip("/")
        direct = (self.root_dir / norm).resolve()
        if direct.is_file() and direct.is_relative_to(self.root_dir):
            return direct.relative_to(self.root_dir).as_posix()

        # Match by basename across accessible project files
        for entry in self.local_files.list_accessible_files(max_files=200):
            if entry.rel_path.lower() == norm.lower() or entry.abs_path.name.lower() == norm.lower():
                return entry.rel_path
        return None

    @staticmethod
    def _format_edit_success(
        res: dict[str, Any], goal: str
    ) -> tuple[str, list[dict[str, str]]]:
        diff_snippet = (res.get("diff") or "").strip()
        if len(diff_snippet) > 1200:
            diff_snippet = diff_snippet[:1200] + "\n... (diff truncated)"

        reload_note = (
            "Live watcher detected the backend change and is auto-reloading the server."
            if res.get("requires_restart")
            else "Hot-loaded live immediately (no server restart needed)."
        )

        lines = [
            f"I modified my own codebase to accomplish: **{goal}**",
            f"- **Modified File:** `{res['file']}` (Upgrade **#{res.get('upgrade_id', 1)}**)",
            f"- **Backup Snapshot:** `{res.get('backup_file') or 'new file (rollback removes cleanly)'}`",
            f"- **Live Reload:** {reload_note}",
        ]
        if diff_snippet:
            lines.append(f"\n```diff\n{diff_snippet}\n```")
        lines.append("\n*(Say \"undo your last code change\" anytime to roll this back.)*")

        sources = [
            {
                "title": f"Rewrote: {res['file']}",
                "section": f"Upgrade #{res.get('upgrade_id', 1)}",
                "url": f"local://{res['file']}",
            },
            {
                "title": "Skill: SelfImproverEngine",
                "section": "Verified & Backed Up",
                "url": "skill://self_improver",
            },
        ]
        return "\n".join(lines), sources
