"""Safe local directory access, live file reader, and local codebase/folder trainer."""

from __future__ import annotations

import json
import os
import re
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import CONFIG, ROOT_DIR
from .memory import KnowledgeMemory

IGNORED_DIRS = {
    ".git",
    ".venv",
    "venv",
    "env",
    ".tools",
    "node_modules",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    "models",
    "data",
    "logs",
    ".idea",
    ".vscode",
    "dist",
    "build",
}

ALLOWED_TEXT_EXTENSIONS = {
    ".py",
    ".md",
    ".txt",
    ".bat",
    ".cmd",
    ".ps1",
    ".sh",
    ".json",
    ".yaml",
    ".yml",
    ".toml",
    ".ini",
    ".cfg",
    ".html",
    ".css",
    ".js",
    ".ts",
    ".tsx",
    ".jsx",
    ".sql",
    ".csv",
    ".rst",
    ".xml",
    ".gitignore",
    ".gitattributes",
}

ALLOWED_EXACT_NAMES = {
    "Dockerfile",
    "Makefile",
    "LICENSE",
    "README",
    ".gitignore",
    ".gitattributes",
}

LOCAL_QUERY_KEYWORDS = {
    "directory",
    "directories",
    "folder",
    "folders",
    "file",
    "files",
    "local",
    "path",
    "workspace",
    "project",
    "repo",
    "repository",
    "github",
    "code",
    "codebase",
    "source",
    "script",
    "scripts",
    "where",
    "located",
    "disk",
}

MAX_FILE_BYTES = 128 * 1024  # 128 KB max per text file


@dataclass
class LocalFileEntry:
    root_dir: Path
    abs_path: Path
    rel_path: str
    size_bytes: int


class LocalDirectoryManager:
    """Grants the local AI controlled read/index access to approved local directories."""

    def __init__(
        self,
        memory: KnowledgeMemory,
        config_file: Path | None = None,
        default_root: Path = ROOT_DIR,
    ) -> None:
        self.memory = memory
        self.default_root = default_root.resolve()
        self.config_file = config_file or (CONFIG.data_dir / "allowed_dirs.json")
        self._lock = threading.Lock()
        self._allowed_dirs: list[Path] = self._load_allowed_dirs()

    def _load_allowed_dirs(self) -> list[Path]:
        self.config_file.parent.mkdir(parents=True, exist_ok=True)
        dirs: list[Path] = [self.default_root]
        if self.config_file.exists():
            try:
                raw = json.loads(self.config_file.read_text(encoding="utf-8"))
                for item in raw:
                    p = Path(item).resolve()
                    if p.exists() and p.is_dir() and p not in dirs:
                        dirs.append(p)
            except Exception:
                pass
        self._save_allowed_dirs(dirs)
        return dirs

    def _save_allowed_dirs(self, dirs: list[Path]) -> None:
        self.config_file.write_text(
            json.dumps([str(d) for d in dirs], indent=2),
            encoding="utf-8",
        )

    def get_allowed_dirs(self) -> list[str]:
        with self._lock:
            return [str(d) for d in self._allowed_dirs]

    def add_directory(self, raw_path: str) -> Path:
        candidate = Path(raw_path.strip().strip('"')).expanduser().resolve()
        if not candidate.exists() or not candidate.is_dir():
            raise ValueError(f"Local directory does not exist: {candidate}")
        with self._lock:
            if candidate not in self._allowed_dirs:
                self._allowed_dirs.append(candidate)
                self._save_allowed_dirs(self._allowed_dirs)
        self.memory.log_event("local", f"Granted local directory access: {candidate}")
        return candidate

    def remove_directory(self, raw_path: str) -> bool:
        target = Path(raw_path.strip().strip('"')).expanduser().resolve()
        if target == self.default_root:
            raise ValueError("Cannot remove primary workspace directory.")
        with self._lock:
            if target in self._allowed_dirs:
                self._allowed_dirs.remove(target)
                self._save_allowed_dirs(self._allowed_dirs)
                self.memory.log_event("local", f"Removed local directory access: {target}")
                return True
        return False

    def _is_readable_text_file(self, path: Path) -> bool:
        if path.name in ALLOWED_EXACT_NAMES:
            return True
        return path.suffix.lower() in ALLOWED_TEXT_EXTENSIONS

    def list_accessible_files(self, max_files: int = 200) -> list[LocalFileEntry]:
        entries: list[LocalFileEntry] = []
        roots = [ Path(p) for p in self.get_allowed_dirs() ]

        for root in roots:
            if not root.exists():
                continue
            for dirpath, dirnames, filenames in os.walk(root):
                # Prune ignored directories in-place
                dirnames[:] = sorted(
                    d for d in dirnames if d not in IGNORED_DIRS and not d.startswith(".git")
                )
                for fname in sorted(filenames):
                    fpath = Path(dirpath) / fname
                    if not self._is_readable_text_file(fpath):
                        continue
                    try:
                        st = fpath.stat()
                    except OSError:
                        continue
                    if st.st_size > MAX_FILE_BYTES:
                        continue
                    rel = fpath.relative_to(root).as_posix()
                    entries.append(
                        LocalFileEntry(
                            root_dir=root,
                            abs_path=fpath,
                            rel_path=rel,
                            size_bytes=st.st_size,
                        )
                    )
                    if len(entries) >= max_files:
                        return entries
        return entries

    def read_text_safely(self, path: Path, max_chars: int = 4000) -> str:
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
            return text[:max_chars]
        except Exception:
            return ""

    def scan_and_ingest_all(self) -> dict[str, int]:
        """Index accessible local files into FTS5 memory and create Q&A training samples."""
        entries = self.list_accessible_files(max_files=200)
        files_indexed = 0
        samples_added = 0

        # 0. Prune deleted local files from memory so removed skills/files never linger in search
        valid_file_urls = {e.abs_path.as_uri() for e in entries}
        self.memory.prune_missing_local_documents(valid_file_urls)

        # 1. Always index an accurate Workspace Identity & Directory Map document
        root_posix = self.default_root.as_posix()
        dirs_list = [Path(d).as_posix() for d in self.get_allowed_dirs()]
        file_tree_lines = [f"- {e.rel_path} ({e.size_bytes} bytes)" for e in entries[:80]]
        tree_summary = (
            f"MerlinAI lives locally on disk at: {root_posix}\n"
            f"Allowed local directories: {', '.join(dirs_list)}\n"
            f"Local files in workspace ({len(entries)} readable files):\n"
            + "\n".join(file_tree_lines)
        )

        map_doc_id = self.memory.store_document_and_passages(
            url=f"local://workspace-map/{root_posix}",
            title=f"Local Workspace Directory ({root_posix})",
            source="local_dir",
            topic="local workspace files",
            summary=tree_summary[:650],
            sections=[("Directory Structure", tree_summary[:2400])],
            replace_if_changed=True,
        )

        file_names_short = ", ".join(e.rel_path for e in entries[:18])
        identity_pairs = [
            (
                "Where are your files and source code located?",
                f"My code and files live locally on your PC in `{root_posix}`. Key files in this directory include: {file_names_short}.",
            ),
            (
                "Do you have access to my local directory?",
                f"Yes, I have direct read access to `{root_posix}` and can see {len(entries)} files: {file_names_short}.",
            ),
            (
                "What files are in this local directory?",
                f"The local directory `{root_posix}` contains {len(entries)} readable files: {file_names_short}.",
            ),
        ]
        samples_added += self.memory.add_training_samples(identity_pairs, doc_id=map_doc_id)

        # 2. Index individual files into KnowledgeMemory + conversational Q&A pairs
        for entry in entries:
            content = self.read_text_safely(entry.abs_path, max_chars=8000).strip()
            if len(content) < 20:
                continue

            file_url = entry.abs_path.as_uri()
            first_line = next(
                (
                    ln.strip(" #\"'-")
                    for ln in content.splitlines()
                    if len(ln.strip(" #\"'-")) > 8
                ),
                f"Local file {entry.rel_path}",
            )[:140]

            sections = self._chunk_file_sections(entry.rel_path, content)
            doc_id = self.memory.store_document_and_passages(
                url=file_url,
                title=f"Local File: {entry.rel_path}",
                source="local_file",
                topic=entry.rel_path,
                summary=f"Path: {entry.abs_path}\nOverview: {first_line}",
                sections=sections,
                replace_if_changed=True,
            )
            if doc_id is not None:
                files_indexed += 1
                snippet = content[:520].strip()
                pairs = [
                    (
                        f"What is in the local file {entry.rel_path}?",
                        f"The local file `{entry.rel_path}` (at `{entry.abs_path}`) starts with: {first_line}.\n\nExcerpt:\n{snippet}",
                    ),
                ]
                samples_added += self.memory.add_training_samples(pairs, doc_id=doc_id)

        if files_indexed > 0 or samples_added > 0:
            self.memory.log_event(
                "local",
                f"Scanned local directories ({len(entries)} files visible, {files_indexed} newly updated, {samples_added} local Q&A training pairs).",
            )

        return {
            "visible_files": len(entries),
            "files_indexed": files_indexed,
            "samples_added": samples_added,
        }

    def _chunk_file_sections(
        self, rel_path: str, content: str, chunk_size: int = 1400
    ) -> list[tuple[str, str]]:
        sections: list[tuple[str, str]] = []
        lines = content.splitlines()
        buf: list[str] = []
        cur_chars = 0
        part = 1

        for line in lines:
            if cur_chars + len(line) + 1 > chunk_size and buf:
                sections.append((f"{rel_path} (part {part})", "\n".join(buf)))
                buf = []
                cur_chars = 0
                part += 1
                if len(sections) >= 6:
                    break
            buf.append(line)
            cur_chars += len(line) + 1

        if buf and len(sections) < 6:
            sections.append((f"{rel_path} (part {part})", "\n".join(buf)))
        return sections

    def build_live_chat_context(
        self, user_message: str
    ) -> tuple[str, list[dict[str, str]]]:
        """Inspect user query and read matching live files / directory listing from disk."""
        entries = self.list_accessible_files(max_files=120)
        msg_lower = user_message.lower()
        words = set(re.findall(r"[a-z0-9_.\-]+", msg_lower))

        matched_entries: list[LocalFileEntry] = []
        for entry in entries:
            rel_low = entry.rel_path.lower()
            name_low = entry.abs_path.name.lower()
            if rel_low in msg_lower or name_low in words or name_low in msg_lower:
                matched_entries.append(entry)

        asks_about_local = bool(words & LOCAL_QUERY_KEYWORDS) or bool(matched_entries)
        if not asks_about_local:
            return "", []

        dirs_str = ", ".join(Path(d).as_posix() for d in self.get_allowed_dirs())
        blocks: list[str] = []
        sources: list[dict[str, str]] = []

        if matched_entries:
            # User asked about specific file(s): focus context directly on their live disk contents
            for entry in matched_entries[:2]:
                snippet = self.read_text_safely(entry.abs_path, max_chars=2200).strip()
                if snippet:
                    blocks.append(
                        f"Exact Live Content of Local File `{entry.rel_path}` (at `{entry.abs_path.as_posix()}`):\n```\n{snippet}\n```"
                    )
                    sources.append(
                        {
                            "title": f"Local: {entry.rel_path}",
                            "section": "Live Disk Read",
                            "url": f"local://{entry.abs_path.as_posix()}",
                        }
                    )
        else:
            bullet_tree = "\n".join(f"  * {e.rel_path}" for e in entries[:45])
            blocks.append(
                f"Exact Local Directory Path on User's PC: {dirs_str}\n"
                f"Exact Files in This Local Directory ({len(entries)} total — list ONLY these real files):\n{bullet_tree}"
            )
            sources.append(
                {
                    "title": f"Local Dir: {self.default_root.as_posix()}",
                    "section": self.default_root.as_posix(),
                    "url": f"local://{self.default_root.as_posix()}",
                }
            )

        return "\n\n".join(blocks), sources
