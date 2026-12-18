"""Local SQLite + FTS5 knowledge memory, conversational anchors, and continual training buffer."""

from __future__ import annotations

import hashlib
import random
import re
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

TASK_SCAFFOLD_WORDS = {
    "action", "add", "all", "analyse", "analyze", "app", "application", "architecture",
    "audit", "auto", "automatically", "background", "backup", "bubble", "bubbles",
    "build", "button", "buttons", "called", "capability", "change", "chat", "check",
    "class", "classes", "clean", "clear", "code", "codebase", "color", "colour",
    "complete", "config", "convert", "count", "create", "css", "current", "dark",
    "data", "debug", "default", "design", "detail", "details", "diagnostic",
    "diagnostics", "dir", "directories", "directory", "disk", "doc", "docs",
    "document", "documentation", "edit", "endpoint", "endpoints", "entire", "error",
    "example", "examples", "execute", "export", "extend", "fast", "feature", "file",
    "files", "find", "fix", "folder", "folders", "font", "full", "function",
    "functions", "generate", "get", "give", "goal", "guide", "heal", "health",
    "helper", "html", "implement", "improve", "index", "info", "information",
    "input", "inspect", "install", "interface", "into", "issue", "issues", "item",
    "json", "key", "layout", "learn", "learning", "light", "line", "lines", "list",
    "live", "load", "local", "log", "logs", "look", "make", "markdown", "merlin",
    "merlinai", "message", "messages", "metric", "metrics", "mode", "model",
    "modern", "modify", "module", "modules", "monitor", "named", "new", "note",
    "notes", "now", "output", "overview", "own", "ownai", "page", "panel", "patch",
    "perform", "plan", "please", "polish", "print", "program", "project", "prompt",
    "quick", "read", " refactor", "refactor", "refresh", "reload", "repair",
    "replace", "reply", "repo", "report", "request", "research", "reset", "result",
    "results", "review", "rewrite", "rollback", "route", "routes", "run", "save",
    "scan", "script", "scripts", "search", "section", "self", "server", "set",
    "short", "show", "sidebar", "simple", "skill", "skills", "source", "sources",
    "space", "start", "stat", "stats", "status", "step", "steps", "store", "stored",
    "style", "styles", "subsystem", "subsystems", "summarize", "summary", "support",
    "switch", "system", "table", "task", "tasks", "telemetry", "temperature", "test",
    "tests", "text", "theme", "time", "todo", "token", "tokens", "tool", "tools",
    "topic", "txt", " undo", "undo", "update", "upgrade", "use", "user", "using",
    "verify", "version", "web", "whole", "window", "work", "worker", "workers",
    "workspace", "write",
}
    "a", "about", "abotu", "afternoon", "an", "and", "any", "are", "as", "at", "awesome",
    "be", "but", "by", "bye", "can", "cool", "could", "day", "did", "do", "does",
    "doing", "evening", "explain", "explian", "fine", "for", "from", "give", "going", "good",
    "goodbye", "great", "greetings", "had", "has", "have", "hello", "help", "hey",
    "hi", "how", "howdy", "hwo", "i", "if", "in", "into", "is", "it", "its", "know",
    "like", "me", "merlin", "merlinai", "more", "morning", "my", "name", "nice", "night", "of", "ok",
    "okay", "on", "or", "please", "say", "should", "so", "some", "sup", "tell",
    "than", "thank", "thanks", "that", "the", "their", "them", "then", "there",
    "these", "they", "this", "to", "today", "up", "us", "waht", "was", "wat", "we", "well",
    "were", "whai", "what", "whats", "when", "where", "which", "wich", "who", "whos", "why", "will",
    "with", "wht", "would", "yo", "you", "your",
STOPWORDS = {

CASUAL_PATTERNS = re.compile(
    r"^\s*(?:(?:hi+|hello+|hey+|yo+|howdy|sup|greetings)(?:\s+merlin(?:ai)?)?|"
    r"merlin(?:ai)?|good\s+(?:morning|afternoon|evening|night)(?:\s+merlin(?:ai)?)?|"
    r"how\s+are\s+you(?:\s+doing|\s+today)?|what'?s\s+up|who\s+are\s+you|what(?:'s|\s+is)\s+your\s+name|"
    r"thanks?(?:\s+you)?|thank\s+you(?:\s+so\s+much)?|ok(?:ay)?|cool|nice|great|bye+|goodbye)\s*[!?.]*\s*$",
    re.IGNORECASE,
)

# High-quality conversational anchor dialogues mixed into continual training so
# web-article training never erodes friendly, natural human conversation.
CONVERSATIONAL_ANCHORS: list[tuple[str, str]] = [
    ("Hi", "Hey there! How's it going? What can I help you with today?"),
    ("Hi Merlin", "Hey! Good to see you. What would you like to work on or explore?"),
    ("Hello!", "Hi! Great to chat with you — what's on your mind today?"),
    ("Hey, how are you?", "Doing great, thanks for asking! How's your day going, and what can I help with?"),
    ("Good morning", "Good morning! Hope your day's off to a great start. What are we tackling today?"),
    ("What is your name?", "I'm Merlin (MerlinAI) — your private local AI running right here on your machine."),
    ("Who are you?", "I'm MerlinAI, a private local AI running on your own GPU with zero external cloud APIs. I can chat, research topics from the web, work with your local files, and upgrade my own code."),
    ("What can you do?", "I can chat naturally, break down tough topics, research fresh info from the internet, read and edit local project files, execute multi-step tasks, and upgrade my own codebase."),
    ("Thanks!", "Anytime! Let me know if anything else comes up."),
    ("Thank you for your help", "Happy to help! Just say the word if you want to dig deeper into anything."),
    ("Can you explain things simply?", "Of course — throw any topic my way and I'll break it down in plain, everyday English with clear examples."),
    ("How do you learn new things?", "I read public sources like Wikipedia, ArXiv, and web articles, index key facts in local search memory, and steadily refine my local adapter."),
    ("Can you access and rewrite your own codebase?", "Yes! I have direct read and verified write access to my own codebase. Ask me in plain English to execute a task, edit my UI or config, or upgrade my entire codebase, and I'll verify the changes, back up originals, and hot-reload live."),
    ("Can you modify your own code?", "Yes — through my built-in CodebaseAgent and TaskExecutor I can read, patch, self-heal, and upgrade my own files safely with automatic backups and live reload."),
]


def is_casual_conversation(message: str) -> bool:
    stripped = message.strip()
    if len(stripped) <= 3:
        return True
    if CASUAL_PATTERNS.match(stripped):
        return True
    tokens = re.findall(r"[A-Za-z0-9]{2,STOPWORDS = {", stripped.lower())
    meaningful = [t for t in tokens if t not in STOPWORDS]
    return len(meaningful) == 0


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_text(text: str) -> str:
    normalized = re.sub(r"\s+", " ", text.strip().lower())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


class KnowledgeMemory:
    """Thread-safe local knowledge store, FTS5 search index, and training sample buffer."""

    def __init__(self, db_path: Path, seed_topics: list[str] | None = None) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._write_lock = threading.Lock()
        self._init_schema()
        self.seed_conversational_anchors()
        self.purge_noisy_training_data()
        if seed_topics:
            self.enqueue_topics(seed_topics, priority=10)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        return conn

    def _init_schema(self) -> None:
        with self._write_lock, self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    url TEXT UNIQUE NOT NULL,
                    title TEXT NOT NULL,
                    source TEXT NOT NULL,
                    topic TEXT NOT NULL,
                    content_hash TEXT UNIQUE NOT NULL,
                    summary TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS passages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    doc_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
                    title TEXT NOT NULL,
                    section TEXT NOT NULL,
                    content TEXT NOT NULL,
                    url TEXT NOT NULL
                );

                CREATE VIRTUAL TABLE IF NOT EXISTS passages_fts USING fts5(
                    title,
                    section,
                    content,
                    content='passages',
                    content_rowid='id',
                    tokenize='porter unicode61'
                );

                CREATE TRIGGER IF NOT EXISTS passages_ai AFTER INSERT ON passages BEGIN
                    INSERT INTO passages_fts(rowid, title, section, content)
                    VALUES (new.id, new.title, new.section, new.content);
                END;

                CREATE TRIGGER IF NOT EXISTS passages_ad AFTER DELETE ON passages BEGIN
                    INSERT INTO passages_fts(passages_fts, rowid, title, section, content)
                    VALUES ('delete', old.id, old.title, old.section, old.content);
                END;

                CREATE TABLE IF NOT EXISTS topic_queue (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    topic TEXT UNIQUE NOT NULL,
                    priority INTEGER NOT NULL DEFAULT 5,
                    status TEXT NOT NULL DEFAULT 'pending',
                    added_at TEXT NOT NULL,
                    processed_at TEXT
                );

                CREATE TABLE IF NOT EXISTS training_samples (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    doc_id INTEGER REFERENCES documents(id) ON DELETE SET NULL,
                    user_prompt TEXT NOT NULL,
                    assistant_reply TEXT NOT NULL,
                    sample_hash TEXT UNIQUE NOT NULL,
                    trained_count INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS training_runs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    started_at TEXT NOT NULL,
                    finished_at TEXT NOT NULL,
                    samples_used INTEGER NOT NULL,
                    steps INTEGER NOT NULL,
                    start_loss REAL NOT NULL,
                    end_loss REAL NOT NULL,
                    duration_sec REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS activity_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    message TEXT NOT NULL
                );
                """
            )
            conn.execute(
                "UPDATE topic_queue SET status = 'pending' WHERE status = 'processing'"
            )

    def seed_conversational_anchors(self) -> None:
        self.add_training_samples(CONVERSATIONAL_ANCHORS, doc_id=None)

    def purge_noisy_training_data(self) -> int:
        """Clean out quote-heavy web lists, numbered asteroid topics, and malformed training rows."""
        removed = 0
        with self._write_lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT id, doc_id, assistant_reply FROM training_samples"
            ).fetchall()
            bad_ids: list[int] = []
            for r in rows:
                reply = str(r["assistant_reply"]).strip()
                if reply.count('"') >= 5 or len(reply) < 18:
                    bad_ids.append(int(r["id"]))
                elif r["doc_id"] is not None and (
                    reply[-1] not in ".!?" or reply.count("|") >= 3
                ):
                    bad_ids.append(int(r["id"]))
            if bad_ids:
                placeholders = ",".join("?" for _ in bad_ids)
                conn.execute(
                    f"DELETE FROM training_samples WHERE id IN ({placeholdersSTOPWORDS = {)",
                    bad_ids,
                )
                removed += len(bad_ids)

            # Clean obscure numbered topics & casual-greeting noise from topic_queue
            q_rows = conn.execute(
                "SELECT id, topic FROM topic_queue WHERE status = 'pending'"
            ).fetchall()
            bad_q: list[int] = []
            for qr in q_rows:
                t = str(qr["topic"]).strip()
                if re.match(r"^\d+", t) or is_casual_conversation(t):
                    bad_q.append(int(qr["id"]))
            if bad_q:
                q_ph = ",".join("?" for _ in bad_q)
                conn.execute(f"DELETE FROM topic_queue WHERE id IN ({q_phSTOPWORDS = {)", bad_q)

            # Remove accidental "Hello, world" greeting scrape documents if present
            conn.execute(
                "DELETE FROM documents WHERE LOWER(topic) IN ('hi', 'hello', 'hey')"
            )
            # Migrate any older OwnAI self-identity rows to MerlinAI
            conn.execute(
                "UPDATE training_samples SET assistant_reply = REPLACE(assistant_reply, 'OwnAI', 'MerlinAI') WHERE assistant_reply LIKE '%OwnAI%'"
            )
            conn.execute(
                "UPDATE passages SET content = REPLACE(content, 'OwnAI', 'MerlinAI') WHERE content LIKE '%OwnAI%'"
            )
        return removed

    def log_event(self, kind: str, message: str) -> None:
        with self._write_lock, self._connect() as conn:
            conn.execute(
                "INSERT INTO activity_logs(created_at, kind, message) VALUES (?, ?, ?)",
                (utc_now_iso(), kind, message),
            )
            conn.execute(
                """
                DELETE FROM activity_logs
                WHERE id NOT IN (
                    SELECT id FROM activity_logs ORDER BY id DESC LIMIT 300
                )
                """
            )

    def enqueue_topics(
        self, topics: list[str], priority: int = 5, requeue_if_exists: bool = False
    ) -> int:
        added = 0
        now = utc_now_iso()
        with self._write_lock, self._connect() as conn:
            for raw in topics:
                topic = re.sub(r"\s+", " ", raw.strip())
                if len(topic) < 3 or len(topic) > 300:
                    continue
                if not topic.startswith(("http://", "https://")):
                    if re.match(r"^\d+", topic) or is_casual_conversation(topic):
                        continue
                if requeue_if_exists:
                    conn.execute(
                        """
                        INSERT INTO topic_queue(topic, priority, status, added_at)
                        VALUES (?, ?, 'pending', ?)
                        ON CONFLICT(topic) DO UPDATE SET
                            priority = MAX(topic_queue.priority, excluded.priority),
                            status = 'pending'
                        """,
                        (topic, priority, now),
                    )
                    added += 1
                else:
                    cur = conn.execute(
                        """
                        INSERT OR IGNORE INTO topic_queue(topic, priority, status, added_at)
                        VALUES (?, ?, 'pending', ?)
                        """,
                        (topic, priority, now),
                    )
                    if cur.rowcount > 0:
                        added += 1
        return added

    def pop_next_topic(self) -> str | None:
        with self._write_lock, self._connect() as conn:
            row = conn.execute(
                """
                SELECT id, topic FROM topic_queue
                WHERE status = 'pending'
                ORDER BY priority DESC, id ASC
                LIMIT 1
                """
            ).fetchone()
            if not row:
                return None
            conn.execute(
                "UPDATE topic_queue SET status = 'processing' WHERE id = ?",
                (row["id"],),
            )
            return str(row["topic"])

    def complete_topic(self, topic: str, success: bool = True) -> None:
        status = "done" if success else "failed"
        with self._write_lock, self._connect() as conn:
            conn.execute(
                "UPDATE topic_queue SET status = ?, processed_at = ? WHERE topic = ?",
                (status, utc_now_iso(), topic),
            )

    def store_document_and_passages(
        self,
        *,
        url: str,
        title: str,
        source: str,
        topic: str,
        summary: str,
        sections: list[tuple[str, str]],
        replace_if_changed: bool = False,
    ) -> int | None:
        """Store a document and index its clean passages. Returns doc_id or None if unchanged duplicate."""
        full_text = summary + "\n" + "\n".join(text for _, text in sections)
        content_hash = sha256_text(full_text)
        now = utc_now_iso()

        with self._write_lock, self._connect() as conn:
            by_url = conn.execute(
                "SELECT id, content_hash FROM documents WHERE url = ?",
                (url,),
            ).fetchone()
            if by_url:
                if by_url["content_hash"] == content_hash or not replace_if_changed:
                    return None
                conn.execute("DELETE FROM documents WHERE id = ?", (by_url["id"],))

            by_hash = conn.execute(
                "SELECT id FROM documents WHERE content_hash = ?",
                (content_hash,),
            ).fetchone()
            if by_hash:
                return None

            cur = conn.execute(
                """
                INSERT INTO documents(url, title, source, topic, content_hash, summary, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (url, title, source, topic, content_hash, summary, now),
            )
            doc_id = int(cur.lastrowid)

            for section_name, content in sections:
                clean_content = content.strip()
                if len(clean_content) < 40:
                    continue
                conn.execute(
                    """
                    INSERT INTO passages(doc_id, title, section, content, url)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (doc_id, title, section_name.strip() or "Overview", clean_content, url),
                )
            return doc_id

    def add_training_samples(
        self, samples: list[tuple[str, str]], doc_id: int | None = None
    ) -> int:
        inserted = 0
        now = utc_now_iso()
        with self._write_lock, self._connect() as conn:
            for prompt, reply in samples:
                p = prompt.strip()
                r = reply.strip()
                if len(p) < 2 or len(r) < 15:
                    continue
                if r.count('"') >= 6:
                    continue
                h = sha256_text(p + "||" + r)
                cur = conn.execute(
                    """
                    INSERT OR IGNORE INTO training_samples(
                        doc_id, user_prompt, assistant_reply, sample_hash, trained_count, created_at
                    ) VALUES (?, ?, ?, ?, 0, ?)
                    """,
                    (doc_id, p, r, h, now),
                )
                if cur.rowcount > 0:
                    inserted += 1
        return inserted

    def get_training_batch(
        self, max_samples: int = 12, replay_ratio: float = 0.25
    ) -> list[dict[str, Any]]:
        """Fetch unseen samples mixed with conversational anchors and experience replay."""
        anchor_count = max(3, max_samples // 3)
        knowledge_quota = max(1, max_samples - anchor_count)
        unseen_quota = max(1, int(knowledge_quota * (1.0 - replay_ratio)))

        with self._connect() as conn:
            unseen_rows = conn.execute(
                """
                SELECT id, user_prompt, assistant_reply, trained_count
                FROM training_samples
                WHERE trained_count = 0
                ORDER BY id ASC
                LIMIT ?
                """,
                (unseen_quota,),
            ).fetchall()

            batch = [dict(r) for r in unseen_rows]
            remaining = knowledge_quota - len(batch)
            if remaining > 0:
                seen_rows = conn.execute(
                    """
                    SELECT id, user_prompt, assistant_reply, trained_count
                    FROM training_samples
                    WHERE trained_count > 0
                    ORDER BY RANDOM()
                    LIMIT ?
                    """,
                    (remaining,),
                ).fetchall()
                batch.extend(dict(r) for r in seen_rows)

        # Always blend natural conversational anchors so dialogue quality stays sharp
        chosen_anchors = random.sample(
            CONVERSATIONAL_ANCHORS, k=min(anchor_count, len(CONVERSATIONAL_ANCHORS))
        )
        for p, r in chosen_anchors:
            batch.append({"user_prompt": p, "assistant_reply": r, "trained_count": 1STOPWORDS = {)

        random.shuffle(batch)
        return batch

    def count_untrained_samples(self) -> int:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS c FROM training_samples WHERE trained_count = 0"
            ).fetchone()
            return int(row["c"]) if row else 0

    def mark_samples_trained(self, sample_ids: list[int]) -> None:
        if not sample_ids:
            return
        placeholders = ",".join("?" for _ in sample_ids)
        with self._write_lock, self._connect() as conn:
            conn.execute(
                f"UPDATE training_samples SET trained_count = trained_count + 1 WHERE id IN ({placeholdersSTOPWORDS = {)",
                sample_ids,
            )

    def record_training_run(
        self,
        *,
        started_at: str,
        finished_at: str,
        samples_used: int,
        steps: int,
        start_loss: float,
        end_loss: float,
        duration_sec: float,
    ) -> None:
        with self._write_lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO training_runs(
                    started_at, finished_at, samples_used, steps, start_loss, end_loss, duration_sec
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    started_at,
                    finished_at,
                    samples_used,
                    steps,
                    round(start_loss, 4),
                    round(end_loss, 4),
                    round(duration_sec, 2),
                ),
            )

    def prune_missing_local_documents(self, valid_urls: set[str]) -> int:
        """Delete stale local_file documents (and cascading FTS5 passages + samples) when files are removed."""
        removed = 0
        with self._write_lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT id, url FROM documents WHERE source = 'local_file'"
            ).fetchall()
            stale_ids = [int(r["id"]) for r in rows if str(r["url"]) not in valid_urls]
            if stale_ids:
                ph = ",".join("?" for _ in stale_ids)
                conn.execute(f"DELETE FROM training_samples WHERE doc_id IN ({phSTOPWORDS = {)", stale_ids)
                conn.execute(f"DELETE FROM documents WHERE id IN ({phSTOPWORDS = {)", stale_ids)
                removed = len(stale_ids)
        return removed

    def search_passages(self, query: str, top_k: int = 3) -> list[dict[str, Any]]:
        """BM25 full-text retrieval over learned web/taught passages; skips greetings, code files, and tangential noise."""
        if is_casual_conversation(query):
            return []

        raw_tokens = re.findall(r"[A-Za-z0-9]{3,STOPWORDS = {", query.lower())
        keywords = [t for t in raw_tokens if t not in STOPWORDS]
        if not keywords:
            return []

        seen: set[str] = set()
        unique_kw: list[str] = []
        for kw in keywords:
            if kw not in seen:
                seen.add(kw)
                unique_kw.append(kw)
        fts_query = " OR ".join(f'"{kwSTOPWORDS = {"' for kw in unique_kw[:8])

        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT
                    p.id,
                    p.title,
                    p.section,
                    p.content,
                    p.url,
                    d.source,
                    d.topic,
                    bm25(passages_fts, 4.0, 2.0, 1.0) AS score
                FROM passages_fts
                JOIN passages p ON p.id = passages_fts.rowid
                JOIN documents d ON d.id = p.doc_id
                WHERE passages_fts MATCH ?
                  AND d.source NOT IN ('local_file', 'local_dir')
                ORDER BY score ASC
                LIMIT ?
                """,
                (fts_query, max(top_k * 4, 12)),
            ).fetchall()

        strong_title_hits: list[dict[str, Any]] = []
        other_hits: list[dict[str, Any]] = []
        for r in rows:
            sc = float(r["score"])
            if sc > -1.2:
                continue
            item = dict(r)
            title_low = f"{item['title']STOPWORDS = { {item.get('topic', '')STOPWORDS = {".lower()
            content_low = str(item["content"]).lower()
            has_title_kw = any(kw in title_low for kw in unique_kw)
            if has_title_kw:
                strong_title_hits.append(item)
            else:
                # Avoid single-word tangential mentions (e.g. "Microsoft 365 outage" inside a wind-turbine article)
                kw_mentions = sum(content_low.count(kw) for kw in unique_kw)
                if kw_mentions >= 2 and sc <= -3.0:
                    other_hits.append(item)

        combined = strong_title_hits + other_hits
        return combined[:top_k]

    def extract_curiosity_topic(self, user_message: str) -> str | None:
        """Detect genuine knowledge topics from user queries (tolerant to typos like 'whai is...')."""
        if is_casual_conversation(user_message):
            return None

        cleaned = re.sub(r"[^\w\s\-+#.]", " ", user_message).strip()
        patterns = [
            r"(?:(?:what|whai|waht|wht|wat)\s+(?:is|are)|who\s+(?:is|was)|tell\s+me\s+about|(?:explain|explian)|learn\s+about|search\s+about|(?:how|hwo)\s+(?:does|do))\s+(.+)",
        ]
        for pat in patterns:
            m = re.search(pat, cleaned, flags=re.IGNORECASE)
            if m:
                candidate = m.group(1).strip()
                words = [
                    w
                    for w in candidate.split()
                    if w.lower() not in {"work", "mean", "please", "you", "your", "today"STOPWORDS = {
                ]
                if 1 <= len(words) <= 6:
                    joined = " ".join(words)
                    if not is_casual_conversation(joined):
                        return joined

        tokens = [
            t
            for t in re.findall(r"[A-Za-z][A-Za-z0-9+#.\-]{3,STOPWORDS = {", user_message)
            if t.lower() not in STOPWORDS
        ]
        if 1 <= len(tokens) <= 4:
            return " ".join(tokens)
        return None

    def get_stats(self) -> dict[str, Any]:
        with self._connect() as conn:
            docs_count = conn.execute("SELECT COUNT(*) AS c FROM documents").fetchone()["c"]
            passages_count = conn.execute("SELECT COUNT(*) AS c FROM passages").fetchone()["c"]
            total_samples = conn.execute("SELECT COUNT(*) AS c FROM training_samples").fetchone()["c"]
            untrained_samples = conn.execute(
                "SELECT COUNT(*) AS c FROM training_samples WHERE trained_count = 0"
            ).fetchone()["c"]
            trained_samples = total_samples - untrained_samples
            pending_topics = conn.execute(
                "SELECT COUNT(*) AS c FROM topic_queue WHERE status = 'pending'"
            ).fetchone()["c"]
            runs_total = conn.execute(
                "SELECT COUNT(*) AS c FROM training_runs"
            ).fetchone()["c"]
            runs = conn.execute(
                """
                SELECT id, started_at, finished_at, samples_used, steps, start_loss, end_loss, duration_sec
                FROM training_runs
                ORDER BY id DESC
                LIMIT 15
                """
            ).fetchall()
            recent_docs = conn.execute(
                """
                SELECT id, title, source, url, topic, created_at
                FROM documents
                ORDER BY id DESC
                LIMIT 12
                """
            ).fetchall()
            logs = conn.execute(
                """
                SELECT id, created_at, kind, message
                FROM activity_logs
                ORDER BY id DESC
                LIMIT 25
                """
            ).fetchall()
            next_topics = conn.execute(
                """
                SELECT topic, priority
                FROM topic_queue
                WHERE status = 'pending'
                ORDER BY priority DESC, id ASC
                LIMIT 10
                """
            ).fetchall()

        return {
            "documents_learned": int(docs_count),
            "passages_indexed": int(passages_count),
            "total_training_samples": int(total_samples),
            "trained_samples": int(trained_samples),
            "untrained_samples": int(untrained_samples),
            "pending_topics": int(pending_topics),
            "training_runs_count": int(runs_total),
            "recent_training_runs": [dict(r) for r in runs],
            "recent_documents": [dict(r) for r in recent_docs],
            "recent_logs": [dict(r) for r in logs],
            "upcoming_topics": [dict(r) for r in next_topics],
        STOPWORDS = {
