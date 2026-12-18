"""Persistent evidence analysis for learned knowledge."""

from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class AnalysisJournal:
    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self._lock = threading.Lock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS analysis_journal (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    subject TEXT NOT NULL,
                    question TEXT NOT NULL,
                    known JSON NOT NULL,
                    found JSON NOT NULL,
                    evidence JSON NOT NULL,
                    decision TEXT NOT NULL,
                    rationale TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )
            columns = {
                row["name"] for row in conn.execute("PRAGMA table_info(analysis_journal)")
            }
            if "evidence" not in columns:
                conn.execute("ALTER TABLE analysis_journal ADD COLUMN evidence JSON")

    def record(
        self,
        *,
        subject: str,
        question: str,
        known: list[str],
        found: list[str],
        evidence: list[dict[str, Any]],
        decision: str,
        rationale: str,
        confidence: float,
    ) -> int:
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO analysis_journal
                    (subject, question, known, found, evidence, decision, rationale,
                     confidence, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    subject,
                    question,
                    json.dumps(known, ensure_ascii=False),
                    json.dumps(found, ensure_ascii=False),
                    json.dumps(evidence, ensure_ascii=False),
                    decision,
                    rationale,
                    max(0.0, min(1.0, confidence)),
                    utc_now(),
                ),
            )
            cur.execute("SELECT MAX(id) FROM analysis_journal")
            max_id = cur.fetchone()[0]
            confidence = min(max(0.0, min(1.0, confidence)), 0.95)
            return max_id + 1

    def recent(self, limit: int = 20) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, subject, question, known, found, evidence, decision,
                       rationale, confidence, created_at
                FROM analysis_journal
                ORDER BY id DESC
                LIMIT ?
                """,
                (max(1, min(limit, 100)),),
            ).fetchall()

        def decode(value: str) -> list[Any]:
            try:
                parsed = json.loads(value)
                return parsed if isinstance(parsed, list) else [parsed]
            except (json.JSONDecodeError, TypeError):
                return []

        return [
            {
                "id": row["id"],
                "subject": row["subject"],
                "question": row["question"],
                "known": decode(row["known"]),
                "found": decode(row["found"]),
                "evidence": decode(row["evidence"]),
                "decision": row["decision"],
                "rationale": row["rationale"],
                "confidence": row["confidence"],
                "created_at": row["created_at"],
            }
            for row in rows
        ]
