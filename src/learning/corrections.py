"""
Corrections store — the self-improvement substrate.

When a user edits a draft before sending, we capture both versions plus
metadata. Two query patterns:

1. `recent_examples` — pulled at the start of each agent run, injected as
   few-shot examples in the system prompt. Teaches the model the user's
   default voice.

2. `find_similar` — exposed as an agent tool. The agent can pull targeted
   corrections mid-loop when it spots a familiar sender or topic.

This is intentionally simple — SQLite, no embeddings. For up to ~500
corrections this beats a vector store on every axis (latency, cost,
debuggability). If usage scales past that we'd graduate to FTS5 or sqlite-vss.
"""

from __future__ import annotations

import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any


SCHEMA = """
CREATE TABLE IF NOT EXISTS corrections (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    sender TEXT NOT NULL,
    topic TEXT NOT NULL,
    original TEXT NOT NULL,
    corrected TEXT NOT NULL,
    created_at INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_corrections_sender ON corrections(sender);
CREATE INDEX IF NOT EXISTS idx_corrections_created ON corrections(created_at DESC);

CREATE TABLE IF NOT EXISTS triage_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    email_id TEXT NOT NULL UNIQUE,
    category TEXT NOT NULL,
    confidence REAL NOT NULL,
    turns INTEGER NOT NULL,
    tools_used TEXT NOT NULL,
    created_at INTEGER NOT NULL
);
"""


class CorrectionsStore:
    def __init__(self, db_path: str = "config/triage.db"):
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._db_path = db_path
        with self._conn() as c:
            c.executescript(SCHEMA)

    @contextmanager
    def _conn(self):
        conn = sqlite3.connect(self._db_path)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def record_correction(
        self, sender: str, topic: str, original: str, corrected: str
    ) -> None:
        with self._conn() as c:
            c.execute(
                "INSERT INTO corrections (sender, topic, original, corrected, created_at) "
                "VALUES (?, ?, ?, ?, ?)",
                (sender, topic, original, corrected, int(time.time())),
            )

    def recent_examples(self, limit: int = 5) -> list[dict[str, Any]]:
        with self._conn() as c:
            rows = c.execute(
                "SELECT sender, topic, original, corrected FROM corrections "
                "ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]

    def find_similar(
        self, sender: str, keywords: str, limit: int = 3
    ) -> list[dict[str, Any]]:
        # Cheap fuzzy match: same sender domain OR keyword overlap in topic.
        sender_domain = sender.split("@")[-1].split(">")[0].strip().lower() if "@" in sender else sender
        kw_terms = [k.strip().lower() for k in keywords.split() if len(k.strip()) >= 2]

        with self._conn() as c:
            rows = c.execute(
                "SELECT sender, topic, original, corrected, created_at FROM corrections "
                "WHERE LOWER(sender) LIKE ? "
                "ORDER BY created_at DESC LIMIT 20",
                (f"%{sender_domain}%",),
            ).fetchall()

        scored = []
        for r in rows:
            d = dict(r)
            score = 1.0  # base score for sender match
            topic_lower = d["topic"].lower()
            for kw in kw_terms:
                if kw in topic_lower:
                    score += 1.0
            scored.append((score, d))

        scored.sort(key=lambda x: (-x[0], -x[1]["created_at"]))
        return [d for _, d in scored[:limit]]

    def log_triage(
        self,
        email_id: str,
        category: str,
        confidence: float,
        turns: int,
        tools_used: list[str],
    ) -> None:
        with self._conn() as c:
            c.execute(
                "INSERT OR IGNORE INTO triage_log "
                "(email_id, category, confidence, turns, tools_used, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (
                    email_id,
                    category,
                    confidence,
                    turns,
                    ",".join(tools_used),
                    int(time.time()),
                ),
            )

    def stats(self, days: int = 7) -> dict[str, Any]:
        cutoff = int(time.time()) - days * 86400
        with self._conn() as c:
            rows = c.execute(
                "SELECT category, COUNT(*) as n, AVG(confidence) as avg_conf, AVG(turns) as avg_turns "
                "FROM triage_log WHERE created_at > ? GROUP BY category",
                (cutoff,),
            ).fetchall()
        return {r["category"]: dict(r) for r in rows}
