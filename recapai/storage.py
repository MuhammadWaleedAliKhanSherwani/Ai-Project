"""Recap library: a small SQLite store so recaps survive between sessions.

The database lives at ``~/.recapai/library.db`` by default; set the
``RECAPAI_DB`` environment variable (or pass ``path``) to put it elsewhere.
"""

from __future__ import annotations

import json
import os
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path

_SCHEMA = """
CREATE TABLE IF NOT EXISTS recaps (
    id          TEXT PRIMARY KEY,
    title       TEXT NOT NULL,
    created_at  TEXT NOT NULL,
    updated_at  TEXT NOT NULL,
    source_text TEXT NOT NULL,
    settings    TEXT NOT NULL,
    result      TEXT NOT NULL,
    best_score  REAL,
    last_score  REAL,
    attempts    INTEGER NOT NULL DEFAULT 0
);
"""


def default_db_path() -> Path:
    env = os.environ.get("RECAPAI_DB")
    return Path(env) if env else Path.home() / ".recapai" / "library.db"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Library:
    def __init__(self, path: str | Path | None = None):
        self.path = Path(path) if path else default_db_path()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as con:
            con.executescript(_SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        con = sqlite3.connect(self.path)
        con.row_factory = sqlite3.Row
        return con

    @staticmethod
    def _summary(row: sqlite3.Row) -> dict:
        result = json.loads(row["result"])
        return {
            "id": row["id"],
            "title": row["title"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
            "num_notes": len(result.get("notes", [])),
            "num_questions": len(result.get("quiz", [])),
            "num_terms": len(result.get("key_terms", [])),
            "best_score": row["best_score"],
            "last_score": row["last_score"],
            "attempts": row["attempts"],
        }

    def create(self, title: str, source_text: str, settings: dict, result: dict) -> dict:
        rid = uuid.uuid4().hex[:12]
        now = _now()
        with self._connect() as con:
            con.execute(
                "INSERT INTO recaps (id, title, created_at, updated_at, source_text, settings, result)"
                " VALUES (?, ?, ?, ?, ?, ?, ?)",
                (rid, title, now, now, source_text, json.dumps(settings), json.dumps(result)),
            )
        return self.get(rid)

    def get(self, rid: str) -> dict | None:
        with self._connect() as con:
            row = con.execute("SELECT * FROM recaps WHERE id = ?", (rid,)).fetchone()
        if row is None:
            return None
        out = self._summary(row)
        out["settings"] = json.loads(row["settings"])
        out["result"] = json.loads(row["result"])
        out["source_text"] = row["source_text"]
        return out

    def list(self, query: str = "") -> list[dict]:
        sql, args = "SELECT * FROM recaps", ()
        if query:
            sql += " WHERE title LIKE ? OR source_text LIKE ?"
            like = f"%{query}%"
            args = (like, like)
        sql += " ORDER BY updated_at DESC"
        with self._connect() as con:
            return [self._summary(r) for r in con.execute(sql, args).fetchall()]

    def rename(self, rid: str, title: str) -> dict | None:
        with self._connect() as con:
            con.execute("UPDATE recaps SET title = ?, updated_at = ? WHERE id = ?", (title, _now(), rid))
        return self.get(rid)

    def record_score(self, rid: str, score: float) -> dict | None:
        """Store a quiz result (0..1). Keeps the best and the most recent score."""
        score = max(0.0, min(1.0, float(score)))
        with self._connect() as con:
            con.execute(
                "UPDATE recaps SET last_score = ?, best_score = MAX(COALESCE(best_score, 0), ?),"
                " attempts = attempts + 1, updated_at = ? WHERE id = ?",
                (score, score, _now(), rid),
            )
        return self.get(rid)

    def delete(self, rid: str) -> bool:
        with self._connect() as con:
            return con.execute("DELETE FROM recaps WHERE id = ?", (rid,)).rowcount > 0
