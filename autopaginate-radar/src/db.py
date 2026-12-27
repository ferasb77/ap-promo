"""SQLite persistence layer for AutoPaginate Radar."""

from __future__ import annotations

import sqlite3
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

VALID_STATUSES = {"pending", "posted", "skipped", "ignored"}


class RadarDB:
    """Thread-safe SQLite store configured in WAL mode for concurrent access."""

    def __init__(self, db_path: str | Path = "data/radar.db") -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(
            str(self.db_path),
            check_same_thread=False,
            timeout=15.0,
        )
        self._conn.row_factory = sqlite3.Row
        self._configure_and_init()

    def _configure_and_init(self) -> None:
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA busy_timeout=15000;")
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS leads (
                    id TEXT PRIMARY KEY,
                    source TEXT NOT NULL,
                    community TEXT NOT NULL,
                    title TEXT NOT NULL,
                    url TEXT NOT NULL,
                    body TEXT DEFAULT '',
                    intent_score INTEGER NOT NULL DEFAULT 0,
                    match_reason TEXT DEFAULT '',
                    draft_reply TEXT DEFAULT '',
                    status TEXT NOT NULL DEFAULT 'pending',
                    created_at TEXT NOT NULL
                )
                """
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_leads_status_score "
                "ON leads (status, intent_score DESC, created_at DESC)"
            )
            self._conn.commit()

    def exists(self, lead_id: str) -> bool:
        """Return True if a lead with the given ID already exists."""
        with self._lock:
            row = self._conn.execute(
                "SELECT 1 FROM leads WHERE id = ? LIMIT 1",
                (lead_id,),
            ).fetchone()
            return row is not None

    def save_lead(self, lead: dict[str, Any]) -> None:
        """Insert or update a lead record."""
        created_at = lead.get("created_at") or datetime.now(UTC).isoformat()
        status = lead.get("status", "pending")
        if status not in VALID_STATUSES:
            raise ValueError(f"Invalid status '{status}'. Must be one of {sorted(VALID_STATUSES)}.")

        with self._lock:
            self._conn.execute(
                """
                INSERT INTO leads (
                    id, source, community, title, url, body,
                    intent_score, match_reason, draft_reply, status, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    source = excluded.source,
                    community = excluded.community,
                    title = excluded.title,
                    url = excluded.url,
                    body = excluded.body,
                    intent_score = excluded.intent_score,
                    match_reason = excluded.match_reason,
                    draft_reply = excluded.draft_reply,
                    status = excluded.status,
                    created_at = excluded.created_at
                """,
                (
                    str(lead["id"]),
                    str(lead.get("source", "")),
                    str(lead.get("community", "")),
                    str(lead.get("title", "")),
                    str(lead.get("url", "")),
                    str(lead.get("body", "")),
                    int(lead.get("intent_score", 0)),
                    str(lead.get("match_reason", "")),
                    str(lead.get("draft_reply", "")),
                    status,
                    str(created_at),
                ),
            )
            self._conn.commit()

    def update_status(self, lead_id: str, status: str) -> None:
        """Update the review status of a lead."""
        if status not in VALID_STATUSES:
            raise ValueError(f"Invalid status '{status}'. Must be one of {sorted(VALID_STATUSES)}.")
        with self._lock:
            self._conn.execute(
                "UPDATE leads SET status = ? WHERE id = ?",
                (status, lead_id),
            )
            self._conn.commit()

    def update_draft(self, lead_id: str, draft_reply: str) -> None:
        """Update the editable draft reply for a lead."""
        with self._lock:
            self._conn.execute(
                "UPDATE leads SET draft_reply = ? WHERE id = ?",
                (draft_reply, lead_id),
            )
            self._conn.commit()

    def list_leads(
        self,
        status: str | None = None,
        min_score: int = 0,
    ) -> list[dict[str, Any]]:
        """List leads filtered by optional status and minimum intent score."""
        query = "SELECT * FROM leads WHERE intent_score >= ?"
        params: list[Any] = [int(min_score)]

        if status and status != "all":
            query += " AND status = ?"
            params.append(status)

        query += " ORDER BY intent_score DESC, created_at DESC"

        with self._lock:
            rows = self._conn.execute(query, params).fetchall()
            return [dict(row) for row in rows]

    def get_metrics(self) -> dict[str, int]:
        """Return aggregate counts across all lead statuses."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT status, COUNT(*) AS cnt FROM leads GROUP BY status"
            ).fetchall()

        counts = {
            "total": 0,
            "pending": 0,
            "posted": 0,
            "skipped": 0,
            "ignored": 0,
        }
        for row in rows:
            status = row["status"]
            cnt = int(row["cnt"])
            counts["total"] += cnt
            if status in counts:
                counts[status] = cnt
        return counts

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        with self._lock:
            self._conn.close()
