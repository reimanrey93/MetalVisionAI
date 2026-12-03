"""Persistent industrial inspection events."""

import json
import sqlite3

from pathlib import Path
from contextlib import closing


class InspectionStorage:

    def __init__(self, db_path):

        self.db_path = Path(db_path)

        self.db_path.parent.mkdir(
            parents=True, exist_ok=True
        )

        self.initialize()

    def connect(self):

        conn = sqlite3.connect(
            self.db_path,
            timeout=30
        )

        conn.row_factory = sqlite3.Row

        return conn

    def initialize(self):

        with closing(self.connect()) as conn:

            conn.execute("PRAGMA journal_mode=WAL")

            conn.execute("""
                CREATE TABLE IF NOT EXISTS inspections (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    source TEXT NOT NULL,
                    image_id TEXT NOT NULL,
                    decision TEXT NOT NULL,
                    detected_classes INTEGER NOT NULL,
                    latency_ms REAL NOT NULL,
                    payload TEXT NOT NULL
                )
            """)

            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_timestamp
                ON inspections(timestamp)
            """)

            conn.commit()

    def insert(self, event):

        with closing(self.connect()) as conn:

            cursor = conn.execute("""
                INSERT INTO inspections (
                    timestamp,
                    source,
                    image_id,
                    decision,
                    detected_classes,
                    latency_ms,
                    payload
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
            """, (
                event["timestamp"],
                event["source"],
                event["image_id"],
                event["decision"],
                event["detected_classes"],
                event["timing"]["total_ms"],
                json.dumps(event)
            ))

            conn.commit()

            return cursor.lastrowid

    def recent(self, limit=50):

        with closing(self.connect()) as conn:

            rows = conn.execute("""
                SELECT id, payload
                FROM inspections
                ORDER BY id DESC
                LIMIT ?
            """, (limit,)).fetchall()

        return [
            {
                **json.loads(row["payload"]),
                "id": row["id"]
            }
            for row in rows
        ]

    def statistics(self):

        with closing(self.connect()) as conn:

            row = conn.execute("""
                SELECT
                    COUNT(*) AS total,
                    SUM(
                        CASE WHEN decision = 'PASS'
                        THEN 1 ELSE 0 END
                    ) AS passed,
                    SUM(
                        CASE WHEN decision = 'REJECT'
                        THEN 1 ELSE 0 END
                    ) AS rejected,
                    AVG(latency_ms) AS mean_latency_ms
                FROM inspections
            """).fetchone()

        total = row["total"]
        passed = row["passed"] or 0
        rejected = row["rejected"] or 0

        return {
            "total": total,
            "passed": passed,
            "rejected": rejected,
            "reject_rate": (
                100.0 * rejected / total
                if total else 0.0
            ),
            "mean_latency_ms":
                row["mean_latency_ms"] or 0.0
        }
