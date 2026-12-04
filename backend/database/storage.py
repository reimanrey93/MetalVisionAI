"""Persistent model-aware industrial inspection events."""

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
                    payload TEXT NOT NULL,
                    model_id TEXT NOT NULL DEFAULT 'unet'
                )
            """)

            columns = {
                row["name"]
                for row in conn.execute(
                    "PRAGMA table_info(inspections)"
                )
            }

            if "model_id" not in columns:

                conn.execute("""
                    ALTER TABLE inspections
                    ADD COLUMN model_id
                    TEXT NOT NULL DEFAULT 'unet'
                """)

            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_timestamp
                ON inspections(timestamp)
            """)

            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_model_id
                ON inspections(model_id, id)
            """)

            conn.commit()

    def insert(self, event):

        model_id = event.get("model_id", "unet")

        with closing(self.connect()) as conn:

            cursor = conn.execute("""
                INSERT INTO inspections (
                    timestamp,
                    source,
                    image_id,
                    decision,
                    detected_classes,
                    latency_ms,
                    payload,
                    model_id
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                event["timestamp"],
                event["source"],
                event["image_id"],
                event["decision"],
                event["detected_classes"],
                event["timing"]["total_ms"],
                json.dumps(event),
                model_id
            ))

            conn.commit()

            return cursor.lastrowid

    def recent(self, limit=50, model_id=None):

        query = """
            SELECT id, payload, model_id
            FROM inspections
        """

        params = []

        if model_id is not None:
            query += " WHERE model_id = ?"
            params.append(model_id)

        query += " ORDER BY id DESC LIMIT ?"
        params.append(limit)

        with closing(self.connect()) as conn:

            rows = conn.execute(
                query, params
            ).fetchall()

        return [
            {
                **json.loads(row["payload"]),
                "id": row["id"],
                "model_id": row["model_id"]
            }
            for row in rows
        ]

    def statistics(self, model_id=None):

        query = """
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
        """

        params = []

        if model_id is not None:
            query += " WHERE model_id = ?"
            params.append(model_id)

        with closing(self.connect()) as conn:

            row = conn.execute(
                query, params
            ).fetchone()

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
