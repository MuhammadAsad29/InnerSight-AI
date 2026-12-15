import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from app import db


class DatabaseMigrationTests(unittest.TestCase):
    def test_existing_database_gains_run_and_case_snapshots(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "legacy.sqlite3"
            connection = sqlite3.connect(path)
            connection.executescript(
                """
                CREATE TABLE suites (
                    id TEXT PRIMARY KEY, name TEXT NOT NULL, task_description TEXT NOT NULL,
                    labels_json TEXT NOT NULL, rules_json TEXT NOT NULL, created_at TEXT NOT NULL, updated_at TEXT NOT NULL
                );
                CREATE TABLE cases (
                    id TEXT PRIMARY KEY, suite_id TEXT NOT NULL, input TEXT NOT NULL, expected_label TEXT,
                    source_type TEXT NOT NULL, generation_method TEXT, validation_status TEXT NOT NULL,
                    review_status TEXT NOT NULL, notes TEXT, duplicate_of TEXT, created_at TEXT NOT NULL
                );
                CREATE TABLE runs (
                    id TEXT PRIMARY KEY, suite_id TEXT NOT NULL, version INTEGER NOT NULL,
                    model_ids_json TEXT NOT NULL, created_at TEXT NOT NULL
                );
                CREATE TABLE results (
                    id TEXT PRIMARY KEY, run_id TEXT NOT NULL, case_id TEXT NOT NULL,
                    provider TEXT NOT NULL, model_id TEXT NOT NULL, status TEXT NOT NULL,
                    predicted_label TEXT, explanation TEXT, confidence REAL, abstain INTEGER NOT NULL,
                    latency_ms INTEGER, error_message TEXT, created_at TEXT NOT NULL
                );
                INSERT INTO suites VALUES ('suite', 'Old', 'Task', '[\"billing\",\"technical\"]', '{}', 'now', 'now');
                INSERT INTO cases VALUES (
                    'case', 'suite', 'Old case input', 'billing', 'manual', NULL,
                    'valid', 'approved', NULL, NULL, 'now'
                );
                INSERT INTO runs VALUES ('run', 'suite', 1, '[\"v5.3-flash\"]', 'now');
                INSERT INTO results VALUES (
                    'result', 'run', 'case', 'TokenHabor', 'v5.3-flash', 'success',
                    'billing', 'ok', 0.9, 0, 3, NULL, 'now'
                );
                """
            )
            connection.commit()
            connection.close()

            with patch.object(db, "DB_PATH", path):
                db.initialize()
                with db.connect() as migrated:
                    run = migrated.execute("SELECT labels_json FROM runs WHERE id = 'run'").fetchone()
                    result = migrated.execute(
                        "SELECT case_input, expected_label, case_source_type, case_review_status FROM results WHERE id = 'result'"
                    ).fetchone()
                    case_columns = {row["name"] for row in migrated.execute("PRAGMA table_info(cases)")}

            self.assertEqual(run["labels_json"], '["billing","technical"]')
            self.assertEqual(tuple(result), ("Old case input", "billing", "manual", "approved"))
            self.assertIn("validation_message", case_columns)


if __name__ == "__main__":
    unittest.main()
