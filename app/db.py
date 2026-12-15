import json
import os
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator


DEFAULT_DB_PATH = Path(__file__).resolve().parent.parent / "data" / "innersight.sqlite3"
DB_PATH = Path(os.getenv("INNERSIGHT_DB_PATH") or DEFAULT_DB_PATH)


@contextmanager
def connect() -> Iterator[sqlite3.Connection]:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DB_PATH, timeout=10)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    try:
        yield connection
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def initialize() -> None:
    with connect() as connection:
        connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS suites (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                task_description TEXT NOT NULL,
                labels_json TEXT NOT NULL,
                rules_json TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS cases (
                id TEXT PRIMARY KEY,
                suite_id TEXT NOT NULL REFERENCES suites(id) ON DELETE CASCADE,
                input TEXT NOT NULL,
                expected_label TEXT,
                source_type TEXT NOT NULL,
                generation_method TEXT,
                validation_status TEXT NOT NULL,
                validation_message TEXT,
                review_status TEXT NOT NULL,
                notes TEXT,
                duplicate_of TEXT REFERENCES cases(id) ON DELETE SET NULL,
                created_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS cases_suite_idx ON cases(suite_id);
            CREATE TABLE IF NOT EXISTS runs (
                id TEXT PRIMARY KEY,
                suite_id TEXT NOT NULL REFERENCES suites(id) ON DELETE CASCADE,
                version INTEGER NOT NULL,
                model_ids_json TEXT NOT NULL,
                labels_json TEXT NOT NULL,
                created_at TEXT NOT NULL,
                UNIQUE(suite_id, version)
            );
            CREATE TABLE IF NOT EXISTS results (
                id TEXT PRIMARY KEY,
                run_id TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
                case_id TEXT NOT NULL REFERENCES cases(id) ON DELETE CASCADE,
                provider TEXT NOT NULL,
                model_id TEXT NOT NULL,
                status TEXT NOT NULL,
                predicted_label TEXT,
                explanation TEXT,
                confidence REAL,
                abstain INTEGER NOT NULL DEFAULT 0,
                latency_ms INTEGER,
                error_message TEXT,
                case_input TEXT NOT NULL,
                expected_label TEXT,
                case_source_type TEXT NOT NULL,
                case_review_status TEXT NOT NULL,
                created_at TEXT NOT NULL,
                UNIQUE(run_id, case_id, model_id)
            );
            """
        )
        migrations = {
            "cases": {
                "validation_message": "TEXT",
            },
            "runs": {
                "labels_json": "TEXT NOT NULL DEFAULT '[]'",
            },
            "results": {
                "case_input": "TEXT NOT NULL DEFAULT ''",
                "expected_label": "TEXT",
                "case_source_type": "TEXT NOT NULL DEFAULT 'manual'",
                "case_review_status": "TEXT NOT NULL DEFAULT 'needs_review'",
            },
        }
        for table, columns in migrations.items():
            existing = {
                row["name"] for row in connection.execute(f"PRAGMA table_info({table})").fetchall()
            }
            for column, definition in columns.items():
                if column not in existing:
                    connection.execute(f"ALTER TABLE {table} ADD COLUMN {column} {definition}")
        connection.execute(
            """
            UPDATE runs
            SET labels_json = (
                SELECT labels_json FROM suites WHERE suites.id = runs.suite_id
            )
            WHERE labels_json = '[]'
            """
        )
        connection.execute(
            """
            UPDATE results
            SET case_input = (SELECT input FROM cases WHERE cases.id = results.case_id),
                expected_label = (SELECT expected_label FROM cases WHERE cases.id = results.case_id),
                case_source_type = (SELECT source_type FROM cases WHERE cases.id = results.case_id),
                case_review_status = (SELECT review_status FROM cases WHERE cases.id = results.case_id)
            WHERE case_input = ''
            """
        )


def decode_json(value: str) -> Any:
    return json.loads(value)


def row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
    return dict(row)
