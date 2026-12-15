import csv
import io
import json
import logging
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import ValidationError

from app import db
from app.logic import (
    calculate_metrics,
    disagreement_rate,
    majority_consensus,
    normalized_input,
    synthetic_cases,
    validate_case,
)
from app.providers import (
    ProviderFailure,
    predict,
    provider_catalog,
    provider_for_model,
)
from app.schemas import (
    CaseCreate,
    CaseReview,
    CaseUpdate,
    EvaluationRequest,
    GenerationRequest,
    SuiteCreate,
    SuiteUpdate,
)


ROOT = Path(__file__).resolve().parent.parent
MAX_IMPORT_BYTES = 2 * 1024 * 1024
MAX_IMPORT_CASES = 500
INPUT_COLUMNS = ("input", "text", "query", "message", "utterance", "sentence", "request")
LABEL_COLUMNS = ("expected_label", "label", "category", "intent", "topic")
logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger("innersight")


@asynccontextmanager
async def lifespan(_: FastAPI):
    load_dotenv(ROOT / ".env")
    db.initialize()
    yield


app = FastAPI(title="InnerSight AI", version="1.0.0", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=ROOT / "static"), name="static")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _get_suite(suite_id: str) -> dict[str, Any]:
    with db.connect() as connection:
        row = connection.execute("SELECT * FROM suites WHERE id = ?", (suite_id,)).fetchone()
    if row is None:
        raise HTTPException(status_code=404, detail="Test suite not found.")
    suite = dict(row)
    suite["labels"] = json.loads(suite.pop("labels_json"))
    suite["validation_rules"] = json.loads(suite.pop("rules_json"))
    return suite


def _case_dict(row: Any) -> dict[str, Any]:
    return dict(row)


def _canonical_label(label: str | None, labels: list[str]) -> str | None:
    if label is None:
        return None
    cleaned = label.strip()
    return next((allowed for allowed in labels if allowed.casefold() == cleaned.casefold()), cleaned)


def _run_detail(run_id: str) -> dict[str, Any]:
    with db.connect() as connection:
        run = connection.execute("SELECT * FROM runs WHERE id = ?", (run_id,)).fetchone()
        if run is None:
            raise HTTPException(status_code=404, detail="Evaluation run not found.")
        rows = connection.execute(
            "SELECT * FROM results WHERE run_id = ? ORDER BY case_id, model_id",
            (run_id,),
        ).fetchall()
    results = [dict(row) for row in rows]
    labels = json.loads(run["labels_json"])
    model_ids = json.loads(run["model_ids_json"])
    model_summaries: dict[str, Any] = {}
    for model_id in model_ids:
        model_results = [row for row in results if row["model_id"] == model_id]
        provider_name = model_results[0]["provider"] if model_results else provider_for_model(model_id).name
        model_summaries[model_id] = {
            "provider": provider_name,
            "metrics": calculate_metrics(model_results, labels),
        }
    by_case: dict[str, list[dict[str, Any]]] = {}
    for row in results:
        by_case.setdefault(row["case_id"], []).append(row)
    case_summaries = []
    for case_id, case_results in by_case.items():
        consensus = majority_consensus(case_results)
        first = case_results[0]
        case_summaries.append(
            {
                "case_id": case_id,
                "input": first["case_input"],
                "expected_label": first["expected_label"],
                "source_type": first["case_source_type"],
                "review_status": first["case_review_status"],
                "consensus": consensus,
                "results": case_results,
            }
        )
    return {
        "id": run["id"],
        "suite_id": run["suite_id"],
        "version": run["version"],
        "model_ids": model_ids,
        "created_at": run["created_at"],
        "models": model_summaries,
        "disagreement": disagreement_rate(by_case),
        "cases": case_summaries,
    }


def _csv_safe(value: Any) -> str:
    text = "" if value is None else str(value)
    if text.lstrip(" \t\r\n").startswith(("=", "+", "-", "@")):
        return "'" + text
    return text


def _import_records(content: bytes, content_type: str) -> list[tuple[int, dict[str, Any]]]:
    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise HTTPException(status_code=422, detail="File must be UTF-8 encoded CSV or JSON.") from None

    if content_type == "application/json" or text.lstrip().startswith(("[", "{")):
        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            raise HTTPException(status_code=422, detail="JSON file is malformed.") from None
        if isinstance(data, dict):
            data = data.get("cases", data.get("data"))
        if not isinstance(data, list):
            raise HTTPException(status_code=422, detail="JSON must contain a list of cases or a cases/data list.")
        if not data:
            raise HTTPException(status_code=422, detail="The file contains no case records.")
        return [
            (index, record if isinstance(record, dict) else {})
            for index, record in enumerate(data, start=1)
        ]

    if content_type not in {"text/csv", "application/csv", "text/plain", ""}:
        raise HTTPException(status_code=415, detail="Upload a UTF-8 CSV or JSON file.")
    reader = csv.DictReader(io.StringIO(text, newline=""))
    if not reader.fieldnames:
        raise HTTPException(status_code=422, detail="CSV file must have a header row.")
    normalized_headers = {
        header.strip().casefold()
        for header in reader.fieldnames
        if isinstance(header, str)
    }
    if not normalized_headers.intersection(INPUT_COLUMNS):
        raise HTTPException(status_code=422, detail="CSV needs an input/text/query/message column.")
    records = []
    try:
        for row in reader:
            if row and any(value and value.strip() for value in row.values() if isinstance(value, str)):
                records.append((reader.line_num, row))
    except csv.Error:
        raise HTTPException(status_code=422, detail="CSV could not be parsed; check its quoting and column layout.") from None
    if not records:
        raise HTTPException(status_code=422, detail="The file contains no case records.")
    return records


def _import_value(record: dict[str, Any], columns: tuple[str, ...]) -> Any:
    normalized = {
        key.strip().casefold(): value
        for key, value in record.items()
        if isinstance(key, str)
    }
    for column in columns:
        if column in normalized:
            return normalized[column]
    return None


@app.get("/")
def home() -> FileResponse:
    return FileResponse(ROOT / "static" / "index.html")


@app.get("/api/config")
def config() -> dict[str, Any]:
    return {"providers": provider_catalog()}


@app.get("/api/cases/import-template.csv")
def import_template() -> Response:
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(["input", "expected_label", "source_type", "notes"])
    writer.writerow(["My order arrived damaged and I need a replacement.", "shipping", "manual", "Review the label before approval."])
    writer.writerow(["I was charged twice for my subscription.", "billing", "manual", ""])
    return Response(
        output.getvalue(),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=innersight-import-template.csv"},
    )


@app.get("/api/suites")
def list_suites() -> list[dict[str, Any]]:
    with db.connect() as connection:
        rows = connection.execute(
            """
            SELECT s.*, COUNT(c.id) AS case_count
            FROM suites s LEFT JOIN cases c ON c.suite_id = s.id
            GROUP BY s.id ORDER BY s.updated_at DESC
            """
        ).fetchall()
    result = []
    for row in rows:
        item = dict(row)
        item["labels"] = json.loads(item.pop("labels_json"))
        item["validation_rules"] = json.loads(item.pop("rules_json"))
        result.append(item)
    return result


@app.post("/api/suites", status_code=201)
def create_suite(payload: SuiteCreate) -> dict[str, Any]:
    now = _now()
    suite_id = str(uuid.uuid4())
    with db.connect() as connection:
        connection.execute(
            "INSERT INTO suites VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                suite_id,
                payload.name,
                payload.task_description,
                json.dumps(payload.labels),
                json.dumps(payload.validation_rules),
                now,
                now,
            ),
        )
    return _get_suite(suite_id)


@app.get("/api/suites/{suite_id}")
def get_suite(suite_id: str) -> dict[str, Any]:
    suite = _get_suite(suite_id)
    with db.connect() as connection:
        rows = connection.execute(
            "SELECT * FROM cases WHERE suite_id = ? ORDER BY created_at DESC",
            (suite_id,),
        ).fetchall()
        runs = connection.execute(
            "SELECT id, version, model_ids_json, created_at FROM runs WHERE suite_id = ? ORDER BY version DESC",
            (suite_id,),
        ).fetchall()
    suite["cases"] = [_case_dict(row) for row in rows]
    suite["runs"] = [
        {
            "id": row["id"],
            "version": row["version"],
            "model_ids": json.loads(row["model_ids_json"]),
            "created_at": row["created_at"],
        }
        for row in runs
    ]
    return suite


@app.patch("/api/suites/{suite_id}")
def update_suite(suite_id: str, payload: SuiteUpdate) -> dict[str, Any]:
    suite = _get_suite(suite_id)
    changes = payload.model_dump(exclude_unset=True)
    if not changes:
        return suite
    if "name" in changes:
        changes["name"] = changes["name"].strip()
    if "task_description" in changes:
        changes["task_description"] = changes["task_description"].strip()
    if "labels" in changes:
        labels = [label.strip() for label in changes["labels"]]
        if any(not label for label in labels) or len({label.casefold() for label in labels}) != len(labels):
            raise HTTPException(status_code=422, detail="Labels must be non-empty and unique.")
        changes["labels"] = labels
    labels = changes.get("labels", suite["labels"])
    rules = changes.get("validation_rules", suite["validation_rules"])
    column_map = {"name": "name", "task_description": "task_description"}
    assignments = []
    values: list[Any] = []
    for field in ("name", "task_description"):
        if field in changes:
            assignments.append(f"{column_map[field]} = ?")
            values.append(changes[field])
    if "labels" in changes:
        assignments.append("labels_json = ?")
        values.append(json.dumps(labels))
    if "validation_rules" in changes:
        assignments.append("rules_json = ?")
        values.append(json.dumps(rules))
    assignments.append("updated_at = ?")
    values.extend([_now(), suite_id])
    with db.connect() as connection:
        connection.execute(f"UPDATE suites SET {', '.join(assignments)} WHERE id = ?", values)
        if "labels" in changes or "validation_rules" in changes:
            case_rows = connection.execute("SELECT * FROM cases WHERE suite_id = ?", (suite_id,)).fetchall()
            for case in case_rows:
                status, message = validate_case(case["input"], case["expected_label"], labels, rules)
                connection.execute(
                    "UPDATE cases SET validation_status = ?, validation_message = ?, review_status = 'needs_review' WHERE id = ?",
                    (status, message, case["id"]),
                )
    return _get_suite(suite_id)


@app.post("/api/suites/{suite_id}/cases", status_code=201)
def create_case(suite_id: str, payload: CaseCreate) -> dict[str, Any]:
    suite = _get_suite(suite_id)
    normalized = normalized_input(payload.input)
    expected_label = _canonical_label(payload.expected_label, suite["labels"])
    with db.connect() as connection:
        existing = connection.execute(
            "SELECT id, input FROM cases WHERE suite_id = ?",
            (suite_id,),
        ).fetchall()
        duplicate = next((row["id"] for row in existing if normalized_input(row["input"]) == normalized), None)
        status, message = validate_case(
            payload.input,
            expected_label,
            suite["labels"],
            suite["validation_rules"],
        )
        if duplicate:
            status, message = "needs_review", f"Duplicate of case {duplicate}."
        case_id = str(uuid.uuid4())
        now = _now()
        connection.execute(
            """
            INSERT INTO cases (
                id, suite_id, input, expected_label, source_type, generation_method,
                validation_status, validation_message, review_status, notes, duplicate_of, created_at
            ) VALUES (?, ?, ?, ?, ?, NULL, ?, ?, 'needs_review', ?, ?, ?)
            """,
            (
                case_id,
                suite_id,
                payload.input.strip(),
                expected_label,
                payload.source_type.strip(),
                status,
                message,
                payload.notes or message,
                duplicate,
                now,
            ),
        )
        result = connection.execute("SELECT * FROM cases WHERE id = ?", (case_id,)).fetchone()
    return _case_dict(result)


@app.post("/api/suites/{suite_id}/cases/import", status_code=201)
async def import_cases(suite_id: str, request: Request) -> dict[str, Any]:
    suite = _get_suite(suite_id)
    chunks = []
    size = 0
    async for chunk in request.stream():
        size += len(chunk)
        if size > MAX_IMPORT_BYTES:
            raise HTTPException(status_code=413, detail="Import files must be 2 MB or smaller.")
        chunks.append(chunk)
    content = b"".join(chunks)
    content_type = request.headers.get("content-type", "").split(";", 1)[0].strip().casefold()
    records = _import_records(content, content_type)
    if len(records) > MAX_IMPORT_CASES:
        raise HTTPException(status_code=413, detail="Import at most 500 cases per file.")

    now = _now()
    errors: list[dict[str, Any]] = []
    imported = 0
    duplicate_count = 0
    invalid_count = 0
    with db.connect() as connection:
        existing = connection.execute(
            "SELECT id, input FROM cases WHERE suite_id = ?",
            (suite_id,),
        ).fetchall()
        seen = {normalized_input(row["input"]): row["id"] for row in existing}
        for row_number, record in records:
            if not record:
                errors.append({"row": row_number, "error": "Each case row must be an object."})
                continue
            input_value = _import_value(record, INPUT_COLUMNS)
            label_value = _import_value(record, LABEL_COLUMNS)
            source_value = _import_value(record, ("source_type",))
            notes_value = _import_value(record, ("notes",))
            method_value = _import_value(record, ("generation_method",))
            payload = {
                "input": input_value,
                "expected_label": label_value.strip() or None if isinstance(label_value, str) else label_value,
                "source_type": source_value.strip() if isinstance(source_value, str) and source_value.strip() else "manual",
                "notes": notes_value.strip() or None if isinstance(notes_value, str) else notes_value,
            }
            try:
                case_payload = CaseCreate.model_validate(payload)
                if method_value is not None and (
                    not isinstance(method_value, str) or len(method_value) > 200
                ):
                    raise ValueError("generation_method must be text no longer than 200 characters.")
            except (ValidationError, ValueError) as error:
                if isinstance(error, ValidationError):
                    message = "; ".join(item["msg"] for item in error.errors(include_input=False))
                else:
                    message = str(error)
                errors.append({"row": row_number, "error": message})
                continue

            text = case_payload.input.strip()
            expected_label = _canonical_label(case_payload.expected_label, suite["labels"])
            status, validation_message = validate_case(
                text,
                expected_label,
                suite["labels"],
                suite["validation_rules"],
            )
            if status == "invalid":
                invalid_count += 1
            duplicate = seen.get(normalized_input(text))
            if duplicate:
                if status != "invalid":
                    status = "needs_review"
                    validation_message = f"Duplicate of case {duplicate}."
                duplicate_count += 1
            case_id = str(uuid.uuid4())
            connection.execute(
                """
                INSERT INTO cases (
                    id, suite_id, input, expected_label, source_type, generation_method,
                    validation_status, validation_message, review_status, notes, duplicate_of, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'needs_review', ?, ?, ?)
                """,
                (
                    case_id,
                    suite_id,
                    text,
                    expected_label,
                    case_payload.source_type,
                    method_value.strip() if isinstance(method_value, str) and method_value.strip() else None,
                    status,
                    validation_message,
                    case_payload.notes,
                    duplicate,
                    now,
                ),
            )
            seen.setdefault(normalized_input(text), case_id)
            imported += 1
        if imported:
            connection.execute("UPDATE suites SET updated_at = ? WHERE id = ?", (now, suite_id))
    return {
        "imported": imported,
        "duplicates": duplicate_count,
        "invalid": invalid_count,
        "rejected": len(errors),
        "errors": errors,
        "message": "Imported cases are marked Needs Review until you approve them.",
    }


@app.post("/api/suites/{suite_id}/generate", status_code=201)
def generate_cases(suite_id: str, payload: GenerationRequest) -> dict[str, Any]:
    suite = _get_suite(suite_id)
    proposed = synthetic_cases(suite["labels"], payload.per_label)
    now = _now()
    added: list[dict[str, Any]] = []
    with db.connect() as connection:
        existing = connection.execute(
            "SELECT id, input FROM cases WHERE suite_id = ?",
            (suite_id,),
        ).fetchall()
        seen = {normalized_input(row["input"]): row["id"] for row in existing}
        for item in proposed:
            case_id = str(uuid.uuid4())
            text = item["input"]
            status, message = validate_case(
                text,
                item["expected_label"],
                suite["labels"],
                suite["validation_rules"],
                ambiguous=item["ambiguous"],
            )
            duplicate = seen.get(normalized_input(text))
            notes = item["notes"]
            if duplicate:
                status = "needs_review"
                notes += f" Duplicate of case {duplicate}."
                message = f"Duplicate of case {duplicate}."
            elif message:
                notes += f" {message}"
            connection.execute(
                """
                INSERT INTO cases (
                    id, suite_id, input, expected_label, source_type, generation_method,
                    validation_status, validation_message, review_status, notes, duplicate_of, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'needs_review', ?, ?, ?)
                """,
                (
                    case_id,
                    suite_id,
                    text,
                    item["expected_label"],
                    item["source_type"],
                    item["generation_method"],
                    status,
                    message,
                    notes,
                    duplicate,
                    now,
                ),
            )
            seen.setdefault(normalized_input(text), case_id)
            row = connection.execute("SELECT * FROM cases WHERE id = ?", (case_id,)).fetchone()
            added.append(_case_dict(row))
        connection.execute("UPDATE suites SET updated_at = ? WHERE id = ?", (now, suite_id))
    return {"created": len(added), "cases": added}


@app.patch("/api/cases/{case_id}")
def update_case(case_id: str, payload: CaseUpdate) -> dict[str, Any]:
    changes = payload.model_dump(exclude_unset=True)
    with db.connect() as connection:
        row = connection.execute(
            "SELECT c.*, s.labels_json, s.rules_json FROM cases c JOIN suites s ON s.id = c.suite_id WHERE c.id = ?",
            (case_id,),
        ).fetchone()
        if row is None:
            raise HTTPException(status_code=404, detail="Test case not found.")
        if not changes:
            return _case_dict(row)
        text = changes.get("input", row["input"]).strip()
        labels = json.loads(row["labels_json"])
        expected = _canonical_label(changes.get("expected_label", row["expected_label"]), labels)
        notes = changes.get("notes", row["notes"])
        rules = json.loads(row["rules_json"])
        other_cases = connection.execute(
            "SELECT id, input FROM cases WHERE suite_id = ? AND id != ?",
            (row["suite_id"], case_id),
        ).fetchall()
        duplicate_row = next(
            (candidate for candidate in other_cases if normalized_input(candidate["input"]) == normalized_input(text)),
            None,
        )
        status, message = validate_case(text, expected, labels, rules)
        duplicate = duplicate_row["id"] if duplicate_row else None
        if duplicate:
            status = "needs_review"
            message = f"Duplicate of case {duplicate}."
        if message and not notes:
            notes = message
        connection.execute(
            """
            UPDATE cases SET input = ?, expected_label = ?, notes = ?, validation_status = ?,
                validation_message = ?, review_status = 'needs_review', duplicate_of = ?
            WHERE id = ?
            """,
            (text, expected, notes, status, message, duplicate, case_id),
        )
        updated = connection.execute("SELECT * FROM cases WHERE id = ?", (case_id,)).fetchone()
    return _case_dict(updated)


@app.post("/api/cases/{case_id}/review")
def review_case(case_id: str, payload: CaseReview) -> dict[str, Any]:
    with db.connect() as connection:
        row = connection.execute("SELECT * FROM cases WHERE id = ?", (case_id,)).fetchone()
        if row is None:
            raise HTTPException(status_code=404, detail="Test case not found.")
        if payload.status == "approved":
            if row["validation_status"] == "invalid":
                reason = row["validation_message"] or "Fix its validation errors."
                raise HTTPException(status_code=409, detail=f"Cannot approve this case: {reason}")
            if row["expected_label"] is None:
                raise HTTPException(status_code=409, detail="Cannot approve this case: add and verify an expected label first.")
            if row["duplicate_of"]:
                duplicate = connection.execute(
                    "SELECT * FROM cases WHERE id = ? AND suite_id = ?",
                    (row["duplicate_of"], row["suite_id"]),
                ).fetchone()
                if duplicate is None or normalized_input(duplicate["input"]) != normalized_input(row["input"]):
                    raise HTTPException(status_code=409, detail="This duplicate link is no longer valid. Edit the case and try again.")
                if (
                    duplicate["expected_label"] is not None
                    and duplicate["expected_label"].casefold() != row["expected_label"].casefold()
                ):
                    raise HTTPException(
                        status_code=409,
                        detail="This duplicate has a different expected label. Resolve the label conflict by editing the case before approval.",
                    )
                suite = _get_suite(row["suite_id"])
                validation_status, validation_message = validate_case(
                    row["input"],
                    row["expected_label"],
                    suite["labels"],
                    suite["validation_rules"],
                )
                if validation_status == "invalid":
                    raise HTTPException(
                        status_code=409,
                        detail=f"Cannot approve this case: {validation_message or 'Fix its validation errors.'}",
                    )
                connection.execute(
                    """
                    UPDATE cases
                    SET duplicate_of = NULL, validation_status = ?, validation_message = ?
                    WHERE id = ?
                    """,
                    (validation_status, validation_message, case_id),
                )
                duplicate_message = f"Duplicate of case {case_id}."
                connection.execute(
                    """
                    UPDATE cases
                    SET duplicate_of = ?, validation_status = 'needs_review',
                        validation_message = ?, review_status = 'needs_review'
                    WHERE id = ?
                    """,
                    (case_id, duplicate_message, duplicate["id"]),
                )
                connection.execute(
                    """
                    UPDATE cases
                    SET duplicate_of = ?, validation_status = 'needs_review',
                        validation_message = ?, review_status = 'needs_review'
                    WHERE suite_id = ? AND duplicate_of = ? AND id != ?
                    """,
                    (case_id, duplicate_message, row["suite_id"], duplicate["id"], case_id),
                )
        connection.execute(
            "UPDATE cases SET review_status = ? WHERE id = ?",
            (payload.status, case_id),
        )
        updated = connection.execute("SELECT * FROM cases WHERE id = ?", (case_id,)).fetchone()
    return _case_dict(updated)


@app.post("/api/suites/{suite_id}/runs", status_code=201)
async def create_run(suite_id: str, payload: EvaluationRequest) -> dict[str, Any]:
    suite = _get_suite(suite_id)
    if len(set(payload.model_ids)) != len(payload.model_ids):
        raise HTTPException(status_code=422, detail="Select each model only once.")
    try:
        for model_id in payload.model_ids:
            provider_for_model(model_id)
    except ProviderFailure as error:
        raise HTTPException(status_code=422, detail=str(error)) from None
    with db.connect() as connection:
        cases = connection.execute(
            "SELECT * FROM cases WHERE suite_id = ? AND review_status = 'approved' AND duplicate_of IS NULL ORDER BY created_at, id",
            (suite_id,),
        ).fetchall()
        if not cases:
            raise HTTPException(status_code=409, detail="Approve at least one valid test case before running an evaluation.")
        version = connection.execute(
            "SELECT COALESCE(MAX(version), 0) + 1 AS next_version FROM runs WHERE suite_id = ?",
            (suite_id,),
        ).fetchone()["next_version"]
        run_id = str(uuid.uuid4())
        now = _now()
        connection.execute(
            "INSERT INTO runs (id, suite_id, version, model_ids_json, labels_json, created_at) VALUES (?, ?, ?, ?, ?, ?)",
            (run_id, suite_id, version, json.dumps(payload.model_ids), json.dumps(suite["labels"]), now),
        )
    for case in cases:
        for model_id in payload.model_ids:
            provider = provider_for_model(model_id)
            status = "success"
            prediction: dict[str, Any] = {}
            error_message = None
            started = datetime.now(timezone.utc)
            latency = None
            try:
                result, latency = await predict(
                    model_id,
                    task_description=suite["task_description"],
                    labels=suite["labels"],
                    case_input=case["input"],
                )
                prediction = result.model_dump()
            except ProviderFailure as error:
                status = "invalid_response" if error.invalid_response else "api_error"
                error_message = str(error)
                if error.attempted:
                    latency = int((datetime.now(timezone.utc) - started).total_seconds() * 1000)
                logger.warning("Evaluation request failed: provider=%s model=%s status=%s", provider.name, model_id, status)
            with db.connect() as connection:
                connection.execute(
                    """
                    INSERT INTO results (
                        id, run_id, case_id, provider, model_id, status, predicted_label,
                        explanation, confidence, abstain, latency_ms, error_message,
                        case_input, expected_label, case_source_type, case_review_status, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        str(uuid.uuid4()),
                        run_id,
                        case["id"],
                        provider.name,
                        model_id,
                        status,
                        prediction.get("predicted_label"),
                        prediction.get("explanation"),
                        prediction.get("confidence"),
                        int(bool(prediction.get("abstain", False))),
                        latency,
                        error_message,
                        case["input"],
                        case["expected_label"],
                        case["source_type"],
                        case["review_status"],
                        _now(),
                    ),
                )
    return _run_detail(run_id)


@app.get("/api/suites/{suite_id}/runs")
def list_runs(suite_id: str) -> list[dict[str, Any]]:
    _get_suite(suite_id)
    with db.connect() as connection:
        runs = connection.execute(
            "SELECT id, version, model_ids_json, created_at FROM runs WHERE suite_id = ? ORDER BY version DESC",
            (suite_id,),
        ).fetchall()
    return [
        {
            "id": row["id"],
            "version": row["version"],
            "model_ids": json.loads(row["model_ids_json"]),
            "created_at": row["created_at"],
        }
        for row in runs
    ]


@app.get("/api/runs/{run_id}")
def get_run(run_id: str) -> dict[str, Any]:
    return _run_detail(run_id)


@app.get("/api/suites/{suite_id}/export")
def export_suite(suite_id: str, format: str = Query(default="json", pattern="^(json|csv)$")) -> Response:
    suite = get_suite(suite_id)
    rows = suite["cases"]
    if format == "json":
        payload = json.dumps({"suite": {key: value for key, value in suite.items() if key != "cases"}, "cases": rows}, ensure_ascii=False, indent=2)
        return Response(payload, media_type="application/json", headers={"Content-Disposition": "attachment; filename=innersight-cases.json"})
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(["case_id", "input", "expected_label", "source_type", "generation_method", "validation_status", "review_status", "notes"])
    for row in rows:
        writer.writerow([_csv_safe(row.get(key)) for key in ("id", "input", "expected_label", "source_type", "generation_method", "validation_status", "review_status", "notes")])
    return Response(output.getvalue(), media_type="text/csv", headers={"Content-Disposition": "attachment; filename=innersight-cases.csv"})


@app.get("/api/runs/{run_id}/export")
def export_run(run_id: str, format: str = Query(default="json", pattern="^(json|csv)$")) -> Response:
    run = _run_detail(run_id)
    if format == "json":
        return Response(json.dumps(run, ensure_ascii=False, indent=2), media_type="application/json", headers={"Content-Disposition": "attachment; filename=innersight-run.json"})
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(["case_id", "input", "expected_label", "source_type", "provider", "model_id", "status", "predicted_label", "explanation", "confidence", "abstain", "latency_ms", "error_message"])
    for case in run["cases"]:
        for result in case["results"]:
            writer.writerow(
                [
                    _csv_safe(case["case_id"]),
                    _csv_safe(case["input"]),
                    _csv_safe(case["expected_label"]),
                    _csv_safe(case["source_type"]),
                    _csv_safe(result["provider"]),
                    _csv_safe(result["model_id"]),
                    _csv_safe(result["status"]),
                    _csv_safe(result["predicted_label"]),
                    _csv_safe(result["explanation"]),
                    result["confidence"],
                    result["abstain"],
                    result["latency_ms"],
                    _csv_safe(result["error_message"]),
                ]
            )
    return Response(output.getvalue(), media_type="text/csv", headers={"Content-Disposition": "attachment; filename=innersight-run.csv"})
