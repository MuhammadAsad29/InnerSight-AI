import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient

from app import db
from app.main import app
from app.schemas import Prediction


MODEL_ID = "mistral-small-latest"
OPENROUTER_MODEL_ID = "openrouter/free"
LEGACY_OPENROUTER_MODEL_IDS = (
    "meta/muse-ember-1.1:free",
    "antdigital/lingdt-decision-fast-1.0:free",
)
SECRET_MARKER = "test-key-must-not-leak"


class ApiTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db_patch = patch.object(db, "DB_PATH", Path(self.temp_dir.name) / "test.sqlite3")
        self.db_patch.start()
        self.env_patch = patch.dict(os.environ, {"Mistral_API_Key": SECRET_MARKER}, clear=False)
        self.env_patch.start()
        self.client = TestClient(app)
        self.client.__enter__()

    def tearDown(self):
        self.client.__exit__(None, None, None)
        self.env_patch.stop()
        self.db_patch.stop()
        self.temp_dir.cleanup()

    def create_suite(self):
        response = self.client.post(
            "/api/suites",
            json={
                "name": "Support triage",
                "task_description": "Classify support requests.",
                "labels": ["billing", "technical"],
            },
        )
        self.assertEqual(response.status_code, 201, response.text)
        return response.json()

    def add_case(self, suite_id, text="Please help with my billing invoice.", label="billing"):
        response = self.client.post(
            f"/api/suites/{suite_id}/cases",
            json={"input": text, "expected_label": label},
        )
        self.assertEqual(response.status_code, 201, response.text)
        return response.json()

    def test_csv_import_accepts_common_headers_flags_duplicates_and_keeps_cases_unapproved(self):
        suite = self.create_suite()
        existing = self.add_case(suite["id"], text="I got charged twice.", label="billing")
        csv_content = (
            "text,label,notes\n"
            "\"I got charged, twice!\",billing,duplicate of an existing case\n"
            "The application crashes,TECHNICAL,second label\n"
            "I got charged twice,billing,duplicate within this upload\n"
            "A query with no matching category,other,unmapped label\n"
            ",billing,blank input\n"
        )
        response = self.client.post(
            f"/api/suites/{suite['id']}/cases/import",
            content=csv_content,
            headers={"Content-Type": "text/csv"},
        )
        self.assertEqual(response.status_code, 201, response.text)
        summary = response.json()
        self.assertEqual(summary["imported"], 4)
        self.assertEqual(summary["duplicates"], 2)
        self.assertEqual(summary["invalid"], 1)
        self.assertEqual(summary["rejected"], 1)

        imported_suite = self.client.get(f"/api/suites/{suite['id']}").json()
        imported = [case for case in imported_suite["cases"] if case["id"] != existing["id"]]
        self.assertEqual(len(imported), 4)
        self.assertTrue(all(case["review_status"] == "needs_review" for case in imported))
        self.assertEqual(sum(case["validation_status"] == "invalid" for case in imported), 1)
        self.assertEqual(
            next(case["expected_label"] for case in imported if case["input"] == "The application crashes"),
            "technical",
        )
        self.assertEqual(sum(case["duplicate_of"] is not None for case in imported), 2)

    def test_json_import_accepts_export_shape_and_template_download(self):
        suite = self.create_suite()
        response = self.client.post(
            f"/api/suites/{suite['id']}/cases/import",
            json={
                "suite": {"name": "Exported source suite"},
                "cases": [
                    {
                        "id": "source-id",
                        "input": "A package is missing from my delivery.",
                        "expected_label": "shipping",
                        "source_type": "manual",
                        "validation_status": "valid",
                        "review_status": "approved",
                        "notes": "Imported from another suite.",
                    },
                    {
                        "text": "The app crashes after sign in.",
                        "label": "technical",
                    },
                ],
            },
        )
        self.assertEqual(response.status_code, 201, response.text)
        self.assertEqual(response.json()["imported"], 2)
        imported = self.client.get(f"/api/suites/{suite['id']}").json()["cases"]
        self.assertTrue(all(case["review_status"] == "needs_review" for case in imported))
        self.assertEqual({case["expected_label"] for case in imported}, {"shipping", "technical"})

        template = self.client.get("/api/cases/import-template.csv")
        self.assertEqual(template.status_code, 200)
        self.assertIn("input,expected_label,source_type,notes", template.text)

    def test_import_rejects_oversized_files(self):
        suite = self.create_suite()
        response = self.client.post(
            f"/api/suites/{suite['id']}/cases/import",
            content=b"x" * (2 * 1024 * 1024 + 1),
            headers={"Content-Type": "text/csv"},
        )
        self.assertEqual(response.status_code, 413)

    def test_create_generate_duplicate_review_and_saved_run_workflow(self):
        suite = self.create_suite()
        generated = self.client.post(f"/api/suites/{suite['id']}/generate", json={"per_label": 2})
        self.assertEqual(generated.status_code, 201, generated.text)
        self.assertEqual(generated.json()["created"], 4)
        self.assertTrue(all(case["review_status"] == "needs_review" for case in generated.json()["cases"]))
        duplicate = self.add_case(suite["id"])
        duplicate_again = self.add_case(suite["id"], text="PLEASE HELP WITH MY BILLING INVOICE!", label="technical")
        self.assertEqual(duplicate_again["duplicate_of"], duplicate["id"])
        blocked = self.client.post(f"/api/cases/{duplicate_again['id']}/review", json={"status": "approved"})
        self.assertEqual(blocked.status_code, 409)
        self.assertIn("different expected label", blocked.json()["detail"])

        case_to_run = self.add_case(suite["id"], text="A separate invoice refund is missing.", label="billing")
        approved = self.client.post(f"/api/cases/{case_to_run['id']}/review", json={"status": "approved"})
        self.assertEqual(approved.status_code, 200)

        invalid_model = self.client.post(
            f"/api/suites/{suite['id']}/runs",
            json={"model_ids": [LEGACY_OPENROUTER_MODEL_IDS[0]]},
        )
        self.assertEqual(invalid_model.status_code, 422)

        async def predict_success(*args, **kwargs):
            return Prediction(
                predicted_label="billing",
                explanation="Invoice issue.",
                confidence=0.82,
                abstain=False,
            ), 7

        with patch("app.main.predict", new=AsyncMock(side_effect=predict_success)):
            run_response = self.client.post(
                f"/api/suites/{suite['id']}/runs",
                json={"model_ids": [MODEL_ID]},
            )
        self.assertEqual(run_response.status_code, 201, run_response.text)
        run = run_response.json()
        self.assertEqual(run["version"], 1)
        self.assertEqual(run["model_ids"], [MODEL_ID])
        self.assertEqual(run["cases"][0]["results"][0]["status"], "success")
        self.assertEqual(run["models"][MODEL_ID]["metrics"]["accuracy"]["sample_size"], 1)
        self.assertEqual(run["models"][MODEL_ID]["metrics"]["accuracy"]["status"], "insufficient_data")

        updated_label = self.client.patch(
            f"/api/cases/{case_to_run['id']}",
            json={"expected_label": "technical"},
        )
        self.assertEqual(updated_label.status_code, 200)
        self.assertEqual(updated_label.json()["review_status"], "needs_review")
        old_run = self.client.get(f"/api/runs/{run['id']}").json()
        self.assertEqual(old_run["cases"][0]["expected_label"], "billing")

        csv_export = self.client.get(f"/api/runs/{run['id']}/export?format=csv")
        self.assertEqual(csv_export.status_code, 200)
        self.assertIn(MODEL_ID, csv_export.text)
        self.assertNotIn(SECRET_MARKER, csv_export.text)

    def test_approving_same_label_duplicate_promotes_it_and_keeps_run_unique(self):
        suite = self.create_suite()
        original = self.add_case(suite["id"], text="My invoice was charged twice.", label="billing")
        imported = self.add_case(
            suite["id"],
            text="MY INVOICE WAS CHARGED TWICE!",
            label="billing",
        )

        approved = self.client.post(f"/api/cases/{imported['id']}/review", json={"status": "approved"})
        self.assertEqual(approved.status_code, 200, approved.text)
        self.assertIsNone(approved.json()["duplicate_of"])
        self.assertEqual(approved.json()["review_status"], "approved")

        suite_cases = self.client.get(f"/api/suites/{suite['id']}").json()["cases"]
        original_after_review = next(case for case in suite_cases if case["id"] == original["id"])
        self.assertEqual(original_after_review["duplicate_of"], imported["id"])
        self.assertEqual(original_after_review["review_status"], "needs_review")

        async def predict_success(*args, **kwargs):
            return Prediction(
                predicted_label="billing",
                explanation="Duplicate representative test.",
                confidence=0.8,
                abstain=False,
            ), 4

        with patch("app.main.predict", new=AsyncMock(side_effect=predict_success)):
            run_response = self.client.post(
                f"/api/suites/{suite['id']}/runs",
                json={"model_ids": [MODEL_ID]},
            )
        self.assertEqual(run_response.status_code, 201, run_response.text)
        self.assertEqual(len(run_response.json()["cases"]), 1)
        self.assertEqual(run_response.json()["cases"][0]["case_id"], imported["id"])

    def test_approval_error_explains_when_imported_label_is_not_in_suite(self):
        suite = self.create_suite()
        case = self.add_case(suite["id"], text="The customer is unhappy.", label="negative")

        response = self.client.post(f"/api/cases/{case['id']}/review", json={"status": "approved"})

        self.assertEqual(response.status_code, 409)
        self.assertIn("Expected label must match", response.json()["detail"])

    def test_config_reports_key_presence_without_returning_value(self):
        response = self.client.get("/api/config")
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.json()["providers"][0]["configured"])
        self.assertNotIn(SECRET_MARKER, response.text)
        self.assertNotIn(SECRET_MARKER, self.client.get("/").text)

    def test_missing_key_becomes_visible_per_case_error(self):
        suite = self.create_suite()
        case = self.add_case(suite["id"])
        self.client.post(f"/api/cases/{case['id']}/review", json={"status": "approved"})
        with patch.dict(os.environ, {"Mistral_API_Key": ""}, clear=False):
            response = self.client.post(
                f"/api/suites/{suite['id']}/runs",
                json={"model_ids": [MODEL_ID]},
            )
        self.assertEqual(response.status_code, 201, response.text)
        result = response.json()["cases"][0]["results"][0]
        self.assertEqual(result["status"], "api_error")
        self.assertIn("Mistral_API_Key", result["error_message"])
        self.assertNotIn(SECRET_MARKER, response.text)

    def test_each_provider_failure_is_persisted_without_stopping_other_models(self):
        suite = self.create_suite()
        case = self.add_case(suite["id"])
        self.client.post(f"/api/cases/{case['id']}/review", json={"status": "approved"})

        async def expected_mixed_result(model_id, **kwargs):
            if model_id == MODEL_ID:
                return Prediction(
                    predicted_label="billing",
                    explanation="Invoice issue.",
                    confidence=0.8,
                    abstain=False,
                ), 5
            from app.providers import ProviderFailure
            raise ProviderFailure("Provider rate limit reached.")

        with self.assertLogs("innersight", level="WARNING") as captured:
            with patch("app.main.predict", new=AsyncMock(side_effect=expected_mixed_result)):
                response = self.client.post(
                    f"/api/suites/{suite['id']}/runs",
                    json={"model_ids": [MODEL_ID, OPENROUTER_MODEL_ID]},
                )
        self.assertEqual(response.status_code, 201, response.text)
        results = response.json()["cases"][0]["results"]
        self.assertEqual({row["status"] for row in results}, {"success", "api_error"})
        self.assertIn("rate limit", next(row["error_message"] for row in results if row["status"] == "api_error"))
        self.assertNotIn(SECRET_MARKER, response.text)
        self.assertNotIn(SECRET_MARKER, "\n".join(captured.output))

    def test_existing_openrouter_runs_remain_readable_after_model_change(self):
        suite = self.create_suite()
        case = self.add_case(suite["id"])
        self.client.post(f"/api/cases/{case['id']}/review", json={"status": "approved"})

        async def predict_success(*args, **kwargs):
            return Prediction(
                predicted_label="billing",
                explanation="Invoice issue.",
                confidence=0.8,
                abstain=False,
            ), 5

        with patch("app.main.predict", new=AsyncMock(side_effect=predict_success)):
            created = self.client.post(
                f"/api/suites/{suite['id']}/runs",
                json={"model_ids": [OPENROUTER_MODEL_ID]},
            )
        self.assertEqual(created.status_code, 201, created.text)
        run = created.json()

        for legacy_model in LEGACY_OPENROUTER_MODEL_IDS:
            with db.connect() as connection:
                connection.execute(
                    "UPDATE runs SET model_ids_json = ? WHERE id = ?",
                    (json.dumps([legacy_model]), run["id"]),
                )
                connection.execute(
                    "UPDATE results SET model_id = ? WHERE run_id = ?",
                    (legacy_model, run["id"]),
                )

            history = self.client.get(f"/api/runs/{run['id']}")
            self.assertEqual(history.status_code, 200, history.text)
            self.assertIn(legacy_model, history.json()["models"])
            self.assertEqual(history.json()["models"][legacy_model]["provider"], "OpenRouter")


if __name__ == "__main__":
    unittest.main()
