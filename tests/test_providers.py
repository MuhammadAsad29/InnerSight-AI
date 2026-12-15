import asyncio
import os
import unittest
from unittest.mock import patch

import httpx

from app.providers import (
    PROVIDERS,
    ProviderFailure,
    _parse_prediction,
    predict,
    provider_catalog,
    provider_for_model,
)


class ProviderTests(unittest.TestCase):
    def test_only_exact_provider_model_ids_are_accepted(self):
        self.assertEqual(len(PROVIDERS), 4)
        for provider in PROVIDERS:
            for model_id in provider.models:
                self.assertEqual(provider_for_model(model_id).name, provider.name)
        for unsupported in (
            "GLM 5.3 Flash",
            "v5.3-flash",
            "Gemini-4-hydrogen",
            "openai/gpt-oss-120b ",
            "antdigital/lingdt-decision-fast-1.0:free",
        ):
            with self.assertRaises(ProviderFailure):
                provider_for_model(unsupported)

    def test_invalid_or_unlisted_prediction_is_not_accepted(self):
        provider = provider_for_model("mistral-small-latest")
        with self.assertRaises(ProviderFailure) as invalid_json:
            _parse_prediction(provider, {"choices": [{"message": {"content": "not json"}}]}, ["billing", "technical"])
        self.assertTrue(invalid_json.exception.invalid_response)
        with self.assertRaises(ProviderFailure) as invalid_label:
            _parse_prediction(
                provider,
                {"choices": [{"message": {"content": '{"predicted_label":"other","explanation":"x","confidence":0.5,"abstain":false}'}}]},
                ["billing", "technical"],
            )
        self.assertTrue(invalid_label.exception.invalid_response)
        with self.assertRaises(ProviderFailure) as invalid_confidence:
            _parse_prediction(
                provider,
                {"choices": [{"message": {"content": '{"predicted_label":"billing","explanation":"ok","confidence":"0.5","abstain":false}'}}]},
                ["billing", "technical"],
            )
        self.assertTrue(invalid_confidence.exception.invalid_response)

    def test_missing_key_fails_before_network_request(self):
        model = "mistral-small-latest"
        with patch.dict(os.environ, {"Mistral_API_Key": ""}, clear=False):
            with self.assertRaisesRegex(ProviderFailure, "Missing server-side API key"):
                asyncio.run(predict(model, task_description="classify", labels=["a", "b"], case_input="text"))

    def test_provider_http_error_is_sanitized_and_catalog_only_exposes_presence(self):
        secret = "secret-marker-not-for-output"
        class FakeClient:
            async def __aenter__(self):
                return self

            async def __aexit__(self, *_):
                return None

            async def post(self, url, **kwargs):
                request = httpx.Request("POST", url)
                return httpx.Response(401, request=request, text=secret)

        with patch.dict(os.environ, {"Mistral_API_Key": secret}, clear=False):
            catalog = provider_catalog()
            self.assertTrue(catalog[0]["configured"])
            self.assertNotIn(secret, repr(catalog))
            with patch("app.providers.httpx.AsyncClient", return_value=FakeClient()):
                with self.assertRaises(ProviderFailure) as failure:
                    asyncio.run(
                        predict(
                            "mistral-small-latest",
                            task_description="classify",
                            labels=["billing", "technical"],
                            case_input="text",
                        )
                    )
        self.assertNotIn(secret, str(failure.exception))
        self.assertIn("authentication failed", str(failure.exception).lower())

    def test_mistral_uses_listed_model_id_and_reports_safe_http_402(self):
        secret = "mistral-test-key"
        request_details = {}

        class FakeClient:
            async def __aenter__(self):
                return self

            async def __aexit__(self, *_):
                return None

            async def post(self, url, **kwargs):
                request_details["url"] = url
                request_details["headers"] = kwargs["headers"]
                request_details["json"] = kwargs["json"]
                request = httpx.Request("POST", url)
                return httpx.Response(402, request=request, text=secret)

        with patch.dict(os.environ, {"Mistral_API_Key": secret}, clear=False):
            with patch("app.providers.httpx.AsyncClient", return_value=FakeClient()):
                with self.assertRaises(ProviderFailure) as failure:
                    asyncio.run(
                        predict(
                            "mistral-small-latest",
                            task_description="classify",
                            labels=["billing", "technical"],
                            case_input="Invoice issue",
                        )
                    )

        self.assertEqual(request_details["url"], "https://api.mistral.ai/v1/chat/completions")
        self.assertEqual(request_details["headers"]["Authorization"], f"Bearer {secret}")
        self.assertEqual(request_details["json"]["model"], "mistral-small-latest")
        self.assertIn("HTTP 402", str(failure.exception))
        self.assertIn("billing", str(failure.exception).lower())
        self.assertNotIn(secret, str(failure.exception))

    def test_openrouter_free_uses_exact_model_endpoint_and_bearer_auth(self):
        secret = "openrouter-test-key"
        request_details = {}

        class FakeClient:
            async def __aenter__(self):
                return self

            async def __aexit__(self, *_):
                return None

            async def post(self, url, **kwargs):
                request_details["url"] = url
                request_details["headers"] = kwargs["headers"]
                request_details["json"] = kwargs["json"]
                request = httpx.Request("POST", url)
                return httpx.Response(
                    200,
                    request=request,
                    json={
                        "choices": [{
                            "message": {
                                "content": '{"predicted_label":"billing","explanation":"Invoice issue","confidence":0.8,"abstain":false}'
                            }
                        }]
                    },
                )

        with patch.dict(os.environ, {"OpenRouter_API_Key": secret}, clear=False):
            with patch("app.providers.httpx.AsyncClient", return_value=FakeClient()):
                prediction, _ = asyncio.run(
                    predict(
                        "openrouter/free",
                        task_description="classify",
                        labels=["billing", "technical"],
                        case_input="Invoice issue",
                    )
                )

        self.assertEqual(request_details["url"], "https://openrouter.ai/api/v1/chat/completions")
        self.assertEqual(request_details["headers"]["Authorization"], f"Bearer {secret}")
        self.assertEqual(request_details["json"]["model"], "openrouter/free")
        self.assertEqual(prediction.predicted_label, "billing")


if __name__ == "__main__":
    unittest.main()
