import unittest
from unittest.mock import patch

from fastapi import HTTPException
from fastapi.testclient import TestClient

from api.services import auth
from api.app import app


class SummarizeApiTests(unittest.TestCase):
    def setUp(self):
        self.original_overrides = app.dependency_overrides.copy()
        app.dependency_overrides[auth.verify_api_key] = lambda: None
        self.client = TestClient(app)

    def tearDown(self):
        app.dependency_overrides.clear()
        app.dependency_overrides.update(self.original_overrides)

    def test_t5_request_calls_predict_with_selected_model(self):
        with patch(
            "api.predict.t5_inference.predict",
            return_value="Make pancakes",
        ) as predict:
            response = self.client.get(
                "/summarize",
                params={"text": "Cook the batter.", "model": "t5-v2"},
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"summary": "Make pancakes"})
        predict.assert_called_once_with("t5-v2", "Cook the batter.")

    def test_qwen_request_calls_predict_with_text(self):
        with patch(
            "api.predict.qwen_inference.predict",
            return_value="Make pancakes",
        ) as predict:
            response = self.client.get(
                "/summarize",
                params={"text": "Cook the batter.", "model": "qwen"},
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"summary": "Make pancakes"})
        predict.assert_called_once_with("Cook the batter.")

    def test_invalid_model_is_rejected(self):
        response = self.client.get(
            "/summarize",
            params={"text": "Cook the batter.", "model": "unknown"},
        )

        self.assertEqual(response.status_code, 422)

    def test_application_loads_models_during_startup(self):
        with patch("api.app.load_all_models") as load_models:
            with TestClient(app):
                load_models.assert_called_once_with()

    def test_missing_api_key_is_rejected(self):
        app.dependency_overrides.clear()
        with patch.object(auth, "API_KEY", "expected"):
            response = self.client.get(
                "/summarize",
                params={"text": "Cook the batter."},
            )

        self.assertEqual(response.status_code, 401)

    def test_authentication_fails_if_api_key_is_not_configured(self):
        with patch.object(auth, "API_KEY", None):
            with self.assertRaises(HTTPException) as error:
                auth.verify_api_key("provided")

        self.assertEqual(error.exception.status_code, 500)

    def test_authentication_accepts_only_the_configured_key(self):
        with patch.object(auth, "API_KEY", "expected"):
            self.assertIsNone(auth.verify_api_key("expected"))
            with self.assertRaises(HTTPException) as error:
                auth.verify_api_key("incorrect")

        self.assertEqual(error.exception.status_code, 401)


if __name__ == "__main__":
    unittest.main()
