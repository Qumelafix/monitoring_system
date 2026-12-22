"""Тесты REST API с подменённым ML-сервисом (без загрузки весов Qwen)."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from fastapi.testclient import TestClient

from app.api.main import create_app
from app.api.model_service import (
    FEW_SHOT_PATH,
    ModelOutputError,
    ModelService,
    ModelUnavailableError,
    load_few_shot_examples,
)
from app.api.request_log import RequestLog

BRANDS = ["Apple", "Samsung", "Xiaomi", "Huawei"]


class FakeService:
    """Подмена ModelService: фиксированные ответы, счётчик вызовов."""

    def __init__(self):
        self.calls = []
        self.fail_qwen_load = False
        self.qwen_bad_output = False

    def status(self):
        return {"baseline": "loaded", "qwen": "not_loaded"}

    def predict_baseline(self, text):
        self.calls.append(("baseline", text))
        return "positive", 0.87

    def predict_qwen_with_confidence(self, text, brand, mode):
        self.calls.append(("qwen", text, brand, mode))
        if self.fail_qwen_load:
            raise ModelUnavailableError("qwen")
        if self.qwen_bad_output:
            raise ModelOutputError("qwen")
        return "negative", 0.75


class TestPredictApi(unittest.TestCase):

    def setUp(self):
        self.service = FakeService()
        self.client = TestClient(
            create_app(service=self.service, preload=False, request_log=RequestLog(None))
        )

    def post(self, payload):
        return self.client.post("/predict", json=payload)

    def test_health(self):
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["status"], "ok")
        self.assertIn("qwen", response.json()["models"])

    def test_openapi_docs(self):
        self.assertEqual(self.client.get("/docs").status_code, 200)
        schema = self.client.get("/openapi.json").json()
        self.assertIn("/predict", schema["paths"])
        self.assertIn("/health", schema["paths"])

    def test_baseline_all_brands(self):
        for brand in BRANDS:
            with self.subTest(brand=brand):
                response = self.post({"text": "Отличный телефон!", "brand": brand, "model": "baseline"})
                self.assertEqual(response.status_code, 200)
                body = response.json()
                self.assertEqual(body["brand"], brand)
                self.assertEqual(body["sentiment"], "positive")
                self.assertIsNone(body["mode"])
                self.assertAlmostEqual(body["confidence"], 0.87)

    def test_qwen_modes(self):
        for mode in ("zero-shot", "few-shot"):
            with self.subTest(mode=mode):
                response = self.post({"text": "Плохо", "brand": "Xiaomi", "model": "qwen", "mode": mode})
                self.assertEqual(response.status_code, 200)
                body = response.json()
                self.assertEqual(body["mode"], mode)
                self.assertEqual(body["sentiment"], "negative")
                self.assertAlmostEqual(body["confidence"], 0.75)
                self.assertEqual(self.service.calls[-1], ("qwen", "Плохо", "Xiaomi", mode))

    def test_text_is_stripped(self):
        self.post({"text": "  Хорошо  ", "brand": "Apple", "model": "baseline"})
        self.assertEqual(self.service.calls[-1], ("baseline", "Хорошо"))

    def test_invalid_requests_rejected(self):
        cases = {
            "empty text": {"text": "", "brand": "Apple", "model": "baseline"},
            "whitespace text": {"text": "   \n", "brand": "Apple", "model": "baseline"},
            "unknown brand": {"text": "Ок", "brand": "Nokia", "model": "baseline"},
            "unknown model": {"text": "Ок", "brand": "Apple", "model": "gpt"},
            "unknown mode": {"text": "Ок", "brand": "Apple", "model": "qwen", "mode": "one-shot"},
            "qwen without mode": {"text": "Ок", "brand": "Apple", "model": "qwen"},
            "baseline with mode": {"text": "Ок", "brand": "Apple", "model": "baseline", "mode": "few-shot"},
            "missing text": {"brand": "Apple", "model": "baseline"},
            "missing brand": {"text": "Ок", "model": "baseline"},
            "extra field": {"text": "Ок", "brand": "Apple", "model": "baseline", "foo": 1},
            "too long": {"text": "а" * 2001, "brand": "Apple", "model": "baseline"},
        }
        for name, payload in cases.items():
            with self.subTest(case=name):
                self.assertEqual(self.post(payload).status_code, 422)
        self.assertEqual(self.service.calls, [])

    def test_malformed_json(self):
        response = self.client.post(
            "/predict", content="{not json", headers={"Content-Type": "application/json"}
        )
        self.assertEqual(response.status_code, 422)

    def test_model_unavailable_is_safe_500(self):
        self.service.fail_qwen_load = True
        response = self.post({"text": "Ок", "brand": "Apple", "model": "qwen", "mode": "zero-shot"})
        self.assertEqual(response.status_code, 500)
        self.assertNotIn("Traceback", response.text)
        self.assertIn("недоступна", response.json()["detail"])

    def test_model_bad_output_is_safe_500(self):
        self.service.qwen_bad_output = True
        response = self.post({"text": "Ок", "brand": "Apple", "model": "qwen", "mode": "few-shot"})
        self.assertEqual(response.status_code, 500)


class TestRequestLog(unittest.TestCase):

    def make_client(self, log_text=False):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "requests.jsonl"
        app = create_app(service=FakeService(), preload=False, request_log=RequestLog(self.path, log_text))
        return TestClient(app)

    def records(self):
        return [json.loads(line) for line in self.path.read_text(encoding="utf-8").splitlines()]

    def test_prediction_logged_without_text(self):
        client = self.make_client()
        response = client.post("/predict", json={"text": "Секретный текст", "brand": "Apple", "model": "baseline"})
        self.assertIn("X-Request-ID", response.headers)
        self.assertIn("X-Process-Time-Ms", response.headers)
        records = self.records()
        prediction = next(r for r in records if r["event"] == "prediction")
        http = next(r for r in records if r["event"] == "http_request")
        self.assertEqual(prediction["request_id"], http["request_id"])
        self.assertEqual(prediction["sentiment"], "positive")
        self.assertEqual(prediction["text_length"], len("Секретный текст"))
        self.assertNotIn("text", prediction)
        self.assertNotIn("Секретный", self.path.read_text(encoding="utf-8"))
        self.assertEqual(http["status"], 200)
        self.assertIn("duration_ms", http)

    def test_text_logged_when_enabled(self):
        client = self.make_client(log_text=True)
        client.post("/predict", json={"text": "Отлично", "brand": "Apple", "model": "baseline"})
        prediction = next(r for r in self.records() if r["event"] == "prediction")
        self.assertEqual(prediction["text"], "Отлично")

    def test_rejected_request_logged(self):
        client = self.make_client()
        client.post("/predict", json={"text": "", "brand": "Apple", "model": "baseline"})
        records = self.records()
        self.assertEqual([r["event"] for r in records], ["http_request"])
        self.assertEqual(records[0]["status"], 422)


class FakeQwen:
    instances = 0

    def __init__(self):
        FakeQwen.instances += 1
        self.device = "cpu"

    def predict(self, text, brand, mode="zero-shot"):
        return "neutral"


class TestModelService(unittest.TestCase):

    def test_qwen_confidence_service_uses_generated_label(self):
        service = ModelService()
        service._qwen = FakeQwen()
        scores = {"positive": 0.1, "neutral": 0.8, "negative": 0.1}
        with mock.patch(
            "app.ml.qwen_confidence.predict_with_confidence",
            return_value=("neutral", 0.8, scores),
        ) as predict:
            self.assertEqual(
                service.predict_qwen_with_confidence("Текст", "Apple", "few-shot"),
                ("neutral", 0.8),
            )
            predict.assert_called_once_with(service._qwen, "Текст", "Apple", "few-shot")

    def test_qwen_confidence_error_reported(self):
        service = ModelService()
        service._qwen = FakeQwen()
        with mock.patch(
            "app.ml.qwen_confidence.predict_with_confidence",
            side_effect=ValueError("invalid score"),
        ):
            with self.assertRaises(ModelOutputError):
                service.predict_qwen_with_confidence("Текст", "Apple", "zero-shot")

    def test_few_shot_examples_fixed_order(self):
        raw = json.loads(Path(FEW_SHOT_PATH).read_text(encoding="utf-8"))
        examples = load_few_shot_examples()
        self.assertEqual(len(examples), 6)
        self.assertEqual(examples, [(x["brand"], x["text"], x["sentiment"]) for x in raw])

    def test_qwen_loaded_once_with_fixed_examples(self):
        import app.ml.qwen_model as qwen_module

        FakeQwen.instances = 0
        original_examples = qwen_module.EXAMPLES
        try:
            with mock.patch.object(qwen_module, "QwenClassifier", FakeQwen):
                service = ModelService()
                for _ in range(3):
                    service.predict_qwen("Текст", "Apple", "few-shot")
                self.assertEqual(FakeQwen.instances, 1)
                self.assertEqual(service.load_counts["qwen"], 1)
                self.assertEqual(qwen_module.EXAMPLES, load_few_shot_examples())
                self.assertEqual(service.status()["qwen"], "loaded")
        finally:
            qwen_module.EXAMPLES = original_examples

    def test_qwen_load_failure_reported(self):
        import app.ml.qwen_model as qwen_module

        original_examples = qwen_module.EXAMPLES
        try:
            with mock.patch.object(qwen_module, "QwenClassifier", side_effect=OSError("no weights")):
                service = ModelService()
                with self.assertRaises(ModelUnavailableError):
                    service.predict_qwen("Текст", "Apple", "zero-shot")
                self.assertEqual(service.status()["qwen"], "error")
        finally:
            qwen_module.EXAMPLES = original_examples

    def test_real_baseline_loaded_once(self):
        service = ModelService()
        for text in ("Отличный телефон Samsung!", "Ужасный сервис Xiaomi.", "Apple выпустила обновление."):
            label, confidence = service.predict_baseline(text)
            self.assertIn(label, {"positive", "neutral", "negative"})
            self.assertGreaterEqual(confidence, 0.0)
            self.assertLessEqual(confidence, 1.0)
        self.assertEqual(service.load_counts["baseline"], 1)


if __name__ == "__main__":
    unittest.main()
