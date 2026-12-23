"""Тесты Streamlit-интерфейса через streamlit.testing (HTTP к API подменён)."""

import unittest
from pathlib import Path
from unittest import mock

import requests
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app" / "ui" / "streamlit_app.py")


def fake_response(status, body):
    response = mock.Mock(status_code=status, ok=status == 200)
    response.json.return_value = body
    return response


HEALTH = fake_response(200, {"status": "ok", "models": {"baseline": "loaded", "qwen": "not_loaded"}})


class TestStreamlitApp(unittest.TestCase):

    def run_app(self, post, text, model_index=0, mode_index=0):
        with mock.patch("requests.get", return_value=HEALTH), mock.patch("requests.post", post):
            at = AppTest.from_file(APP, default_timeout=30).run()
            at.text_area[0].input(text)
            at.radio[0].set_value(at.radio[0].options[model_index]).run()
            if model_index == 1:
                at.radio[1].set_value(at.radio[1].options[mode_index]).run()
            else:
                self.assertEqual(len(at.radio), 1)  # режим скрыт для baseline
            at.button[0].click().run()
        return at

    def test_empty_input_not_sent(self):
        post = mock.Mock()
        at = self.run_app(post, "   ")
        post.assert_not_called()
        self.assertTrue(any("пустое" in w.value for w in at.warning))

    def test_baseline_result_with_confidence(self):
        post = mock.Mock(return_value=fake_response(200, {
            "brand": "Apple", "sentiment": "positive", "model": "baseline", "mode": None, "confidence": 0.8049,
        }))
        at = self.run_app(post, "Отличный телефон")
        sent = post.call_args.kwargs["json"]
        self.assertEqual(sent, {"text": "Отличный телефон", "brand": "Apple", "model": "baseline"})
        self.assertTrue(any("Позитивная" in s.value for s in at.success))
        self.assertEqual(at.metric[0].value, "80.49%")

    def test_qwen_sends_mode_and_hides_confidence(self):
        post = mock.Mock(return_value=fake_response(200, {
            "brand": "Apple", "sentiment": "negative", "model": "qwen", "mode": "few-shot", "confidence": None,
        }))
        at = self.run_app(post, "Ужасно", model_index=1, mode_index=1)
        self.assertEqual(post.call_args.kwargs["json"]["mode"], "few-shot")
        self.assertTrue(any("Негативная" in e.value for e in at.error))
        self.assertEqual(len(at.metric), 0)

    def test_qwen_result_with_uncalibrated_score(self):
        post = mock.Mock(return_value=fake_response(200, {
            "brand": "Apple", "sentiment": "negative", "model": "qwen",
            "mode": "few-shot", "confidence": 0.7567,
        }))
        at = self.run_app(post, "Ужасно", model_index=1, mode_index=1)
        self.assertEqual(at.metric[0].value, "75.67%")
        self.assertTrue(any("не откалибрована" in c.value for c in at.caption))

    def test_api_unavailable(self):
        post = mock.Mock(side_effect=requests.exceptions.ConnectionError())
        at = self.run_app(post, "Текст")
        self.assertTrue(any("недоступен" in e.value for e in at.error))

    def test_api_timeout(self):
        post = mock.Mock(side_effect=requests.exceptions.Timeout())
        at = self.run_app(post, "Текст")
        self.assertTrue(any("не ответил" in e.value for e in at.error))

    def test_api_validation_error_shown(self):
        post = mock.Mock(return_value=fake_response(422, {
            "detail": [{"msg": "Value error, Текст сообщения не должен быть пустым."}],
        }))
        at = self.run_app(post, "Текст")
        self.assertTrue(any("Текст сообщения не должен быть пустым" in e.value for e in at.error))

    def test_api_server_error_shown(self):
        post = mock.Mock(return_value=fake_response(500, {"detail": "Модель qwen недоступна."}))
        at = self.run_app(post, "Текст", model_index=1)
        self.assertTrue(any("500" in e.value for e in at.error))


if __name__ == "__main__":
    unittest.main()
