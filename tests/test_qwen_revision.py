import unittest
from unittest import mock

import app.ml.qwen_model as qwen


class TestQwenRevision(unittest.TestCase):
    def test_model_and_tokenizer_use_same_pinned_revision(self):
        fake_model = mock.Mock()
        fake_model.to.return_value = fake_model

        with (
            mock.patch.object(
                qwen.AutoTokenizer,
                "from_pretrained",
            ) as load_tokenizer,
            mock.patch.object(
                qwen.AutoModelForCausalLM,
                "from_pretrained",
                return_value=fake_model,
            ) as load_model,
        ):
            classifier = qwen.QwenClassifier()

        load_tokenizer.assert_called_once_with(
            qwen.MODEL_NAME,
            revision=qwen.MODEL_REVISION,
        )
        self.assertEqual(
            load_model.call_args.kwargs["revision"],
            qwen.MODEL_REVISION,
        )
        self.assertEqual(
            load_model.call_args.args[0],
            qwen.MODEL_NAME,
        )
        fake_model.to.assert_called_once_with(classifier.device)
        fake_model.eval.assert_called_once()


if __name__ == "__main__":
    unittest.main()
