import sys
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

from api.predict import qwen_inference, t5_inference


class T5InferenceTests(unittest.TestCase):
    def setUp(self):
        t5_inference.load_model.cache_clear()

    def tearDown(self):
        t5_inference.load_model.cache_clear()

    def test_load_model_uses_local_directory_and_caches(self):
        model = Mock()
        model.to.return_value = model
        tokenizer = Mock()

        with (
            patch.object(
                t5_inference.AutoTokenizer,
                "from_pretrained",
                return_value=tokenizer,
            ) as load_tokenizer,
            patch.object(
                t5_inference.T5ForConditionalGeneration,
                "from_pretrained",
                return_value=model,
            ) as load_weights,
            patch.object(t5_inference.torch.cuda, "is_available", return_value=False),
        ):
            first_result = t5_inference.load_model("t5-v2")
            second_result = t5_inference.load_model("t5-v2")

        expected_path = (
            t5_inference.Path(t5_inference.__file__).resolve().parents[2]
            / "models"
            / "t5-small-v2"
        )
        self.assertEqual(first_result, (model, tokenizer, "cpu"))
        self.assertIs(first_result, second_result)
        load_tokenizer.assert_called_once_with(expected_path)
        load_weights.assert_called_once_with(expected_path)

    def test_predict_decodes_generated_t5_summary(self):
        model = Mock()
        model.generate.return_value = [["summary-tokens"]]
        tokenizer = Mock()
        tokenizer.return_value.to.return_value = {}
        tokenizer.decode.return_value = "Make golden pancakes"

        with patch.object(
            t5_inference,
            "load_model",
            return_value=(model, tokenizer, "cpu"),
        ):
            summary = t5_inference.predict("t5-v1", "Cook the batter.")

        self.assertEqual(summary, "Make golden pancakes")
        model.generate.assert_called_once()


class QwenInferenceTests(unittest.TestCase):
    def setUp(self):
        qwen_inference.load_model.cache_clear()

    def tearDown(self):
        qwen_inference.load_model.cache_clear()

    def test_load_model_uses_local_adapter_and_caches(self):
        base_model = Mock()
        model = Mock()
        peft_model = Mock()
        peft_model.from_pretrained.return_value = model
        tokenizer = Mock()

        with (
            patch.dict(sys.modules, {"peft": SimpleNamespace(PeftModel=peft_model)}),
            patch.object(
                qwen_inference.AutoModelForCausalLM,
                "from_pretrained",
                return_value=base_model,
            ) as load_base_model,
            patch.object(
                qwen_inference.AutoTokenizer,
                "from_pretrained",
                return_value=tokenizer,
            ) as load_tokenizer,
            patch.object(
                qwen_inference.torch.cuda,
                "is_available",
                return_value=False,
            ),
        ):
            first_result = qwen_inference.load_model()
            second_result = qwen_inference.load_model()

        self.assertIs(first_result, second_result)
        self.assertEqual(first_result, (model, tokenizer))
        load_base_model.assert_called_once_with(
            qwen_inference.MODEL_ID,
            device_map="auto",
            torch_dtype=qwen_inference.torch.float32,
        )
        peft_model.from_pretrained.assert_called_once_with(
            base_model,
            qwen_inference.ADAPTER_PATH,
        )
        load_tokenizer.assert_called_once_with(qwen_inference.ADAPTER_PATH)

    def test_predict_decodes_only_generated_tokens(self):
        model = Mock()
        model.device = "cpu"
        output = MagicMock()
        model.generate.return_value = output

        inputs = _Batch({"input_ids": Mock(shape=(1, 3))})
        tokenizer = Mock()
        tokenizer.apply_chat_template.return_value = "formatted prompt"
        tokenizer.return_value = inputs
        tokenizer.eos_token_id = 0
        tokenizer.decode.return_value = "Make golden pancakes"

        with patch.object(qwen_inference, "load_model", return_value=(model, tokenizer)):
            summary = qwen_inference.predict("Cook the batter.")

        self.assertEqual(summary, "Make golden pancakes")
        tokenizer.decode.assert_called_once_with(
            output.__getitem__.return_value,
            skip_special_tokens=True,
        )
        output.__getitem__.assert_called_once_with((0, slice(3, None)))


class _Batch(dict):
    def to(self, device):
        return self


if __name__ == "__main__":
    unittest.main()
