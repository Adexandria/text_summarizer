import unittest
from unittest.mock import call, patch

from api.load_model import load_all_models


class LoadAllModelsTests(unittest.TestCase):
    def test_loads_each_model_variant(self):
        with (
            patch("api.load_model.load_qwen_model") as load_qwen,
            patch("api.load_model.load_t5_model") as load_t5,
        ):
            load_all_models()

        load_qwen.assert_called_once_with()
        self.assertEqual(
            load_t5.call_args_list,
            [call("t5-v1"), call("t5-v2")],
        )


if __name__ == "__main__":
    unittest.main()
