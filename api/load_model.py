"""Helpers for loading all models before the API starts serving requests."""

from api.predict.qwen_inference import load_model as load_qwen_model
from api.predict.t5_inference import load_model as load_t5_model


def load_all_models() -> None:
    """Load every model variant into the inference modules' caches."""
    load_qwen_model()
    load_t5_model("t5-v1")
    load_t5_model("t5-v2")
