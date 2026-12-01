from functools import lru_cache
from pathlib import Path
from typing import Literal

import torch
from transformers import AutoTokenizer, T5ForConditionalGeneration
from api.instrument import MODEL_REQUESTS, MODEL_LATENCY

ModelName = Literal["t5-v1", "t5-v2"]

MODEL_DIRECTORIES = {
    "t5-v1": "papri-ka/t5-small-summarizer-v1",
    "t5-v2": "papri-ka/t5-small-summarizer-v2",
}


@lru_cache(maxsize=2)
def load_model(
    model_name: ModelName = "t5-v1",
) -> tuple[T5ForConditionalGeneration, AutoTokenizer, str]:
    """Load and cache a fine-tuned T5 model and its tokenizer."""
    try:
        model_path = MODEL_DIRECTORIES[model_name]
    except KeyError as error:
        raise ValueError(f"Unsupported T5 model: {model_name}") from error
    
    device = "cuda" if torch.cuda.is_available() else "cpu"

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = T5ForConditionalGeneration.from_pretrained(model_path).to(device)
    model.eval()

    return model, tokenizer, device


def predict(model_name: ModelName, input_text: str) -> str:
    """Generate a summary with one of the locally fine-tuned T5 models."""
    model, tokenizer, device = load_model(model_name)
    encoded = tokenizer(
        f"summarize: {input_text}",
        return_tensors="pt",
        padding=True,
        truncation=True,
    ).to(device)
    MODEL_REQUESTS.labels(model=model_name).inc()

    with MODEL_LATENCY.labels(model=model_name).time():
        with torch.no_grad():
            outputs = model.generate(
            **encoded,
            max_length=128,
            num_beams=4,
            length_penalty=0.6,
            early_stopping=True,
        )

    return tokenizer.decode(outputs[0], skip_special_tokens=True)
