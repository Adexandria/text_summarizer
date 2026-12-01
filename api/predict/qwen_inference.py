from functools import lru_cache
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from api.instrument import MODEL_REQUESTS, MODEL_LATENCY

MODEL_ID = "papri-ka/qwen-qlora-summarizer-v1"

SYSTEM_PROMPT = (
    "You are a concise text summarizer. Read the step-by-step instructions "
    "and output ONLY a short, imperative text that summarizes."
)


@lru_cache(maxsize=1)
def load_model():
    """Load and cache the Qwen base model, fine-tuned adapter, and tokenizer."""
    from peft import PeftModel

    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        device_map="auto",
        torch_dtype=dtype,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    tokenizer.padding_side = "left"
    return model, tokenizer


def predict(text: str) -> str:
    """Generate an imperative summary with the fine-tuned Qwen model."""
    model, tokenizer = load_model()
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Instructions:\n{text}"},
    ]
    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = tokenizer(
        prompt,
        max_length=512,
        truncation=True,
        return_tensors="pt",
    ).to(model.device)

    MODEL_REQUESTS.labels(model="qwen").inc()

    with MODEL_LATENCY.labels(model="qwen").time():
        with torch.no_grad():
            outputs = model.generate(
            **inputs,
            max_new_tokens=24,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
         )

    generated_tokens = outputs[0, inputs["input_ids"].shape[-1] :]
    return tokenizer.decode(generated_tokens, skip_special_tokens=True).strip()
