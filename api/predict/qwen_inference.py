from functools import lru_cache
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
ADAPTER_PATH = (
    Path(__file__).resolve().parents[2]
    / "models"
    / "qwen"
    / "content"
    / "qwen_wikihow_lora"
    / "checkpoint-500"
)

SYSTEM_PROMPT = (
    "You are a concise text summarizer. Read the step-by-step instructions "
    "and output ONLY a short, imperative text that summarizes."
)


@lru_cache(maxsize=1)
def load_model():
    """Load and cache the Qwen base model, fine-tuned adapter, and tokenizer."""
    from peft import PeftModel

    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    base_model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        device_map="auto",
        torch_dtype=dtype,
    )
    model = PeftModel.from_pretrained(base_model, ADAPTER_PATH)
    model.eval()

    tokenizer = AutoTokenizer.from_pretrained(ADAPTER_PATH)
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

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=24,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )

    generated_tokens = outputs[0, inputs["input_ids"].shape[-1] :]
    return tokenizer.decode(generated_tokens, skip_special_tokens=True).strip()
