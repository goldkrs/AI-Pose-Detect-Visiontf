import textwrap

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


MODEL_NAME = "onurSakar/llama2-qlora-finetunined-GYM-Assistant"
_tokenizer = None
_model = None
_load_error = None


def load_feedback_model(model_name=MODEL_NAME):
    global _tokenizer, _model, _load_error

    if _tokenizer is not None and _model is not None:
        return

    try:
        _tokenizer = AutoTokenizer.from_pretrained(model_name)
        if _tokenizer.pad_token is None:
            _tokenizer.pad_token = _tokenizer.eos_token

        _model = AutoModelForCausalLM.from_pretrained(model_name)
        _model.eval()
    except Exception as exc:
        _load_error = str(exc)
        _tokenizer = None
        _model = None


def get_posture_feedback(angle, stage):
    if _load_error is not None:
        return "Keep your elbow controlled and close to your torso for a safer curl."

    if _tokenizer is None or _model is None:
        raise RuntimeError("Feedback model is not loaded. Call load_feedback_model() first.")

    prompt = (
        f"User is performing a bicep curl in the {stage} stage with incorrect elbow angle of "
        f"{angle:.2f}. Explain why this is bad posture and how to fix it in 1-2 short sentences."
    )

    inputs = _tokenizer(prompt, return_tensors="pt", truncation=True)
    with torch.no_grad():
        output_tokens = _model.generate(
            **inputs,
            max_new_tokens=60,
            do_sample=False,
            temperature=0.7,
            pad_token_id=_tokenizer.eos_token_id,
        )

    generated_text = _tokenizer.decode(output_tokens[0], skip_special_tokens=True)
    feedback = generated_text[len(prompt):].strip() if generated_text.startswith(prompt) else generated_text.strip()
    if not feedback:
        feedback = "Keep your elbow controlled and close to your torso for a safer curl."
    return feedback


def wrap_feedback(text, width=42, max_lines=3):
    if not text:
        return []

    wrapped = textwrap.wrap(text, width=width)
    return wrapped[:max_lines]
