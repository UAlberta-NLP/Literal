#!/usr/bin/env python
# -*- coding:utf-8 -*-

import os
import re
from functools import lru_cache

# Local weights on lobstick; override with LITERALEVAL_MODEL if elsewhere.
MODEL_PATH = os.environ.get("LITERALEVAL_MODEL", "/local/storage2/HF/Qwen3.5-9B")

# Base directory for prompt templates (repo root/prompts; this file lives in src/)
PROMPT_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "prompts")

# Generation settings, recorded as provenance alongside results.
GEN_KWARGS = {"max_new_tokens": 20, "do_sample": False}


# ── Prompt templates ─────────────────────────────────────────────────────────

@lru_cache(maxsize=None)
def load_prompt_template(template_name: str) -> str:
    """Load a prompt template file; raises FileNotFoundError if missing.

    template_name may include a task prefix, e.g. 'entailment/entailment_binary'.
    """
    template_path = os.path.join(PROMPT_DIR, f"{template_name}.txt")

    if not os.path.exists(template_path):
        raise FileNotFoundError(
            f"Prompt template '{template_name}' not found at: {template_path}\n"
            f"Available templates: {list_available_templates()}"
        )

    with open(template_path, "r", encoding="utf-8") as f:
        return f.read()


def load_prompt(template_name: str, **kwargs) -> str:
    """Load and format a prompt template with the given variables."""
    template = load_prompt_template(template_name)

    try:
        return template.format(**kwargs)
    except KeyError as e:
        raise KeyError(
            f"Missing required variable {e} for template '{template_name}'. "
            f"Provided: {list(kwargs.keys())}"
        )


def list_available_templates() -> list:
    """Return sorted list of available template names (with task prefix, without .txt)."""
    if not os.path.exists(PROMPT_DIR):
        return []

    templates = []
    for root, _, files in os.walk(PROMPT_DIR):
        for f in files:
            if f.endswith(".txt"):
                rel = os.path.relpath(os.path.join(root, f), PROMPT_DIR)
                templates.append(rel.replace("\\", "/").replace(".txt", ""))

    return sorted(templates)


ENTAILMENT_TEMPLATE = "entailment/entailment_binary"
LITERAL_TEMPLATE = "literal/literal_binary"


def create_entailment_binary_prompt(premise: str, hypothesis: str) -> str:
    """Binary entailment prompt (True/False)."""
    return load_prompt(ENTAILMENT_TEMPLATE, premise=premise, hypothesis=hypothesis)


def create_literal_binary_prompt(source_sentence: str, target_sentence: str) -> str:
    """Binary literal-translation prompt (True/False)."""
    return load_prompt(
        LITERAL_TEMPLATE,
        source_sentence=source_sentence,
        target_sentence=target_sentence,
    )


# ── Model ────────────────────────────────────────────────────────────────────

_tokenizer = None
_model = None


def _get_model():
    """Load the tokenizer and model once, on first use."""
    global _tokenizer, _model
    if _model is None:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        _tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
        # CRITICAL for batch generation
        if _tokenizer.pad_token is None:
            _tokenizer.pad_token = _tokenizer.eos_token
        _tokenizer.pad_token_id = _tokenizer.eos_token_id
        _tokenizer.padding_side = "left"  # Must be left for text generation
        _model = AutoModelForCausalLM.from_pretrained(
            MODEL_PATH,
            dtype="auto",
            device_map="auto",
        )
    return _tokenizer, _model


# ── Entailment judging ───────────────────────────────────────────────────────

def remove_thinking_llm(text: str) -> str:
    """Strip exactly one well-formed leading <think>...</think> block.

    Malformed or repeated thinking tags are NOT stripped — the text is
    returned unchanged so that strict parsing rejects it downstream.
    """
    match = re.match(r"\s*<think>(?:(?!</?think>).)*</think>(.*)\Z", text, re.DOTALL)
    remainder = match.group(1) if match else text
    if re.search(r"</?think>", remainder):
        return text
    return remainder


def parse_true_false(text):
    """Strictly parse a one-word True/False answer; None if anything else.

    The entire post-thinking output (minus trailing punctuation) must equal
    'true' or 'false' case-insensitively — ambiguous answers such as
    'not true; false' are rejected rather than guessed at.
    """
    ans = remove_thinking_llm(str(text)).strip().rstrip(".!,;:").strip("\"'").lower()
    if ans == "true":
        return True
    if ans == "false":
        return False
    return None


def generate_answer(prompt: str) -> str:
    """Send one prompt to the model; return the raw answer text."""
    tokenizer, model = _get_model()

    messages = [{"role": "user", "content": prompt}]

    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    model_inputs = tokenizer([text], return_tensors="pt").to(model.device)
    generated_ids = model.generate(**model_inputs, **GEN_KWARGS)
    output_ids = generated_ids[0][len(model_inputs.input_ids[0]):].tolist()
    
    return tokenizer.decode(output_ids, skip_special_tokens=True)


def prompt_query(premise: str, hypothesis: str) -> str:
    """Ask the model whether premise entails hypothesis; return the raw answer text."""
    return generate_answer(create_entailment_binary_prompt(premise, hypothesis))


def literal_query(source_sentence: str, target_sentence: str) -> str:
    """Ask the model whether target is a literal translation of source; return raw text."""
    return generate_answer(create_literal_binary_prompt(source_sentence, target_sentence))


def judge_entailment(premise: str, hypothesis: str):
    """Return True/False (or None if the model's answer was unparseable)."""
    return parse_true_false(prompt_query(premise, hypothesis))


if __name__ == "__main__":
    print("=" * 60)
    print("Available Prompt Templates")
    print("=" * 60)
    for t in list_available_templates():
        print(f"  {t}")
