import random

import torch

from core import clean_action, truncate_history


class RandomPolicy:
    """Lower bound. Uses admissible_commands, which the LLM never sees."""

    def __init__(self, seed=0):
        self.rng = random.Random(seed)

    def __call__(self, history, infos):
        return self.rng.choice(infos["admissible_commands"])


class ExpertPolicy:
    def __call__(self, history, infos):
        commands = infos["policy_commands"]
        if not commands:
            raise ValueError("ExpertPolicy: no expert command available from this state.")
        return clean_action(commands[0])


class LLMPolicy:
    def __init__(self, model, tokenizer, max_turns=None, max_new_tokens=16, temperature=0.0):
        self.model = model
        self.tokenizer = tokenizer
        self.max_turns = max_turns
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature

    @torch.inference_mode()
    def __call__(self, history, infos=None):
        self.model.eval()

        messages = truncate_history(history, self.max_turns)
        inputs = self.tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True,
        ).to(self.model.device)

        sample = self.temperature > 0
        generated = self.model.generate(
            **inputs,
            max_new_tokens=self.max_new_tokens,
            do_sample=sample,
            temperature=self.temperature if sample else None,
            top_p=None,
            top_k=None,
            repetition_penalty=1.0,
        )

        prompt_length = inputs["input_ids"].shape[1]
        text = self.tokenizer.decode(generated[0, prompt_length:], skip_special_tokens=True)
        return clean_action(text)


def load_llm_policy(model_name, adapter_path=None, max_turns=None):
    """Base model if `adapter_path` is None, otherwise base model + LoRA adapter."""
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype="auto", device_map="auto")
    if adapter_path is not None:
        model = PeftModel.from_pretrained(model, adapter_path)
    return LLMPolicy(model, tokenizer, max_turns=max_turns)
