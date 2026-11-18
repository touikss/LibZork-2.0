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

    def __call__(self, history, infos=None):
        return self.act_batch([history])[0]

    @torch.inference_mode()
    def act_batch(self, histories, infos=None):
        """One action per history. The prompts are generated together, in a single batch."""
        self.model.eval()

        prompts = [
            self.tokenizer.apply_chat_template(
                truncate_history(history, self.max_turns), add_generation_prompt=True, tokenize=False
            )
            for history in histories
        ]
        inputs = self.tokenizer(
            prompts, return_tensors="pt", padding=True, padding_side="left", add_special_tokens=False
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
            pad_token_id=self.tokenizer.pad_token_id,
        )

        prompt_length = inputs["input_ids"].shape[1]
        texts = self.tokenizer.batch_decode(generated[:, prompt_length:], skip_special_tokens=True)
        return [clean_action(text) for text in texts]


def load_llm_policy(model_name, adapter_path=None, max_turns=None):
    """Base model if `adapter_path` is None, otherwise base model + LoRA adapter."""
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype="auto", device_map="auto")
    if adapter_path is not None:
        model = PeftModel.from_pretrained(model, adapter_path)
    return LLMPolicy(model, tokenizer, max_turns=max_turns)
