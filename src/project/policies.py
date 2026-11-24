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


class NoisyExpertPolicy(ExpertPolicy):
    """Expert that plays a mistake with probability `epsilon`, always followed by the expert's move (DART-style).

    A mistake is invalid (share `invalid_share`: admissible earlier, not anymore) or valid but off the expert's path.
    """

    SKIPPED_VERBS = {"look", "inventory", "examine", "eat"}

    def __init__(self, epsilon=0.2, invalid_share=0.5, seed=0):
        self.epsilon = epsilon
        self.invalid_share = invalid_share
        self.rng = random.Random(seed)
        self.seen = set()
        self.last_was_noise = False

    def __call__(self, history, infos):
        if len(history) == 2:
            self.seen, self.last_was_noise = set(), False

        expert = super().__call__(history, infos)
        admissible = {command.lower() for command in infos["admissible_commands"]}
        self.seen |= admissible

        if self.last_was_noise or self.rng.random() >= self.epsilon:
            self.last_was_noise = False
            return expert

        def allowed(command):
            return command != expert and command.split()[0] not in self.SKIPPED_VERBS

        invalid = sorted(command for command in self.seen - admissible if allowed(command))
        off_path = sorted(command for command in admissible if allowed(command))
        candidates = invalid if invalid and (self.rng.random() < self.invalid_share or not off_path) else off_path
        if not candidates:
            return expert
        self.last_was_noise = True
        return self.rng.choice(candidates)


class LLMPolicy:
    MAX_LENGTH_RATIO = 2

    def __init__(self, model, tokenizer, max_turns=None, max_new_tokens=16, temperature=0.0, max_batch_tokens=16384):
        self.model = model
        self.tokenizer = tokenizer
        self.max_turns = max_turns
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.max_batch_tokens = max_batch_tokens

    def __call__(self, history, infos=None):
        return self.act_batch([history])[0]

    @torch.inference_mode()
    def act_batch(self, histories, infos=None):
        """One action per history. Prompts of similar length are generated together."""
        self.model.eval()

        prompts = [
            self.tokenizer.apply_chat_template(
                truncate_history(history, self.max_turns), add_generation_prompt=True, tokenize=False
            )
            for history in histories
        ]
        token_ids = self.tokenizer(prompts, add_special_tokens=False)["input_ids"]

        actions = [None] * len(histories)
        for group in self.group_by_length(token_ids):
            texts = self.generate([token_ids[i] for i in group])
            for i, text in zip(group, texts):
                actions[i] = clean_action(text)
        return actions

    def group_by_length(self, token_ids):
        """Indices of the prompts, grouped by similar length (MAX_LENGTH_RATIO) and within max_batch_tokens."""
        order = sorted(range(len(token_ids)), key=lambda i: len(token_ids[i]))
        groups, group = [], []
        for i in order:
            length = len(token_ids[i]) + self.max_new_tokens
            too_long = group and len(token_ids[i]) > self.MAX_LENGTH_RATIO * len(token_ids[group[0]])
            too_big = group and (len(group) + 1) * length > self.max_batch_tokens
            if too_long or too_big:
                groups.append(group)
                group = []
            group.append(i)
        if group:
            groups.append(group)
        return groups

    def generate(self, token_ids):
        """Greedy (or sampled) continuation of each prompt, in one generate call. Returns the decoded texts."""
        length = max(len(ids) for ids in token_ids)
        pad_id = self.tokenizer.pad_token_id
        input_ids = torch.tensor([[pad_id] * (length - len(ids)) + ids for ids in token_ids], device=self.model.device)
        attention_mask = torch.tensor([[0] * (length - len(ids)) + [1] * len(ids) for ids in token_ids],
                                      device=self.model.device)

        sample = self.temperature > 0
        generated = self.model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=self.max_new_tokens,
            do_sample=sample,
            temperature=self.temperature if sample else None,
            top_p=1.0 if sample else None,
            top_k=0 if sample else None,
            repetition_penalty=1.0,
            pad_token_id=pad_id,
        )
        return self.tokenizer.batch_decode(generated[:, length:], skip_special_tokens=True)


def load_llm_policy(model_name, adapter_path=None, max_turns=None, max_batch_tokens=16384, temperature=0.0):
    """Base model if `adapter_path` is None, otherwise base model + LoRA adapter."""
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype="auto", device_map="auto")
    if adapter_path is not None:
        model = PeftModel.from_pretrained(model, adapter_path)
    return LLMPolicy(model, tokenizer, max_turns=max_turns, max_batch_tokens=max_batch_tokens, temperature=temperature)
