"""A stand-in for vLLM: a tokenizer of letters and a player that acts at random."""

from __future__ import annotations

import random
import re
from types import SimpleNamespace

SPECIAL = {"<|im_start|>": 151644, "<|im_end|>": 151645, "<|vision_start|>": 151652,
           "<|vision_end|>": 151653, "<|image_pad|>": 151655}
SPLIT = re.compile("(" + "|".join(map(re.escape, SPECIAL)) + ")")
WORDS = {v: k for k, v in SPECIAL.items()}


class LetterTokenizer:
    def encode(self, text, add_special_tokens=False):
        out = []
        for part in SPLIT.split(text):
            out += [SPECIAL[part]] if part in SPECIAL else [ord(c) % 50000 for c in part]
        return out

    def convert_tokens_to_ids(self, token):
        return SPECIAL[token]

    def decode(self, ids):
        return "".join(WORDS.get(i) or chr(i) for i in ids)


class RandomLLM:
    """Writes one plausible action per turn; repeatable, with the interface of vLLM."""

    def __init__(self, seed: int = 0, names=("Alda Vantor", "Tolvic", "Port Almar", "1950")):
        self.rng, self.tokenizer, self.names = random.Random(seed), LetterTokenizer(), names

    def get_tokenizer(self):
        return self.tokenizer

    def write(self, prompt: str) -> str:
        rng, last = self.rng, prompt.rsplit("<|im_start|>user\n", 1)[-1]
        name, other = rng.choice(self.names), rng.choice(self.names)
        if "research puzzles" in prompt:
            steps = re.findall(r"([a-z][a-z ]*?) \(\d+\)", last) or re.findall(
                r"(\w+) in this photo", last)
            if "only undo" in last:
                return '<action>{"tool":"undo"}</action>'
            if not steps or rng.random() < 0.3 or '"finish" now' in last:
                return 'Done. <action>{"tool":"finish"}</action>'
            return f'<action>{{"tool":"take","step":"{rng.choice(steps)}"}}</action>'
        if "You write tasks" in prompt:
            return rng.choice((
                '<action>{"tool":"propose","question":"Who stands beside the tall bridge?"}'
                "</action>", '<action>{"tool":"similar"}</action>'))
        if '"answer" now' in last or "answer now" in last:
            return f'<action>{{"tool":"answer","entry":"{name}"}}</action>'
        return rng.choice((
            '<action>{"tool":"similar"}</action>',
            '<action>{"tool":"part","name":"boat"}</action>',
            '<action>{"tool":"part","name":"ghost"}</action>',
            '<action>{"tool":"like","query":"a bridge"}</action>',
            f'<action>{{"tool":"search","query":"{name}","from":1930,"to":1950}}</action>',
            f'I look. <action>{{"tool":"open","entry":"{name}"}}</action>',
            f'<action>{{"tool":"find","entry":"{name}","other":"{other}"}}</action>',
            f'<action>{{"tool":"compare","entries":["{name}","{other}"]}}</action>',
            '<action>{"tool":"read_text"}</action>', "I do not know what to do.",
            f'<action>"open","entry":"{name}"</action>',
            f'<action>{{"tool":"answer","entry":"{name}"}}</action>',
        ))

    def generate(self, prompts, sampling, lora_request=None, use_tqdm=False):
        out = []
        for prompt in prompts:
            text = self.write(self.tokenizer.decode(prompt["prompt_token_ids"]))
            ids = self.tokenizer.encode(text)
            if self.rng.random() < 0.9:  # sometimes cut off
                ids.append(SPECIAL["<|im_end|>"])
            logprobs = [{i: SimpleNamespace(logprob=-self.rng.random())} for i in ids]
            out.append(SimpleNamespace(outputs=[SimpleNamespace(
                token_ids=ids, text=text, logprobs=logprobs)]))
        return out


class RandomEngine:
    """The interface of ``arxives.play.engine.Engine``."""

    def __init__(self, seed=0, **options):
        from arxives.play.engine import TokenRecorder

        self.llm, self.record = RandomLLM(seed, **options), TokenRecorder

    def sampler(self, max_tokens=90, min_p=0.0, adapter=None):
        return self.record(self.llm, None, adapter)

    def greedy(self, adapter=None, max_tokens=220):
        return self.record(self.llm, None, adapter)
