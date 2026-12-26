"""The model as a player: vLLM on token ids.

The learner must see exactly the tokens that were sampled, so the conversation is kept as token
ids and never decoded and encoded again.
"""

from __future__ import annotations

from arxives.config import BASE_MODEL
from arxives.play.loop import Episode

IMAGE = "<|vision_start|><|image_pad|><|vision_end|>"
ASSISTANT = "<|im_start|>assistant\n"


class TokenRecorder:
    """``generate`` function for :class:`Player`, over a vLLM engine (or anything alike).

    Every episode gets its tokens, which of them the model wrote, and their log-probabilities at
    that moment.
    """

    def __init__(self, llm, sampling, lora=None):
        self.llm, self.sampling, self.lora = llm, sampling, lora
        self.tokenizer = llm.get_tokenizer()
        self.end = self.tokenizer.convert_tokens_to_ids("<|im_end|>")
        self.turn = self._encode(ASSISTANT)

    def _encode(self, text: str) -> list[int]:
        return self.tokenizer.encode(text, add_special_tokens=False)

    @staticmethod
    def _add(episode: Episode, ids: list[int], written: int, logprobs=None) -> None:
        episode.tokens += ids
        episode.written += [written] * len(ids)
        episode.logprobs += logprobs or [0.0] * len(ids)

    def _prompt(self, episode: Episode) -> list[int]:
        """The conversation so far; the hint of a warm-up round is not recorded."""
        if not episode.hint:
            return episode.tokens
        hint = (f'<|im_start|>user\n(Use the tool "{episode.hint}" in this turn, with a sensible '
                f"input. Do not mention this instruction.)<|im_end|>\n")
        return episode.tokens[:-len(self.turn)] + self._encode(hint) + self.turn

    def __call__(self, episodes: list[Episode], images: list) -> list[str]:
        for e in episodes:
            if not e.tokens:
                system, first = e.messages[0]["content"], e.messages[1]["content"][1]["text"]
                text = (f"<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n"
                        f"{IMAGE}{first}<|im_end|>\n{ASSISTANT}")
            else:  # nothing in the archive may pass for a control token
                reply = e.messages[-1]["content"].replace("<|", "< |")
                text = f"\n<|im_start|>user\n{reply}<|im_end|>\n{ASSISTANT}"
            self._add(e, self._encode(text), 0)
        prompts = [dict(prompt_token_ids=self._prompt(e), multi_modal_data=dict(image=image))
                   for e, image in zip(episodes, images)]
        results = self.llm.generate(prompts, self.sampling, lora_request=self.lora,
                                    use_tqdm=False)
        texts = []
        for e, result in zip(episodes, results):
            output = result.outputs[0]
            ids = list(output.token_ids)
            logprobs = None
            if output.logprobs:
                logprobs = [at[token].logprob for at, token in zip(output.logprobs, ids)]
            self._add(e, ids, 1, logprobs)
            texts.append(output.text)
            if not ids or ids[-1] != self.end:  # cut off: close the turn
                self._add(e, [self.end], 0)
        return texts


class Engine:
    """vLLM with exchangeable LoRA adapters."""

    def __init__(self, model: str = BASE_MODEL, max_model_len: int = 12288,
                 gpu_memory: float = 0.88, max_rank: int = 128, max_loras: int = 3,
                 seed: int = 0):
        from vllm import LLM

        self.llm = LLM(
            model, max_model_len=max_model_len, gpu_memory_utilization=gpu_memory,
            enable_lora=True, max_lora_rank=max_rank, max_loras=max_loras,
            limit_mm_per_prompt=dict(image=1, video=0), enable_prefix_caching=True, seed=seed,
        )

    def sampler(self, max_tokens: int = 90, min_p: float = 0.0, adapter=None) -> TokenRecorder:
        """Plays with chance, for training.  ``adapter`` = (name, number, folder) or ``None``.

        vLLM reports the log-probabilities *before* ``min_p`` cuts the tail off.  The learner then
        sees tokens it can make less likely but never samples again; with ``min_p`` > 0 we saw the
        randomness of the policy grow.  Leave it at 0.
        """
        from vllm import SamplingParams

        sampling = SamplingParams(temperature=1.0, min_p=min_p, max_tokens=max_tokens, logprobs=0)
        return TokenRecorder(self.llm, sampling, self._lora(adapter))

    def greedy(self, adapter=None, max_tokens: int = 220) -> TokenRecorder:
        """Plays the most likely words, for exams."""
        from vllm import SamplingParams

        sampling = SamplingParams(temperature=0.0, max_tokens=max_tokens)
        return TokenRecorder(self.llm, sampling, self._lora(adapter))

    @staticmethod
    def _lora(adapter):
        if adapter is None:
            return None
        from vllm.lora.request import LoRARequest

        return LoRARequest(adapter[0], adapter[1], str(adapter[2]))
