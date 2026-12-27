"""The learner: policy gradient on the attempts that the actor writes.  One LoRA per role.

Several learners of a role share a round: each takes a part of the batches, the gradients are
added up (gloo, over the CPU), and all make the same step.  ``launch.py`` starts them.
"""

from __future__ import annotations

import argparse
import collections
import contextlib
import datetime
import os
import time
from dataclasses import dataclass
from pathlib import Path

import torch

from arxives.config import Learner, Paths, Stage
from arxives.rl import credit, runs

# the language model only: the eyes stay as they are
TARGETS = (r".*language_model.*\."
           r"(q_proj|k_proj|v_proj|o_proj|up_proj|down_proj|gate_proj)")
IMAGE_TOKEN, PAD_TOKEN = 151655, 151643
IMAGE_ROOM = 144  # image tokens to reckon with when filling a batch
CLIP_LOW, CLIP_HIGH = 0.8, 1.2
WARM_UP = 10  # updates


@dataclass
class Batch:
    """Padded attempts.  ``written``, ``old`` and ``advantage`` belong to the input tokens."""

    inputs: dict
    written: torch.Tensor
    old: torch.Tensor
    advantage: torch.Tensor


def usable(roll: dict, longest: int) -> list[dict]:
    """Adds the credit of every token and leaves out what teaches nothing; shortest first."""
    if roll["imitate"]:
        turns, scale = roll["imitate"], 1.0
    else:
        turns = credit.turn_advantages(roll["rewards"], roll["group"])
        scale = credit.spread(turns)
    out = []
    for attempt, values in zip(roll["attempts"], turns):
        advantage = credit.per_token(values, attempt["written"], scale)
        if len(attempt["tokens"]) < longest and any(abs(a) > 1e-6 for a in advantage):
            out.append(dict(attempt, advantage=advantage))
    return sorted(out, key=lambda a: len(a["tokens"]))


def fill_batches(attempts: list[dict], budget: int) -> list[list[dict]]:
    """Batches of attempts of similar length, up to ``budget`` tokens with padding."""
    batches, batch = [], []
    for attempt in attempts:
        if batch and (len(attempt["tokens"]) + IMAGE_ROOM) * (len(batch) + 1) > budget:
            batches.append(batch)
            batch = []
        batch.append(attempt)
    return batches + [batch] if batch else batches


def my_batches(batches: list[list[dict]], rank: int, shares: list[float]) -> list[list[dict]]:
    """Gives the largest batch left to whoever is freest, for GPUs of different speed."""
    def size(batch):
        return len(batch) * len(batch[-1]["tokens"])

    load, mine = [0.0] * len(shares), []
    for batch in sorted(batches, key=lambda b: -size(b)):
        j = min(range(len(shares)), key=lambda j: (load[j] + size(batch)) / shares[j])
        load[j] += size(batch)
        if j == rank:
            mine.append(batch)
    return mine


def pack(attempts: list[dict], image_processor, read_photo, device, dtype) -> Batch:
    """Pads the attempts and puts the image tokens in place."""
    images = image_processor(images=[read_photo(a["photo"]) for a in attempts],
                             return_tensors="pt")
    sizes = (images["image_grid_thw"].prod(1) // 4).tolist()
    rows = []
    for a, n in zip(attempts, sizes):
        i = a["tokens"].index(IMAGE_TOKEN)

        def widen(values, filler, i=i, n=n):
            return values[:i] + [filler] * n + values[i + 1:]

        rows.append((widen(a["tokens"], IMAGE_TOKEN), widen(a["written"], 0),
                     widen(a["logprobs"], 0.0), widen(a["advantage"], 0.0)))
    longest = max(len(row[0]) for row in rows)

    def column(j, filler, kind):
        padded = [row[j] + [filler] * (longest - len(row[j])) for row in rows]
        return torch.tensor(padded, dtype=kind, device=device)

    ids = column(0, PAD_TOKEN, torch.long)
    inputs = dict(
        input_ids=ids, mm_token_type_ids=(ids == IMAGE_TOKEN).int(),
        pixel_values=images["pixel_values"].to(device, dtype),
        image_grid_thw=images["image_grid_thw"].to(device),
    )
    return Batch(inputs, column(1, 0, torch.float), column(2, 0.0, torch.float),
                 column(3, 0.0, torch.float))


def policy_loss(logits: torch.Tensor, chosen: torch.Tensor, old: torch.Tensor,
                advantage: torch.Tensor, total: int, entropy_weight: float, imitate: bool = False
                ) -> tuple[torch.Tensor, dict[str, float]]:
    """The clipped policy-gradient loss over the tokens that the model wrote.

    logits     one row per written token
    chosen     the tokens that were written
    old        their log-probabilities when they were sampled
    total      number of written tokens in the whole round, over all learners
    """
    everything = logits.float().log_softmax(-1)
    new = everything.gather(1, chosen[:, None])[:, 0]
    ratio = (new - old).clamp(-5, 5).exp()
    if imitate:
        loss = -(new * advantage).sum() / total
    else:
        entropy = -(everything.exp() * everything).sum(-1)
        clipped = ratio.clamp(CLIP_LOW, CLIP_HIGH) * advantage
        loss = -torch.minimum(ratio * advantage, clipped).sum() / total
        loss = loss - entropy_weight * entropy.sum() / total
    with torch.no_grad():
        stats = dict(kl=float((old - new).sum()) / total,
                     clipped=float(((ratio - 1).abs() > 0.2).float().sum()) / total,
                     surprise=float(-new.sum()) / total)
    return loss, stats


class RoleLearner:
    """Trains the adapter of one role."""

    def __init__(self, model, image_processor, read_photo, options: Learner, folder: Path,
                 rank: int = 0, shares: list[float] | None = None, step: int = 0):
        self.model, self.base = model, model.get_base_model()
        self.image_processor, self.read_photo = image_processor, read_photo
        self.options, self.folder = options, Path(folder)
        self.rank, self.shares, self.step = rank, shares or [1.0], step
        self.origin = step
        self.weights = [p for p in model.parameters() if p.requires_grad]
        self.device, self.dtype = self.weights[0].device, torch.bfloat16
        self.optimiser = torch.optim.AdamW(self.weights, lr=options.lr, weight_decay=0.0,
                                           betas=(0.9, 0.99))
        self.bonus = credit.EntropyBonus(options.entropy, options.entropy_control)
        self.average: list[torch.Tensor] | None = None

    # ---- one round -----------------------------------------------------------------------------
    def learn(self, roll: dict) -> dict:
        """One round of attempts: one or more updates."""
        started, imitate = time.time(), bool(roll["imitate"])
        attempts = usable(roll, self.options.longest)
        batches = fill_batches(attempts, self.options.budget)
        total = sum(sum(a["written"]) for a in attempts) or 1
        mine = my_batches(batches, self.rank, self.shares)
        weight = self.bonus.current()
        for turn in range(1 if imitate else self.options.passes):
            stats = collections.Counter()
            for batch in mine:
                stats.update(self._backward(batch, total, weight, imitate))
            stats = self._share(stats)
            grad = self._update(imitate)
            if turn == 0:
                self.bonus.observe(stats["surprise"])
            if self._agree(stats["kl"] > self.options.max_kl):
                break  # moved far enough from the attempts
        self.step += 1
        if self.options.ema and self.rank == 0:
            self._average()
        return dict(step=self.step, played_with=roll["version"], grad=grad, tokens=total,
                    batches=len(batches), entropy_weight=weight,
                    seconds=time.time() - started, **stats)

    def _backward(self, attempts, total, weight, imitate) -> dict[str, float]:
        batch = pack(attempts, self.image_processor, self.read_photo, self.device, self.dtype)
        with torch.autocast(self.device.type, torch.bfloat16):
            hidden = self.base.model(**batch.inputs, use_cache=False).last_hidden_state[:, :-1]
        # position t predicts token t + 1; the output layer runs only where the model wrote
        mask = batch.written[:, 1:] > 0
        logits = self.base.lm_head(hidden[mask])
        loss, stats = policy_loss(logits, batch.inputs["input_ids"][:, 1:][mask],
                                  batch.old[:, 1:][mask], batch.advantage[:, 1:][mask],
                                  total, weight, imitate)
        loss.backward()
        return stats

    def _share(self, stats) -> dict[str, float]:
        """Adds up gradients and figures of all learners of the role."""
        names = ("kl", "clipped", "surprise")
        values = [float(stats[n]) for n in names]
        if len(self.shares) > 1:
            import torch.distributed as dist

            flat = [(p.grad if p.grad is not None else torch.zeros_like(p)).flatten().float()
                    for p in self.weights]
            flat = torch.cat(flat).cpu()
            dist.all_reduce(flat)
            i = 0
            for p in self.weights:
                p.grad = flat[i:i + p.numel()].view_as(p).to(p)
                i += p.numel()
            both = torch.tensor(values, dtype=torch.float32)
            dist.all_reduce(both)
            values = both.tolist()
        return dict(zip(names, values))

    def _agree(self, stop: bool) -> bool:
        """Rank 0 decides for all: learners that disagree would wait for each other for ever."""
        if len(self.shares) == 1:
            return stop
        import torch.distributed as dist

        word = torch.tensor([float(stop)])
        dist.broadcast(word, 0)
        return bool(word[0] > 0)

    def _update(self, imitate: bool) -> float:
        norm = float(torch.nn.utils.clip_grad_norm_(self.weights, 1.0))
        warm_up = self.options.lr * min(1, (self.step + 1) / WARM_UP)
        for group in self.optimiser.param_groups:
            group["lr"] = self.options.warm_lr if imitate else warm_up
        self.optimiser.step()
        self.optimiser.zero_grad()
        return norm

    @torch.no_grad()
    def _average(self) -> None:
        """Running average of the weights.  It starts afresh when a run is (re)started."""
        if self.average is None or self.step <= self.origin + 2:
            self.average = [p.detach().clone() for p in self.weights]
        else:
            for mean, p in zip(self.average, self.weights):
                mean.lerp_(p.detach(), 1 - self.options.ema)

    # ---- files ---------------------------------------------------------------------------------
    def _save_as(self, name: str) -> None:
        draft = self.folder / f"draft_{name}"
        self.model.save_pretrained(draft)
        os.rename(draft, self.folder / name)

    def save(self) -> None:
        """Writes the adapter, and the averaged one; removes old ones."""
        keep = self.options.keep_every
        self._save_as(f"lora_{self.step}")
        if self.average is not None:
            with torch.no_grad():
                current = [p.detach().clone() for p in self.weights]
                for p, mean in zip(self.weights, self.average):
                    p.copy_(mean)
                self._save_as(f"ema_{self.step}")
                for p, value in zip(self.weights, current):
                    p.copy_(value)
            runs.prune(self.folder, "ema", self.step, keep)
        runs.prune(self.folder, "lora", self.step, keep)

    # ---- the main loop -------------------------------------------------------------------------
    def run(self) -> None:
        """Takes the oldest round that waits, until the actor says that the run is over."""
        import torch.distributed as dist

        together = len(self.shares) > 1
        while self.step < self.options.max_steps:
            path, over = None, False
            if self.rank == 0:
                over = runs.finished(self.folder.parent) is not None
                waiting = runs.rolls(self.folder)
                if not waiting and not over:
                    time.sleep(0.5)
                    continue
                path = None if over else waiting[0]
            if together:
                message = [None if path is None else str(path)]
                dist.broadcast_object_list(message, 0)
                path = message[0]
            if path is None:
                break
            figures = self.learn(torch.load(path, weights_only=True))
            if self.rank == 0:
                self.save()
                os.remove(path)
                runs.log(self.folder, "learn", **figures)
        print("learner stops at update", self.step, flush=True)


def load_model(name: str, options: Learner, adapter: Path | None, device: str = "cuda"):
    """The frozen base model with a new or an existing LoRA on the language part."""
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForImageTextToText

    model = AutoModelForImageTextToText.from_pretrained(name, dtype=torch.bfloat16,
                                                        attn_implementation="sdpa").to(device)
    if adapter:
        model = PeftModel.from_pretrained(model, adapter, is_trainable=True)
    else:
        model = get_peft_model(model, LoraConfig(r=options.rank, lora_alpha=options.rank,
                                                 target_modules=TARGETS))
    if options.checkpointing:
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs=dict(use_reentrant=False))
        model.enable_input_require_grads()
    return model.train()


@contextlib.contextmanager
def process_group(size: int):
    """Connects the learners of a role; RANK, MASTER_ADDR and MASTER_PORT come from outside."""
    if size > 1:
        import torch.distributed as dist

        dist.init_process_group("gloo", timeout=datetime.timedelta(hours=2))
        yield
        dist.destroy_process_group()
    else:
        yield


def main() -> None:
    from transformers import AutoImageProcessor

    from arxives.data.collection import Collection
    from arxives.data.photos import PhotoReader

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=runs.ROLES)
    parser.add_argument("--paths", required=True)
    parser.add_argument("--stage", required=True)
    args = parser.parse_args()
    paths, stage = Paths.load(args.paths), Stage.load(args.stage)
    solving = args.role == runs.SOLVER
    options = stage.solver if solving else stage.proposer
    shares = stage.hardware.solver_shares if solving else [1.0]
    rank = int(os.environ.get("RANK", 0))
    folder = Path(paths.runs) / stage.run / args.role
    folder.mkdir(parents=True, exist_ok=True)
    with process_group(len(shares)):
        torch.manual_seed(stage.seed)
        known = runs.versions(folder)  # not empty after an interruption
        start = stage.start.solver if solving else stage.start.proposer
        adapter = folder / f"lora_{known[-1]}" if known else None
        if start and not known:
            adapter = runs.adapter(Path(paths.runs), start)
        model = load_model(stage.model, options, adapter)
        collection = Collection.load(paths.collection)
        learner = RoleLearner(model, AutoImageProcessor.from_pretrained(stage.model),
                              PhotoReader(collection, paths.images), options, folder, rank,
                              shares, known[-1] if known else 0)
        if start and not known:
            learner.step = 1  # the actor plays with the starting adapter as version 1
            if rank == 0:
                learner.save()
        learner.run()


if __name__ == "__main__":
    main()
