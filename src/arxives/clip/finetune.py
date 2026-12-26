"""Fine-tunes CLIP on the archive: the baseline to beat, and the eyes of the archive.

    arxives-clip-finetune --paths configs/paths.yaml --config configs/clip_finetune.yaml \\
        --out clip_weights.pt

It sees the same photos and texts that the archive shows to the navigator, and none of the
practice events.  Only the last blocks learn.  The saved weights are a mix of old and new ones.
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import random
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from arxives.bench.guard import load_questions
from arxives.clip.model import ARCHITECTURE, NAME_PROMPT, WEIGHTS, normaliser
from arxives.config import Paths, _fill
from arxives.data.collection import Collection
from arxives.data.photos import SIDE, PhotoReader

LAST = ("ln_post", "visual.proj", "ln_final", "text_projection", "logit_scale")


@dataclass
class FineTune:
    """Settings; the defaults are those of our baseline."""

    epochs: float = 2
    batch: int = 128
    lr: float = 2e-5
    image_blocks: int = 12
    text_blocks: int = 8
    layer_decay: float = 0.85
    weight_decay: float = 0.05
    mix: float = 0.75  # share of the new weights in the saved ones
    warm_up: int = 200
    seed: int = 0


@dataclass
class Pairs:
    """One batch: a photo, its description, and one name from its record."""

    photos: list[int]
    images: list[torch.Tensor]
    texts: list[str]
    names: list[int]  # entry, or -1


class PairLoader:
    """One photo per event and epoch, read ahead by background threads."""

    def __init__(self, collection: Collection, reader: PhotoReader, options: FineTune,
                 kept_out: set):
        self.collection, self.reader, self.batch = collection, reader, options.batch
        self.rng = random.Random(options.seed)
        events = collections.defaultdict(list)
        for q, photo in collection.photos.items():
            described = photo.text or photo.entries
            if photo.split == "train" and photo.event not in kept_out and described:
                events[photo.event].append(q)
        self.events, self.keys = events, list(events)
        self.per_epoch = len(self.keys) // self.batch
        if not self.per_epoch:
            raise ValueError(f"only {len(self.keys)} events: fewer than one batch")
        self.threads = ThreadPoolExecutor(10)

    def _batches(self):
        while True:
            self.rng.shuffle(self.keys)
            for i in range(self.per_epoch):
                keys = self.keys[i * self.batch:(i + 1) * self.batch]
                yield [self.rng.choice(self.events[k]) for k in keys]

    def _read(self, photo_id: int) -> torch.Tensor | None:
        try:
            image = self.reader.read(photo_id)
        except (OSError, ValueError):
            return None  # a photo that cannot be read is left out
        return torch.from_numpy(np.array(image)).permute(2, 0, 1)

    def _load(self, photo_ids: list[int]) -> Pairs:
        read = zip(photo_ids, self.threads.map(self._read, photo_ids))
        good = [(q, image) for q, image in read if image is not None]
        texts, names = [], []
        for q, _ in good:
            photo = self.collection.photos[q]
            first = photo.entries[0] if photo.entries else None
            texts.append(photo.text or NAME_PROMPT.format(self.collection.entries[first]))
            names.append(self.rng.choice(photo.entries) if photo.entries else -1)
        return Pairs([q for q, _ in good], [image for _, image in good], texts, names)

    def __iter__(self):
        batches = self._batches()
        with ThreadPoolExecutor(3) as ahead:
            waiting = collections.deque(ahead.submit(self._load, next(batches))
                                        for _ in range(6))
            while True:
                yield waiting.popleft().result()
                waiting.append(ahead.submit(self._load, next(batches)))


def several_right(scores: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    """Cross entropy where a row may have several right columns; rows without any are left out."""
    rows = right.any(1)
    all_columns = scores.logsumexp(1)
    right_columns = scores.masked_fill(~right, -torch.inf).logsumexp(1)
    return (all_columns - right_columns)[rows].mean()


def contrastive_loss(images: torch.Tensor, texts: torch.Tensor, names: torch.Tensor,
                     scale: torch.Tensor, same_text: torch.Tensor, shows: torch.Tensor,
                     has_name: torch.Tensor) -> torch.Tensor:
    """Photo with description, and photo with name, in both directions.

    same_text   [i, j]: photos i and j have the same description
    shows       [i, j]: the record of photo i has the name drawn for photo j
    has_name    [j]: a name was drawn for photo j
    """
    by_text = scale * images @ texts.T
    by_name = (scale * images @ names.T).masked_fill(~has_name[None], -1e4)
    text_loss = several_right(by_text, same_text) + several_right(by_text.T, same_text)
    name_loss = (several_right(by_name, shows)
                 + several_right(by_name.T[has_name], shows.T[has_name]))
    return text_loss / 2 + name_loss / 2


def relations(collection: Collection, pairs: Pairs, device):
    """-> (same_text, shows, has_name) for :func:`contrastive_loss`."""
    names, texts, n = pairs.names, pairs.texts, len(pairs.photos)
    entries = [set(collection.photos[q].entries) for q in pairs.photos]
    same = [[i == j or texts[i] == texts[j] for j in range(n)] for i in range(n)]
    shows = [[names[j] >= 0 and names[j] in entries[i] for j in range(n)] for i in range(n)]
    return (torch.tensor(same, device=device), torch.tensor(shows, device=device),
            torch.tensor([name >= 0 for name in names], device=device))


def trainable_groups(model, options: FineTune) -> list[dict]:
    """Opens the last blocks; earlier ones learn more slowly.  Everything else is frozen."""
    model.requires_grad_(False)
    depth = {True: len(model.visual.transformer.resblocks), False: len(model.transformer.resblocks)}
    opened = {True: options.image_blocks, False: options.text_blocks}
    groups = []
    for name, weight in model.named_parameters():
        visual = name.startswith("visual.")
        if "resblocks." in name:
            block = int(name.split("resblocks.")[1].split(".")[0])
        else:
            block = depth[visual] if any(part in name for part in LAST) else -1
        if block >= depth[visual] - opened[visual]:
            weight.requires_grad_(True)
            slower = options.layer_decay ** max(0, depth[visual] - 1 - block)
            decay = options.weight_decay if weight.ndim > 1 else 0.0
            groups.append(dict(params=[weight], base=options.lr * slower, weight_decay=decay))
    return groups


def to_pixels(images: list[torch.Tensor], mean, std) -> torch.Tensor:
    squares = []
    for image in images:
        x = image[None].to(mean.device, non_blocking=True).float()
        if x.shape[-2:] != (SIDE, SIDE):
            x = F.interpolate(x, (SIDE, SIDE), mode="bicubic", antialias=True)
        squares.append(x.clamp(0, 255))
    return torch.cat(squares).div(255).sub(mean).div(std)


def train(collection: Collection, reader: PhotoReader, options: FineTune, kept_out: set,
          device: str = "cuda") -> dict[str, torch.Tensor]:
    """-> the changed weights, mixed with the original ones."""
    import open_clip

    torch.manual_seed(options.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    model = open_clip.create_model(ARCHITECTURE, pretrained=WEIGHTS).to(device)
    tokenizer = open_clip.get_tokenizer(ARCHITECTURE)
    mean, std = normaliser(device)
    groups = trainable_groups(model, options)
    learned = {n: p for n, p in model.named_parameters() if p.requires_grad}
    original = {n: p.detach().cpu().clone() for n, p in learned.items()}
    optimiser = torch.optim.AdamW(groups, lr=options.lr, betas=(0.9, 0.98), fused=True)
    model.set_grad_checkpointing(True)
    loader = PairLoader(collection, reader, options, kept_out)
    steps = int(options.epochs * loader.per_epoch)
    losses, started = collections.deque(maxlen=50), time.time()
    print(len(loader.keys), "events,", steps, "steps", flush=True)
    for step, pairs in enumerate(loader):
        if step == steps:
            break
        rate = min((step + 1) / options.warm_up, 0.5 + 0.5 * math.cos(math.pi * step / steps))
        for group in optimiser.param_groups:
            group["lr"] = group["base"] * rate
        entries = collection.entries
        names = [NAME_PROMPT.format(entries[e]) if e >= 0 else "" for e in pairs.names]
        with torch.autocast("cuda", torch.bfloat16):
            images = model.encode_image(to_pixels(pairs.images, mean, std))
            words = model.encode_text(tokenizer(pairs.texts + names).to(device))
        texts, names = F.normalize(words.float(), dim=-1).chunk(2)
        loss = contrastive_loss(F.normalize(images.float(), dim=-1), texts, names,
                                model.logit_scale.exp().clamp(max=100),
                                *relations(collection, pairs, device))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(learned.values()), 1.0)
        optimiser.step()
        optimiser.zero_grad(set_to_none=True)
        losses.append(float(loss))
        if step % 100 == 99:
            speed = (step + 1) * options.batch / (time.time() - started)
            print(json.dumps(dict(step=step + 1, of=steps, loss=round(np.mean(losses), 3),
                                  photos_per_second=round(speed))), flush=True)
    mix = options.mix
    return {n: (original[n] * (1 - mix) + p.detach().cpu() * mix).half()
            for n, p in learned.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paths", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    paths = Paths.load(args.paths)
    with open(args.config) as f:
        options = _fill(FineTune, yaml.safe_load(f), args.config)
    collection = Collection.load(paths.collection)
    practice = load_questions(paths.bench, "single", "practice")
    kept_out = collection.events(q["photo"] for q in practice)
    reader = PhotoReader(collection, paths.images)
    torch.save(train(collection, reader, options, kept_out), args.out)
    print("weights ->", args.out)


if __name__ == "__main__":
    main()
