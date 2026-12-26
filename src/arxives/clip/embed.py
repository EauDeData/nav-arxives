"""Embeds photos and names for the archive.

    arxives-embed --paths configs/paths.yaml                          one process
    arxives-embed --paths configs/paths.yaml --split test --add      once, for an opened test

Start it once per GPU to share the work: every process takes the next free block.  It can be
stopped and started again.  The result goes to ``vectors`` in the paths file; ``clip_weights``
there decides between plain and fine-tuned CLIP.
"""

from __future__ import annotations

import argparse
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from arxives.archive.vectors import Vectors
from arxives.bench.guard import check
from arxives.config import Paths
from arxives.data.collection import Collection
from arxives.data.photos import PhotoReader

BLOCK, BATCH, NAME_BATCH = 8192, 128, 1024


def embed_photos(encoder, read_square, photo_ids: list[int], pool, batch: int = BATCH
                 ) -> np.ndarray:
    """One vector per photo; zeros for a photo that cannot be read."""
    def read(q):
        try:
            return read_square(q)
        except (OSError, ValueError):
            return None

    out = None
    for i in range(0, len(photo_ids), batch):
        images = list(pool.map(read, photo_ids[i:i + batch]))
        good = [j for j, image in enumerate(images) if image is not None]
        if not good:
            continue
        vectors = encoder.images([images[j] for j in good]).half().cpu().numpy()
        if out is None:
            out = np.zeros((len(photo_ids), vectors.shape[1]), np.float16)
        out[[i + j for j in good]] = vectors
    if out is None:
        raise ValueError("none of the photos of this block could be read")
    return out


def embed_names(encoder, names: list[str]) -> torch.Tensor:
    parts = [encoder.names(names[i:i + NAME_BATCH]).half().cpu()
             for i in range(0, len(names), NAME_BATCH)]
    return torch.cat(parts)


def claim(path: Path) -> bool:
    """Marks a block as taken; false if another process has it."""
    try:
        os.close(os.open(path, os.O_CREAT | os.O_EXCL))
        return True
    except FileExistsError:
        return False


def main() -> None:
    from arxives.clip.model import ClipEncoder

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paths", required=True)
    parser.add_argument("--split", choices=("seen", "test"), default="seen",
                        help="seen = training and validation photos")
    parser.add_argument("--add", action="store_true", help="join the result to existing vectors")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.split == "test":
        check("test")
    paths = Paths.load(args.paths)
    collection, target = Collection.load(paths.collection), Path(paths.vectors)
    if target.exists() and not args.add:
        print(target, "exists already")
        return
    wanted = ("test",) if args.split == "test" else ("train", "val")
    ids = sorted(q for q, photo in collection.photos.items() if photo.split in wanted)
    ids = [ids[i] for i in np.random.RandomState(0).permutation(len(ids))]
    encoder = ClipEncoder(args.device, paths.clip_weights, paths.clip_model,
                          paths.clip_pretrained)
    read_square = PhotoReader(collection, paths.images).square
    parts = target.with_suffix(f".{args.split}_parts")
    parts.mkdir(parents=True, exist_ok=True)
    blocks = [ids[i:i + BLOCK] for i in range(0, len(ids), BLOCK)]
    with ThreadPoolExecutor(10) as pool:
        for b, block in enumerate(blocks):
            done, lock = parts / f"{b:04d}.npy", parts / f"{b:04d}.lock"
            if done.exists() or not claim(lock):
                continue
            draft = parts / f"{b:04d}.draft.npy"
            np.save(draft, embed_photos(encoder, read_square, block, pool))
            os.replace(draft, done)
            print(f"block {b + 1} of {len(blocks)}", flush=True)
    files = [parts / f"{b:04d}.npy" for b in range(len(blocks))]
    if not all(f.exists() for f in files):
        print("other processes are still at work, or stopped: then remove their .lock files "
              "and start again")
        return
    photos = torch.cat([torch.from_numpy(np.load(f)) for f in files])
    result = Vectors(torch.tensor(ids), photos, embed_names(encoder, collection.entries))
    if args.add:
        old = Vectors.load(target)
        if set(old.ids.tolist()) & set(ids):
            raise SystemExit("some of these photos have a vector already")
        result = Vectors(torch.cat([old.ids, result.ids]), torch.cat([old.photos, photos]),
                         old.names)
    draft = target.with_suffix(".draft")
    result.save(draft)
    os.replace(draft, target)
    print(len(result.ids), "photos and", len(result.names), "names ->", target)


if __name__ == "__main__":
    main()
