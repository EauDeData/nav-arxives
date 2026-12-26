"""Reading photos from disk."""

from __future__ import annotations

import functools
import time
from pathlib import Path

import numpy as np
from PIL import Image

from arxives.data.collection import Collection

SIDE = 378  # pixels: what the archive's CLIP sees


def patiently(read, tries: int = 60, wait: float = 10.0):
    """Calls ``read`` again when a shared disk drops out.  A missing file fails at once."""
    for attempt in range(tries):
        try:
            return read()
        except FileNotFoundError:
            raise
        except OSError as error:
            if attempt == tries - 1:
                raise
            if attempt % 6 == 0:
                print("disk not answering, trying again:", repr(error)[:160], flush=True)
            time.sleep(wait)


class PhotoReader:
    """Photos by id, as RGB images; the last ones read stay in memory."""

    def __init__(self, collection: Collection, folder: str | Path, cache: int = 2048):
        self.collection, self.folder = collection, Path(folder)
        self.cached = functools.lru_cache(cache)(self.read)

    def read(self, photo_id: int) -> Image.Image:
        name = self.collection.photos[photo_id].file
        if not name:
            raise ValueError(f"photo {photo_id} has no file")
        return patiently(lambda: Image.open(self.folder / name).convert("RGB"))

    def __call__(self, photo_id: int) -> Image.Image:
        return self.cached(photo_id)

    def square(self, photo_id: int) -> np.ndarray:
        """The whole photo squeezed into a square (SIDE x SIDE x 3, uint8)."""
        image = self.read(photo_id)
        if image.size != (SIDE, SIDE):
            image = image.resize((SIDE, SIDE), Image.BICUBIC)
        return np.array(image)
