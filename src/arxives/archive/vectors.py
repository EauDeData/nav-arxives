"""The table of photo and name vectors that the archive and the CLIP baseline share."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch


@dataclass
class Vectors:
    """Unit-length CLIP vectors.  A row of zeros marks a photo that could not be read."""

    ids: torch.Tensor  # photo ids, one per row of ``photos``
    photos: torch.Tensor  # float16
    names: torch.Tensor  # float16, one row per entry of the collection

    def save(self, path: str | Path) -> None:
        torch.save(dict(ids=self.ids, photos=self.photos, names=self.names), path)

    @classmethod
    def load(cls, path: str | Path) -> "Vectors":
        return cls(**torch.load(path, weights_only=True))

    def only_known(self, photo_ids) -> "Vectors":
        """Without the photos that have no usable vector or are not in ``photo_ids``."""
        known = torch.tensor([i in photo_ids for i in self.ids.tolist()], dtype=torch.bool)
        keep = known & (self.photos.float().norm(dim=1) > 0.5)
        return Vectors(self.ids[keep], self.photos[keep], self.names)
