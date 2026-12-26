"""The CLIP model behind the archive (open_clip, DFN5B ViT-H/14 at 378 pixels)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ARCHITECTURE, WEIGHTS = "ViT-H-14-378-quickgelu", "dfn5b"
MEAN = (0.48145466, 0.4578275, 0.40821073)
STD = (0.26862954, 0.26130258, 0.27577711)
NAME_PROMPT = "A picture of {}"


def normaliser(device) -> tuple[torch.Tensor, torch.Tensor]:
    """CLIP's pixel mean and spread, ready to broadcast over a batch."""
    return tuple(torch.tensor(x, device=device).view(1, 3, 1, 1) for x in (MEAN, STD))


class ClipEncoder:
    """Unit-length vectors of texts and images.

    ``tuned`` is a file written by ``arxives.clip.finetune``: the changed weights only.  Another
    open_clip model may be named, for example a small one for a CPU; the published results use the
    default.
    """

    def __init__(self, device: str = "cuda", tuned: str | Path | None = None,
                 architecture: str = ARCHITECTURE, weights: str = WEIGHTS):
        import open_clip

        self.device, self.half = device, str(device).startswith("cuda")
        self.model = open_clip.create_model(architecture, pretrained=weights,
                                            precision="fp16" if self.half else "fp32")
        self.model = self.model.to(device).eval()
        if tuned:
            changed = torch.load(tuned, weights_only=True)
            wrong = self.model.load_state_dict(changed, strict=False).unexpected_keys
            if wrong:
                raise ValueError(f"{tuned} does not fit {architecture}: {wrong[:3]}")
        self.tokenizer = open_clip.get_tokenizer(architecture)
        size = self.model.visual.image_size
        self.side = size[0] if isinstance(size, (tuple, list)) else size
        self.mean, self.std = normaliser(device)

    @torch.no_grad()
    def text(self, texts: list[str]) -> torch.Tensor:
        tokens = self.tokenizer(texts).to(self.device)
        return F.normalize(self.model.encode_text(tokens).float(), dim=-1)

    @torch.no_grad()
    def names(self, names: list[str]) -> torch.Tensor:
        return self.text([NAME_PROMPT.format(n) for n in names])

    @torch.no_grad()
    def images(self, images: list[np.ndarray]) -> torch.Tensor:
        """``images``: uint8 arrays, height x width x 3, any size."""
        squares = []
        for image in images:
            x = torch.from_numpy(np.ascontiguousarray(image)).to(self.device)
            x = x.permute(2, 0, 1)[None].float()
            x = F.interpolate(x, (self.side, self.side), mode="bicubic", antialias=True)
            squares.append(x.clamp(0, 255))
        pixels = torch.cat(squares) / 255
        pixels = (pixels - self.mean) / self.std
        if self.half:
            pixels = pixels.half()
        return F.normalize(self.model.encode_image(pixels).float(), dim=-1)
