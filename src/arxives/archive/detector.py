"""Finds a named part of a photo (OWLv2), for ``similar`` with a part."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from arxives.clip.model import normaliser

MODEL = "google/owlv2-base-patch16-ensemble"
SIDE = 960

#: centre x, centre y, width, height in thousandths of the photo, and a confidence
Detection = tuple[list[float], float]


class PartDetector:
    """One best box per photo for the part that is named."""

    def __init__(self, device: str = "cuda"):
        self.dtype = torch.float16 if str(device).startswith("cuda") else torch.float32
        from transformers import Owlv2ForObjectDetection, Owlv2Processor

        self.device = device
        model = Owlv2ForObjectDetection.from_pretrained(MODEL, dtype=self.dtype)
        self.model = model.to(device).eval()
        self.tokenizer = Owlv2Processor.from_pretrained(MODEL).tokenizer
        self.mean, self.std = normaliser(device)

    @torch.no_grad()
    def __call__(self, images: list[np.ndarray], parts: list[str]) -> list[Detection]:
        pixels = [torch.from_numpy(i).to(self.device).permute(2, 0, 1).float() / 255
                  for i in images]
        pixels = F.interpolate(torch.stack(pixels), (SIDE, SIDE), mode="bilinear")
        text = self.tokenizer(
            [f"a photo of a {part}"[:60] for part in parts],
            padding="max_length", max_length=16, truncation=True, return_tensors="pt",
        ).to(self.device)
        out = self.model(
            pixel_values=((pixels - self.mean) / self.std).to(self.dtype),
            input_ids=text["input_ids"], attention_mask=text["attention_mask"],
        )
        scores = out.logits[:, :, 0].float().sigmoid()
        best = scores.argmax(1)
        return [
            ((out.pred_boxes[j, best[j]].float() * 1000).tolist(), float(scores[j, best[j]]))
            for j in range(len(images))
        ]
