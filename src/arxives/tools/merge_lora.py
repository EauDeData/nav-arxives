"""Averages the changes that several LoRA adapters make and writes them as one adapter.

    arxives-merge OUT ADAPTER ADAPTER ...

The files themselves cannot be averaged: A and B of two adapters have nothing to do with each
other.  Their products B @ A can.  The average is cut back to the original rank with an SVD.
Not used for the published adapters.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

WEIGHTS, CONFIG = "adapter_model.safetensors", "adapter_config.json"


def merge(adapters: list[dict[str, torch.Tensor]]) -> tuple[dict[str, torch.Tensor], list[float]]:
    """-> (merged weights, share of the change that was lost, per module)."""
    first = adapters[0]
    if any(set(a) != set(first) for a in adapters):
        raise ValueError("the adapters do not have the same modules")
    out, lost = {}, []
    for name_a in (k for k in first if "lora_A" in k):
        name_b = name_a.replace("lora_A", "lora_B")
        rank = first[name_a].shape[0]
        a = torch.cat([x[name_a].float() for x in adapters])
        b = torch.cat([x[name_b].float() for x in adapters], 1) / len(adapters)
        q_b, r_b = torch.linalg.qr(b)
        q_a, r_a = torch.linalg.qr(a.T)
        u, size, v = torch.linalg.svd(r_b @ r_a.T)
        lost.append(float((size[rank:] ** 2).sum() / (size**2).sum().clamp(min=1e-20)))
        half = size[:rank].sqrt()
        out[name_b] = ((q_b @ u[:, :rank]) * half).contiguous().to(first[name_b].dtype)
        out[name_a] = ((q_a @ v[:rank].T) * half).T.contiguous().to(first[name_a].dtype)
    if set(out) != set(first):
        raise ValueError("the adapters contain more than LoRA weights")
    return out, lost


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out")
    parser.add_argument("adapters", nargs="+")
    args = parser.parse_args()
    weights, lost = merge([load_file(Path(a) / WEIGHTS) for a in args.adapters])
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    shutil.copy(Path(args.adapters[0]) / CONFIG, out)
    save_file(weights, out / WEIGHTS)
    print(f"{len(lost)} modules; lost by keeping the rank: {sum(lost) / len(lost):.2%} on "
          f"average, {max(lost):.2%} at most")


if __name__ == "__main__":
    main()
