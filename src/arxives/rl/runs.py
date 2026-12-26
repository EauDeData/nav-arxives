"""The folder of a training run: adapters, attempts waiting for the learners, logs.

    RUN/solver/lora_12/      adapter after update 12;  ema_12/ = its averaged weights
    RUN/solver/roll_00007.pt attempts of round 7, removed by the learner when used
    RUN/play.jsonl ...       logs
    RUN/done.json            written when the run has converged or was told to stop
"""

from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path

import torch

SOLVER, PROPOSER = "solver", "proposer"
ROLES = (SOLVER, PROPOSER)
DONE = "done.json"


def number(path: Path) -> int:
    return int(path.name.split("_")[-1])


def versions(folder: Path, prefix: str = "lora") -> list[int]:
    """The finished adapters of a role, oldest first."""
    return sorted(number(p) for p in folder.glob(f"{prefix}_[0-9]*"))


def adapter(root: Path, name: str) -> Path:
    """An adapter of an earlier run: ``RUN/solver/lora_80``, or ``RUN/proposer/latest``."""
    path = Path(root) / name
    if path.name == "latest":
        known = versions(path.parent)
        if not known:
            raise FileNotFoundError(f"no adapter in {path.parent}")
        path = path.with_name(f"lora_{known[-1]}")
    if not path.is_dir():
        raise FileNotFoundError(f"no adapter {path}")
    return path


def rolls(folder: Path) -> list[Path]:
    return sorted(folder.glob("roll_*.pt"))


def save_whole(obj, path: Path) -> None:
    """A reader never sees half a file."""
    draft = path.with_name("draft_" + path.name)
    torch.save(obj, draft)
    os.replace(draft, path)


def log(folder: Path, name: str, **values) -> None:
    """One line in ``NAME.jsonl`` and on the screen."""
    with open(folder / f"{name}.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(dict(values, t=round(time.time())), ensure_ascii=False) + "\n")
    short = {k: round(v, 3) if isinstance(v, float) else v for k, v in values.items()}
    print(name, short, flush=True)


def read_log(folder: Path, name: str) -> list[dict]:
    path = folder / f"{name}.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def finish(folder: Path, reason: str, **details) -> None:
    """Tells the learners to stop."""
    (folder / DONE).write_text(json.dumps(dict(reason=reason, **details)))


def finished(folder: Path) -> dict | None:
    path = folder / DONE
    return json.loads(path.read_text()) if path.exists() else None


def clean(folder: Path) -> None:
    """Removes what an interrupted run left half done: unused attempts and drafts."""
    for role in ROLES:
        for path in [*rolls(folder / role), *(folder / role).glob("draft_*")]:
            shutil.rmtree(path) if path.is_dir() else path.unlink()
    done = finished(folder)
    if done and done["reason"] != "converged":
        (folder / DONE).unlink()


def prune(folder: Path, prefix: str, newest: int, keep_every: int) -> None:
    """Keeps the last four adapters and every ``keep_every``-th."""
    for v in versions(folder, prefix):
        if v < newest - 3 and v % keep_every:
            shutil.rmtree(folder / f"{prefix}_{v}")
