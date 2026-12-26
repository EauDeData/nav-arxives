"""The test split is sealed.

Whoever plays it learns something about it.  It is played once per frozen method, after a decision
that is written down.  Every program of this repo that reads questions goes through here.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

SPLITS = ("practice", "val", "test")
TRACKS = ("single", "steps")
PERMISSION = "ARXIVES_OPEN_TEST"


class Sealed(RuntimeError):
    """The test split was asked for without permission."""


def check(split: str) -> None:
    """Raises :class:`Sealed` for the test split unless ARXIVES_OPEN_TEST=yes."""
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}")
    if split == "test" and os.environ.get(PERMISSION) != "yes":
        raise Sealed(f"the test split is sealed; to open it set {PERMISSION}=yes")


def question_file(folder: str | Path, track: str, split: str) -> Path:
    if track not in TRACKS:
        raise ValueError(f"track must be one of {TRACKS}")
    return Path(folder) / f"{track}_{split}.json"


def load_questions(folder: str | Path, track: str, split: str) -> list[dict]:
    """The questions of one track and split."""
    check(split)
    return json.loads(question_file(folder, track, split).read_text(encoding="utf-8"))
