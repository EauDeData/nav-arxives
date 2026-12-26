"""Writes mock_archive/sample_recording.json: a SCRIPTED puzzle on the mock archive.

    python scripts/make_sample_recording.py

The actions below were written by hand, to show and test the video tools without a model.  The
archive's replies are real.  This is not a run of the trained adapters; for that, use
``arxives-record``.  No CLIP model is needed: the script only uses tools that work with the
stored vectors.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from types import SimpleNamespace

from arxives.archive.archive import Archive
from arxives.archive.vectors import Vectors
from arxives.archive.words import WordIndex, build_word_index
from arxives.config import Paths, Walk
from arxives.data.build import build
from arxives.data.photos import PhotoReader
from arxives.play.loop import Player
from arxives.play.prompts import WALK
from arxives.programs.graph import Programs
from arxives.programs.walker import Walker
from arxives.video.record import pair

ROOT = Path(__file__).resolve().parent.parent
LABEL = "Scripted demo on the mock archive - not a run of the trained adapters"
PHOTO = 901

WALKED = [
    ("I start with the person.", dict(tool="take", step="person")),
    ("An award may lead to somebody else.", dict(tool="take", step="award")),
    ("Someone must have founded one of these.", dict(tool="take", step="founded by")),
    ("From the founder I go on to the family.", dict(tool="take", step="spouse")),
    ("Three steps, and one clear answer.", dict(tool="finish")),
]
SOLVED = [
    ("I look for photos like this one.", dict(tool="similar")),
    ("It looks like Elvis Presley. His page should name his awards.",
     dict(tool="open", entry="Elvis Presley")),
    ("The Presidential Medal of Freedom was founded by a person.",
     dict(tool="open", entry="Presidential Medal of Freedom")),
    ("John F. Kennedy founded it. Who was the spouse?",
     dict(tool="open", entry="John F. Kennedy")),
    ("That is Jacqueline Kennedy Onassis.",
     dict(tool="answer", entry="Jacqueline Kennedy Onassis")),
]
FAILED = [
    ("I look for photos like this one.", dict(tool="similar")),
    ("The first photo shows Richard Nixon.", dict(tool="open", entry="Richard Nixon")),
    ("His spouse was Pat Nixon.", dict(tool="answer", entry="Pat Nixon")),
]


def script(lines):
    return [f"{say}\n<action>{json.dumps(action)}</action>" for say, action in lines]


def open_mock(folder: Path, work: Path):
    """The mock archive without any CLIP model, and its programs.  Writes only in ``work``."""
    collection = build(folder)
    build_word_index(collection, work / "words.db")
    paths = Paths.load(folder / "paths.yaml")
    reader = PhotoReader(collection, paths.images)

    def no_model(*_):
        raise RuntimeError("this needs the CLIP model")

    encoder = SimpleNamespace(text=no_model, names=no_model, images=no_model)
    archive = Archive(collection, Vectors.load(paths.vectors), WordIndex(work / "words.db"),
                      encoder, None, reader.square, device="cpu")
    return archive, Programs(collection), reader


def make(archive, programs, reader) -> list[dict]:
    walker, player = Walker(programs, Walk()), Player(archive.step, reader)

    def reads_out(scripts):
        number = {}

        def generate(episodes, images):
            for e in episodes:
                number.setdefault(id(e), len(number))
            return [scripts[number[id(e)]][len(e.actions)] for e in episodes]
        return generate

    rng = random.Random(0)
    walks = player.play(reads_out([script(WALKED)]),
                        [dict(photo=PHOTO, cap=3, text=walker.brief(PHOTO, 3))], WALK, rng,
                        walker=walker)
    puzzle = walks[0].outcome
    task = dict(puzzle, photo=PHOTO, kind="program",
                text="Question: " + programs.ask(puzzle["start"], puzzle["steps"]))
    tries = player.play(reads_out([script(SOLVED), script(FAILED)]), [task, task], rng=rng)
    return pair(walks, [tries], walker, LABEL)


if __name__ == "__main__":
    import tempfile

    with tempfile.TemporaryDirectory() as work:
        recordings = make(*open_mock(ROOT / "mock_archive", Path(work)))
    out = ROOT / "mock_archive" / "sample_recording.json"
    out.write_text(json.dumps(recordings, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(out, [t["right"] for t in recordings[0]["tries"]])
