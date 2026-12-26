"""Recordings of a puzzle: how the proposer made it and how the navigator tried to solve it.

    arxives-record --paths configs/paths.yaml --proposer models/arxives-proposer-lora-4B \\
        --navigator models/arxives-navigator-lora-4B --photos 40 --out recordings.json

A recording is a dict::

    id, photo, made_by          made_by says who played: it is shown in the video
    record, first               what the proposer read first, and the steps it could start with
    walk    [{say, action, reply, path, at}]     ``at`` = names reached after every step
    question, path, truth
    tries   [{steps: [{say, action, reply}], answer, entry, right}]

Recordings hold texts of the archive: those of a private archive are private.
"""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path
from types import SimpleNamespace

from arxives.config import Paths, Walk
from arxives.play.loop import Episode, Player, repeat
from arxives.play.prompts import SOLVE, WALK
from arxives.programs.graph import Programs
from arxives.programs.walker import WALKS_PER_PHOTO, Walker

ATTEMPTS = 8


def turns(episode: Episode) -> list[dict]:
    """What was written, what was understood, and what came back."""
    said = [m["content"] for m in episode.messages if m["role"] == "assistant"]
    told = [m["content"] for m in episode.messages[2:] if m["role"] == "user"]
    told += [""] * (len(said) - len(told))
    return [dict(say=s, action=a, reply=r) for s, a, r in zip(said, episode.actions, told)]


def walk_turns(episode: Episode, walker: Walker) -> list[dict]:
    """The turns of a walk with the path after each of them, found by walking again."""
    programs, photo = walker.programs, episode.photo
    again = Walker(programs, walker.options)  # without the chance that hides steps
    shadow = SimpleNamespace(task=episode.task, path=[], outcome=None, invalid=0)
    out = []
    for turn in turns(episode):
        again.act(shadow, turn["action"], False)
        path, at = list(shadow.path), []
        if path:
            start = programs.start(photo, path[0])
            result = programs.run(photo, path[0], path[1:]) if path[1:] else (start, [start])
            at = [programs.collection.names(entries) for entries in result[1]]
        out.append(dict(turn, path=path, at=at))
    return out


def pair(walks: list[Episode], tries: list[list[Episode]], walker: Walker, made_by: str
         ) -> list[dict]:
    """Joins finished walks (``outcome`` is a puzzle) with the attempts at their puzzles."""
    programs, out = walker.programs, []
    collection = programs.collection
    for i, (walk, attempts) in enumerate(zip(walks, tries)):
        puzzle, intro = walk.outcome, walk.task["text"]
        out.append(dict(
            id=str(i), photo=walk.photo, made_by=made_by,
            record=intro.split("\n")[0].removeprefix("Record: "),
            first=possible_steps(intro), walk=walk_turns(walk, walker),
            question=programs.ask(puzzle["start"], puzzle["steps"]),
            path=[puzzle["start"], *puzzle["steps"]], truth=puzzle["truth"],
            tries=[dict(steps=turns(e), answer=e.outcome, entry=e.entry,
                        right=collection.is_right("program", puzzle["truth"], e.outcome, e.entry))
                   for e in attempts],
        ))
    return out


def possible_steps(text: str) -> list[str]:
    """The menu that the proposer was shown."""
    found = re.search(r"Possible steps[^:]*: (.*)", text)
    return found[1].split(", ") if found else []


def record(player: Player, programs: Programs, proposer, navigator, photos: list[int],
           rng, made_by: str, cap: int = 3, attempts: int = ATTEMPTS,
           walks_per_photo: int = WALKS_PER_PHOTO, options: Walk | None = None) -> list[dict]:
    """Lets both models play and keeps everything.  Walks without a puzzle are left out."""
    walker = Walker(programs, options, rng)
    tasks = [dict(photo=q, cap=cap, walk=j, text=walker.brief(q, cap))
             for q in photos for j in range(walks_per_photo)]
    walks = [e for e in player.play(proposer, tasks, WALK, rng, walker=walker)
             if isinstance(e.outcome, dict)]
    puzzles = [dict(e.outcome, photo=e.photo, kind="program", text="Question: " + programs.ask(
        e.outcome["start"], e.outcome["steps"])) for e in walks]
    played = player.play(navigator, repeat(puzzles, attempts), SOLVE, rng)
    tries = [played[i:i + attempts] for i in range(0, len(played), attempts)]
    return pair(walks, tries, walker, made_by)


def main() -> None:
    from arxives.archive.client import ArchiveClient
    from arxives.data.collection import Collection
    from arxives.data.photos import PhotoReader
    from arxives.play.engine import Engine

    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--paths", required=True)
    parser.add_argument("--proposer", required=True, help="LoRA folder")
    parser.add_argument("--navigator", required=True, help="LoRA folder")
    parser.add_argument("--photos", type=int, default=20, help="how many, drawn by chance")
    parser.add_argument("--cap", type=int, default=3, help="steps after the start")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    paths, rng = Paths.load(args.paths), random.Random(args.seed)
    collection = Collection.load(paths.collection)
    programs = Programs(collection)
    pool = [q for q, p in collection.photos.items() if p.split == "train" and p.people]
    player = Player(ArchiveClient(paths.archive_urls), PhotoReader(collection, paths.images))
    engine = Engine()
    found = record(player, programs, engine.sampler(adapter=("proposer", 1, args.proposer)),
                   engine.sampler(adapter=("navigator", 2, args.navigator)),
                   rng.sample(pool, min(args.photos, len(pool))), rng,
                   "Played by the trained models", args.cap)
    Path(args.out).write_text(json.dumps(found, ensure_ascii=False, indent=1), encoding="utf-8")
    for r in found:
        print(r["id"], f"{sum(t['right'] for t in r['tries'])}/{len(r['tries'])}", r["question"])


if __name__ == "__main__":
    main()
