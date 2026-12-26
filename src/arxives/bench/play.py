"""Plays a track of the benchmark with a navigator: greedy, eight actions, last weights.

    arxives-play --paths configs/paths.yaml --track single --split practice \\
        --adapter models/arxives-navigator-lora-4B --out answers.json

Validation is for finished systems, once each.  The test split is sealed (``guard.py``).
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from arxives.bench.guard import SPLITS, TRACKS, load_questions
from arxives.config import BASE_MODEL, Paths
from arxives.data.collection import Collection
from arxives.play.loop import Episode, Player
from arxives.play.prompts import SOLVE, WITHOUT_ARCHIVE


def play_questions(player: Player, generate, questions: list[dict], blind: bool = False
                   ) -> list[Episode]:
    """``blind``: only one action, without the archive, to see what the model just knows."""
    extra = WITHOUT_ARCHIVE if blind else ""
    tasks = [dict(q, text="Question: " + q["question"] + extra) for q in questions]
    return player.play(generate, tasks, SOLVE, random.Random(0), max_actions=1 if blind else None)


def answers(collection: Collection, episodes: list[Episode]) -> list[dict]:
    """In the format of the scorer; a recognised entry is written with its own name."""
    return [dict(id=e.task["id"],
                 answer=e.outcome if e.entry is None else collection.entries[e.entry])
            for e in episodes]


def main() -> None:
    from arxives.archive.client import ArchiveClient
    from arxives.data.photos import PhotoReader
    from arxives.play.engine import Engine

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paths", required=True)
    parser.add_argument("--track", choices=TRACKS, required=True)
    parser.add_argument("--split", choices=SPLITS, required=True)
    parser.add_argument("--adapter", help="LoRA folder; without it the untrained model plays")
    parser.add_argument("--model", default=BASE_MODEL)
    parser.add_argument("--out", required=True)
    parser.add_argument("--transcripts", help="also write the conversations (private data!)")
    parser.add_argument("--blind", action="store_true", help="without the archive")
    parser.add_argument("--wave", type=int, default=152)
    args = parser.parse_args()
    paths = Paths.load(args.paths)
    questions = load_questions(paths.bench, args.track, args.split)
    collection = Collection.load(paths.collection)
    player = Player(ArchiveClient(paths.archive_urls), PhotoReader(collection, paths.images),
                    wave=args.wave)
    adapter = ("navigator", 1, args.adapter) if args.adapter else None
    episodes = play_questions(player, Engine(args.model).greedy(adapter), questions, args.blind)
    Path(args.out).write_text(json.dumps(answers(collection, episodes), ensure_ascii=False),
                              encoding="utf-8")
    if args.transcripts:
        rows = [dict(id=e.task["id"], messages=e.messages[2:]) for e in episodes]
        Path(args.transcripts).write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    print(len(episodes), "questions played ->", args.out)


if __name__ == "__main__":
    main()
