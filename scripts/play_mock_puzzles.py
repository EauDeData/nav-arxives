"""The data of the game on the project page: every puzzle that the proposer's rules allow from a few
photos of the mock archive, played eight times each by the real navigator.

    arxives-serve --paths mock_archive/paths.yaml --port 8781 &
    python scripts/play_mock_puzzles.py play --navigator models/arxives-navigator-lora-4B --out played
    python scripts/play_mock_puzzles.py export --out played          # writes docs/game-data.js
"""

import argparse
import json
import random
from pathlib import Path

from arxives.config import Paths, Walk
from arxives.data.collection import Collection
from arxives.programs.graph import Programs
from arxives.programs.walker import Walker

ROOT = Path(__file__).resolve().parents[1]
PHOTOS = [3, 9, 11, 43, 63, 47, 36, 5, 68, 56]
ATTEMPTS, CAP = 8, 3


def walks(walker: Walker, photo: int) -> list[dict]:
    """All paths of the proposer's menus: where they lead, what may follow, whether they may end."""
    programs, out = walker.programs, []

    def go(path: list[str]) -> None:
        here, text = walker.look(photo, path, CAP)
        menu = text.split("lead to: ")[1]
        options = [] if menu.startswith("none") else [o.rsplit(" (", 1)[0] for o in menu.split(", ")]
        enough = len(path) > 2 or (len(path) == 2 and not options)
        finish = enough and len(here) <= 3 and programs.fair(photo, path[0], path[1:])
        out.append(dict(path=path, at=programs.collection.names(here), options=options,
                        finish=bool(finish)))
        for step in options:
            go(path + [step])

    for start in ("person", "place", "article"):
        if programs.start(photo, start):
            go([start])
    return out


def play(args) -> None:
    from arxives.archive.client import ArchiveClient
    from arxives.data.photos import PhotoReader
    from arxives.play.engine import Engine
    from arxives.play.loop import Player, repeat
    from arxives.play.prompts import SOLVE

    paths = Paths.load(args.paths)
    collection = Collection.load(paths.collection)
    programs = Programs(collection)
    player = Player(ArchiveClient(paths.archive_urls), PhotoReader(collection, paths.images))
    navigator = Engine(gpu_memory=0.78).sampler(adapter=("navigator", 1, args.navigator))
    args.out.mkdir(exist_ok=True)
    for photo in PHOTOS:
        tree, tasks = walks(Walker(programs, Walk()), photo), []
        for start, *steps in (node["path"] for node in tree if node["finish"]):
            end, trail = programs.run(photo, start, steps)
            tasks.append(dict(
                photo=photo, kind="program", start=start, steps=steps, truth=collection.names(end),
                trail=[collection.names(e) for e in trail[:-1]],
                text="Question: " + programs.ask(start, steps)))
        played = player.play(navigator, repeat(tasks, ATTEMPTS), SOLVE, random.Random(photo))
        puzzles = []
        for i, task in enumerate(tasks):
            tries = [dict(answer=e.outcome, moves=e.actions,
                          right=bool(collection.is_right("program", task["truth"], e.outcome, e.entry)))
                     for e in played[i * ATTEMPTS:(i + 1) * ATTEMPTS]]
            puzzles.append(dict(path=[task["start"], *task["steps"]], question=task["text"][10:],
                                truth=task["truth"], trail=task["trail"], tries=tries))
        found = collection.photos[photo]
        data = dict(photo=photo, file=found.file, text=found.text, tree=tree, puzzles=puzzles)
        (args.out / f"played_{photo}.json").write_text(json.dumps(data, ensure_ascii=False), "utf-8")
        print(photo, len(puzzles), "puzzles", flush=True)


def export(args) -> None:
    """One small file for the browser.  Moves are [tool, words, on the route?]."""
    out = []
    for photo in PHOTOS:
        file = args.out / f"played_{photo}.json"
        if not file.exists():
            continue
        data = json.loads(file.read_text("utf-8"))
        nodes = {"|".join(n["path"]): dict(at=n["at"][:3], next=n["options"]) for n in data["tree"]}
        for puzzle in data["puzzles"]:
            route = {name.lower() for names in [*puzzle["trail"], puzzle["truth"]] for name in names}
            tries = []
            for attempt in puzzle["tries"]:
                moves = []
                for move in attempt["moves"]:
                    move = dict(move or {})
                    tool = move.pop("action", "invalid")
                    words = [str(v) for v in move.values() if v]
                    on = tool == "open" and str(move.get("entry", "")).lower() in route
                    moves.append([tool, " + ".join(words), int(on)])
                tries.append([int(attempt["right"]), attempt["answer"] or "", moves])
            nodes["|".join(puzzle["path"])].update(q=puzzle["question"], truth=puzzle["truth"],
                                                   tries=tries)
        # without the ways that never end in a puzzle
        ends = [name for name, node in nodes.items() if "q" in node]
        nodes = {name: node for name, node in nodes.items()
                 if any(end == name or end.startswith(name + "|") for end in ends)}
        for name, node in nodes.items():
            node["next"] = [step for step in node["next"] if f"{name}|{step}" in nodes]
        out.append(dict(file=data["file"], text=data["text"], nodes=nodes))
    target = ROOT / "docs" / "game-data.js"
    target.write_text("window.GAME = " + json.dumps(out, ensure_ascii=False, separators=(",", ":"))
                      + ";\n", "utf-8")
    print(target, len(out), "photos,", sum("q" in n for p in out for n in p["nodes"].values()),
          "puzzles,", target.stat().st_size // 1024, "kB")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("what", choices=("play", "export"))
    parser.add_argument("--paths", default=str(ROOT / "mock_archive" / "paths.yaml"))
    parser.add_argument("--navigator", help="LoRA folder")
    parser.add_argument("--out", type=Path, default=Path("played"))
    arguments = parser.parse_args()
    (play if arguments.what == "play" else export)(arguments)
