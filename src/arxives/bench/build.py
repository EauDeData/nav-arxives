"""Makes the question files of the benchmark (format: ``docs/benchmark.md``).

    arxives-bench-build --paths configs/paths.yaml

Files that exist are kept: once made, the questions are frozen.
"""

from __future__ import annotations

import argparse
import collections
import json
import random
from pathlib import Path

from arxives.bench.guard import SPLITS, TRACKS, question_file
from arxives.config import Paths
from arxives.data.collection import Collection
from arxives.programs.graph import Programs
from arxives.programs.sense import VAGUE, makes_sense
from arxives.rl.tasks import QUESTIONS

#: an answer appears in at most so many questions, so that famous people do not decide the score
MOST = dict(person=3, place=3, year=12, article=3)
#: questions per source and kind, and the seed of the shuffle
SINGLE = dict(practice=(130, 3), val=(500, 0), test=(500, 7))
#: questions of two and of three steps, and the seed
STEPS = dict(practice=(100, 1), val=(300, 2), test=(300, 3))


def single_questions(collection: Collection, split: str, n: int, seed: int) -> list[dict]:
    """Plain questions, one per event.  Practice events come from the training photos."""
    rng = random.Random(seed)
    of_split = "train" if split == "practice" else split
    photos = sorted(q for q, p in collection.photos.items() if p.split == of_split)
    rng.shuffle(photos)
    out, used, count = collections.defaultdict(list), set(), collections.Counter()
    for q in photos:
        photo, askable = collection.photos[q], collection.askable(q)
        kinds = sorted({kind for kind, _ in askable})
        rng.shuffle(kinds)
        if photo.event in used:
            continue
        for kind in kinds:
            answers = [a for k, a in askable if k == kind]
            cell = (photo.source, kind)
            if len(out[cell]) >= n or any(count[kind, a] >= MOST[kind] for a in answers):
                continue
            if kind != "year":
                answers = collection.all_answers(q, kind)
            count.update((kind, a) for a in answers)
            used.add(photo.event)
            out[cell].append(dict(photo=q, source=photo.source, kind=kind, truth=answers,
                                  question=QUESTIONS[kind]))
            break
    return [question for cell in sorted(out) for question in out[cell]]


def step_questions(collection: Collection, programs: Programs, split: str, n: int, seed: int,
                   practice_events: set) -> list[dict]:
    """``n`` questions of two steps and ``n`` of three, sources in turn, one per event."""
    rng = random.Random(seed)
    of_split = "train" if split == "practice" else split
    by_source = collections.defaultdict(list)
    for q, photo in sorted(collection.photos.items()):
        if photo.split == of_split and (split != "practice" or photo.event in practice_events):
            by_source[photo.source].append(q)
    for photos in by_source.values():
        rng.shuffle(photos)
    tried = collections.Counter()  # up to three photos of an event are tried
    for source, photos in by_source.items():
        kept = []
        for q in photos:
            event = collection.photos[q].event
            tried[event] += 1
            if tried[event] <= 3:
                kept.append(q)
        by_source[source] = kept
    out, used = [], set()
    answers, forms = collections.Counter(), collections.Counter()

    def next_question(queue, depth):
        for q in queue:
            event = collection.photos[q].event
            if event in used:
                continue
            program = programs.draw(q, depth, rng, 10)
            if not program or VAGUE & set(program["steps"]):
                continue
            seen_steps = sum(step.startswith("most seen") for step in program["steps"])
            if seen_steps > 1 or not makes_sense(programs, q, program):
                continue
            start = set(collection.names(programs.start(q, program["start"])))
            form = (program["start"], *program["steps"])
            famous = any(answers[a] >= 3 for a in program["truth"])
            if set(program["truth"]) & start or famous or forms[form] >= max(3, n // 25):
                continue
            answers.update(program["truth"])
            forms[form] += 1
            used.add(event)
            return dict(program, photo=q, source=collection.photos[q].source, kind="program",
                        depth=depth)
        return None

    for depth in (2, 3):
        queues = {source: iter(photos) for source, photos in by_source.items()}
        got = 0
        while got < n and queues:
            for source in sorted(queues):
                if got >= n:
                    break
                question = next_question(queues[source], depth)
                if question is None:
                    del queues[source]
                else:
                    out.append(question)
                    got += 1
    return out


def practice_puzzles(collection: Collection, programs: Programs, events: set, each: int = 60
                     ) -> list[dict]:
    """The puzzle exam that follows a training: random programs on the practice events.

    It is not filtered for sense or fairness; about a fifth of ours cannot be solved.
    """
    rng = random.Random(1)
    photos = [q for q, photo in collection.photos.items() if photo.event in events]
    out, count = [], collections.Counter()
    for depth in (1, 2, 3):
        got = 0
        for _ in range(40000 if photos else 0):
            if got >= each:
                break
            q = rng.choice(photos)
            puzzle = programs.draw(q, depth, rng)
            if not puzzle:
                continue
            steps = tuple(puzzle["steps"])
            if count[puzzle["truth"][0]] < 3 and count[steps] < 5:
                count[puzzle["truth"][0]] += 1
                count[steps] += 1
                got += 1
                out.append(dict(puzzle, photo=q, source=collection.photos[q].source,
                                kind="program", depth=depth))
    return out


def build(collection: Collection, single=None, steps=None) -> dict[tuple[str, str], list[dict]]:
    """-> (track, split) -> questions, with an id each."""
    out = {}
    for split, (n, seed) in (single or SINGLE).items():
        out["single", split] = single_questions(collection, split, n, seed)
    events = collection.events(x["photo"] for x in out["single", "practice"])
    programs = Programs(collection)
    for split, (n, seed) in (steps or STEPS).items():
        out["steps", split] = step_questions(collection, programs, split, n, seed, events)
    for (track, split), questions in out.items():
        out[track, split] = [dict(id=f"{track}_{split}_{i:04d}", **question)
                             for i, question in enumerate(questions)]
    return out


def check_events(collection: Collection, questions: dict) -> None:
    """No event in two splits, and none of validation or test in view."""
    in_view = {p.event for p in collection.photos.values() if p.split == "train"}
    events = {key: collection.events(x["photo"] for x in q) for key, q in questions.items()}
    for (track, split), mine in events.items():
        if split != "practice" and mine & in_view:
            raise ValueError(f"{track} {split}: events that the archive shows")
        for other in SPLITS:
            if other != split and mine & events.get((track, other), set()):
                raise ValueError(f"{track}: {split} and {other} share events")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paths", required=True)
    args = parser.parse_args()
    paths = Paths.load(args.paths)
    folder = Path(paths.bench)
    folder.mkdir(parents=True, exist_ok=True)
    missing = [(t, s) for t in TRACKS for s in SPLITS if not question_file(folder, t, s).exists()]
    if not missing:
        print("all question files exist; they are kept as they are")
        return
    if len(missing) < len(TRACKS) * len(SPLITS):
        raise SystemExit("some question files exist and some do not. Mixing two versions could "
                         "put an event in two splits: move the old files away first")
    collection = Collection.load(paths.collection)
    questions = build(collection)
    check_events(collection, questions)
    for (track, split), rows in questions.items():
        question_file(folder, track, split).write_text(json.dumps(rows, ensure_ascii=False),
                                                       encoding="utf-8")
        cells = collections.Counter((x["source"], x.get("depth", x["kind"])) for x in rows)
        print(track, split, len(rows), dict(cells))


if __name__ == "__main__":
    main()
