"""Scores answers.

    arxives-score --paths configs/paths.yaml --track single --split val MINE.json [OTHER.json]

Answer files are lists of ``{"id": ..., "answer": ...}``.  With a second file the two systems are
compared question by question.  The 95% intervals draw whole events again, because photos of one
event are not independent.
"""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

import numpy as np

from arxives.bench.guard import SPLITS, TRACKS, load_questions
from arxives.config import Paths
from arxives.data.collection import Collection
from arxives.textnorm import normalise


def is_right(collection: Collection, question: dict, answer) -> bool:
    entry = collection.index.get(normalise(str(answer or "")))
    return bool(collection.is_right(question["kind"], question["truth"], answer, entry))


def interval(values: np.ndarray, groups: list, draws: int = 5000) -> tuple[float, float]:
    """The 95% bootstrap interval of the mean, in points, drawing whole groups."""
    number: dict = {}
    member = np.array([number.setdefault(g, len(number)) for g in groups])
    total, size = np.bincount(member, values), np.bincount(member)
    rng = np.random.RandomState(0)
    n, means = len(number), []
    for _ in range(draws):
        drawn = rng.randint(0, n, n)
        means.append(100 * total[drawn].sum() / size[drawn].sum())
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def score(collection: Collection, questions: list[dict], answers: list[dict]) -> dict:
    """The score of one system; a question without an answer is wrong."""
    given = {str(a["id"]): a["answer"] for a in answers}
    unknown = set(given) - {q["id"] for q in questions}
    if unknown:
        raise ValueError(f"answers to questions that are not in this file: {sorted(unknown)[:3]}")
    right = np.array([is_right(collection, q, given.get(q["id"])) for q in questions], float)
    events = [collection.photos[q["photo"]].event for q in questions]
    cells = collections.defaultdict(list)
    for q, ok in zip(questions, right):
        steps = q["kind"] == "program"
        cells[f"{q['depth']} steps" if steps else f"{q['source']} {q['kind']}"].append(ok)
    return dict(
        right=right, events=events, percent=100 * float(right.mean()),
        interval=interval(right, events), n=len(questions),
        unanswered=sum(not given.get(q["id"]) for q in questions),
        cells={name: 100 * float(np.mean(v)) for name, v in sorted(cells.items())},
    )


def compare(first: dict, second: dict) -> dict:
    """First minus second, paired."""
    difference = first["right"] - second["right"]
    return dict(points=100 * float(difference.mean()),
                interval=interval(difference, first["events"]),
                only_first=int((difference > 0).sum()), only_second=int((difference < 0).sum()))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paths", required=True)
    parser.add_argument("--track", choices=TRACKS, required=True)
    parser.add_argument("--split", choices=SPLITS, required=True)
    parser.add_argument("answers", nargs="+", help="one answer file, or two to compare")
    args = parser.parse_args()
    if len(args.answers) > 2:
        parser.error("give one or two answer files")
    paths = Paths.load(args.paths)
    questions = load_questions(paths.bench, args.track, args.split)
    collection = Collection.load(paths.collection)
    results = []
    for name in args.answers:
        answers = json.loads(Path(name).read_text(encoding="utf-8"))
        result = score(collection, questions, answers)
        results.append(result)
        low, high = result["interval"]
        cells = ", ".join(f"{k} {v:.1f}" for k, v in result["cells"].items())
        print(f"{Path(name).stem}: {result['percent']:.1f}% [{low:.1f}, {high:.1f}] of "
              f"{result['n']}, {result['unanswered']} without an answer | {cells}")
    if len(results) == 2:
        both = compare(*results)
        low, high = both["interval"]
        print(f"first minus second: {both['points']:+.1f} points [{low:+.1f}, {high:+.1f}]; "
              f"only first right {both['only_first']}, only second {both['only_second']}")


if __name__ == "__main__":
    main()
