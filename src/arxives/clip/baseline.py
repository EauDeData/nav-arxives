"""The baseline to beat: CLIP with the archive's own photos and rules.

    arxives-clip-baseline --paths configs/paths.yaml --split practice --out answers/

single  CLIP names (photo against "A picture of NAME") plus the votes of the 50 most similar
        photos.  It is told which kind of answer is asked for.
steps   ``direct``: the best name of any kind.  ``told``: the best name of the kind the question
        starts from, and then the true chain is run for it, which a navigator never gets.
"""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

import torch

from arxives.archive.archive import KIND_OF_GROUP, NEAR_COPY
from arxives.archive.vectors import Vectors
from arxives.bench.guard import SPLITS, TRACKS, load_questions
from arxives.bench.score import is_right
from arxives.config import Paths
from arxives.data.collection import Collection
from arxives.programs.graph import Programs

#: tried on the practice questions only: (weight of the votes, temperature)
SETTINGS = [(weight, temperature) for weight in (0, 1.5, 3, 5) for temperature in (2, 4)]
CHOSEN = (5, 2)  # what our practice questions chose, for plain and for fine-tuned CLIP
VOTERS = 50


class ClipBaseline:
    """Answers questions with vectors only."""

    def __init__(self, collection: Collection, vectors: Vectors, device: str = "cuda"):
        self.collection, self.device = collection, device
        self.names = vectors.names.to(device).float()
        vectors = vectors.only_known(collection.photos)
        self.row = {q: i for i, q in enumerate(vectors.ids.tolist())}
        self.vectors = vectors.photos
        photos = collection.photos
        view = torch.tensor([photos[q].split == "train" for q in vectors.ids.tolist()])
        self.in_view = vectors.ids[view].tolist()
        self.view_vectors = vectors.photos[view].to(device)
        number: dict = {}
        self.events = torch.tensor([number.setdefault(photos[q].event, len(number))
                                    for q in self.in_view], device=device)
        self.event_number = number
        self.kind = {
            kind: torch.tensor([kind in collection.kinds.get(e, ())
                                and (kind != "person" or collection.is_person(e))
                                for e in range(len(collection.entries))], device=device)
            for _, kind in KIND_OF_GROUP
        }

    def _voters(self, photo_id: int, temperature: float) -> list[tuple[int, float]]:
        """The most similar photos and their weights, without event and near-copies."""
        vector = self.vectors[self.row[photo_id]].to(self.device)
        likeness = (self.view_vectors @ vector).float()
        event = self.event_number.get(self.collection.photos[photo_id].event, -1)
        likeness[self.events == event] = -1
        likeness[likeness > NEAR_COPY] = -1
        top = likeness.topk(min(VOTERS, len(likeness)))
        weights = (top.values * 100 / temperature).softmax(0).tolist()
        return [(self.in_view[i], w) for i, w in zip(top.indices.tolist(), weights)]

    def name_scores(self, photo_id: int, settings=CHOSEN) -> torch.Tensor:
        """The score of every entry."""
        weight, temperature = settings
        votes = collections.Counter()
        for q, w in self._voters(photo_id, temperature):
            for entry in self.collection.photos[q].entries:
                votes[entry] += w
        vector = self.vectors[self.row[photo_id]].to(self.device).float()
        scores = 100 * (self.names @ vector)
        if votes:
            counted = torch.tensor(list(votes.values()), device=self.device)
            # 6.9 lifts the voted names over those without a vote: log(1e-3) = -6.9
            scores[list(votes)] += weight * (counted + 1e-3).log() + weight * 6.9
        return scores

    def year(self, photo_id: int, settings=CHOSEN) -> str | None:
        votes = collections.Counter()
        for q, w in self._voters(photo_id, settings[1]):
            first, last = self.collection.photos[q].years
            if first and last - first <= 5:
                for year in range(first - 1, last + 2):
                    votes[year] += w * (1 if year in (first, last) else 0.5)
        return str(votes.most_common(1)[0][0]) if votes else None

    def single(self, question: dict, settings=CHOSEN) -> str | None:
        """The answer to a plain question; ``None`` for a photo without a vector."""
        if question["photo"] not in self.row:
            return None
        if question["kind"] == "year":
            return self.year(question["photo"], settings)
        scores = self.name_scores(question["photo"], settings)
        best = scores.masked_fill(~self.kind[question["kind"]], -1e9).argmax()
        return self.collection.entries[int(best)]

    def steps(self, question: dict, programs: Programs) -> tuple[str | None, str | None]:
        """-> (told the chain, direct)."""
        if question["photo"] not in self.row:
            return None, None
        scores = self.name_scores(question["photo"])
        start = int(scores.masked_fill(~self.kind[question["start"]], -1e9).argmax())
        entries, seen = [start], {start}
        for step in question["steps"]:
            entries = programs.step(entries, step, seen)
            seen |= set(entries)
        told = self.collection.entries[entries[0]] if entries else None
        return told, self.collection.entries[int(scores.argmax())]

    def choose(self, practice: list[dict]) -> tuple[float, float]:
        """The best settings on the practice questions."""
        def score(settings):
            known = [q for q in practice if q["photo"] in self.row]
            return sum(is_right(self.collection, q, self.single(q, settings)) for q in known)

        return max(SETTINGS, key=lambda s: (score(s), s))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paths", required=True)
    parser.add_argument("--track", choices=TRACKS, default="single")
    parser.add_argument("--split", choices=SPLITS, required=True)
    parser.add_argument("--vectors", help="another vector file, e.g. of CLIP without tuning")
    parser.add_argument("--out", required=True, help="folder for the answers")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    paths = Paths.load(args.paths)
    questions = load_questions(paths.bench, args.track, args.split)
    collection = Collection.load(paths.collection)
    clip = ClipBaseline(collection, Vectors.load(args.vectors or paths.vectors), args.device)
    if args.track == "single":
        settings = clip.choose(load_questions(paths.bench, "single", "practice"))
        print("settings chosen on practice (vote weight, temperature):", settings)
        found = {"clip": [clip.single(q, settings) for q in questions]}
    else:
        programs = Programs(collection)
        pairs = [clip.steps(q, programs) for q in questions]
        found = {"clip_told": [p[0] for p in pairs], "clip_direct": [p[1] for p in pairs]}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, values in found.items():
        rows = [dict(id=q["id"], answer=a) for q, a in zip(questions, values)]
        path = out / f"{name}_{args.track}_{args.split}.json"
        path.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
        print("written", path)


if __name__ == "__main__":
    main()
