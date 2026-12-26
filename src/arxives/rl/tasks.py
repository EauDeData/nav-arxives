"""Training tasks: plain questions, puzzles from the graph, and half-solved tasks that return."""

from __future__ import annotations

import collections
import json
import re
from pathlib import Path

import numpy as np

from arxives.data.collection import Collection
from arxives.programs.graph import Programs
from arxives.programs.sense import VAGUE, makes_sense

QUESTIONS = {
    "person": "Who is a person in this photo?",
    "place": "Where was this photo taken?",
    "year": "In which year was this photo taken?",
    "article": "Which encyclopedia article does this photo illustrate?",
}


class QuestionPool:
    """Draws plain questions so that famous answers and big events do not fill the training.

    First the source, then the kind of answer, then the answer (by the root of its number of
    events), then one photo of one of its events.

    ``min_answers`` = kinds with fewer answers than this are left out.
    """

    def __init__(self, collection: Collection, rng, kept_out: set, shares: dict[str, float],
                 min_answers: int = 51):
        self.collection, self.rng = collection, rng
        groups = collections.defaultdict(lambda: collections.defaultdict(dict))
        for q, photo in collection.photos.items():
            if photo.split != "train" or photo.event in kept_out:
                continue
            for kind, answer in collection.askable(q):
                groups[photo.source, kind][answer].setdefault(photo.event, q)
            gap = self._gap(photo)
            if gap:
                groups[photo.source, "gap"][gap].setdefault(photo.event, q)
        self.pool = {}
        for cell, answers in groups.items():
            kept = {a: list(events.values()) for a, events in answers.items() if len(events) >= 2}
            if len(kept) >= min_answers:
                weights = np.cumsum([len(photos) ** 0.5 for photos in kept.values()])
                self.pool[cell] = (list(kept), weights, kept)
        if not self.pool:
            raise ValueError("no kind of question has enough different answers")
        present = {source for source, _ in self.pool}
        shares = shares or {source: 1.0 for source in sorted(present)}
        self.shares = {s: w for s, w in shares.items() if s in present}
        if not self.shares:
            raise ValueError(f"source_shares names none of the sources {sorted(present)}")

    def _gap(self, photo) -> str | None:
        """A name that the description mentions, to be left out."""
        if len(photo.text) <= 40:
            return None
        names = [n for n in self.collection.names(photo.entries)
                 if len(n) > 3 and re.search(r"\b" + re.escape(n) + r"\b", photo.text)]
        return names[len(photo.text) % len(names)] if names else None

    def photos(self) -> set[int]:
        return {q for _, _, kept in self.pool.values() for photos in kept.values() for q in photos}

    def draw(self) -> tuple[tuple[str, str], str, int]:
        """-> ((source, kind), answer, photo)."""
        rng = self.rng
        source = rng.choices(list(self.shares), self.shares.values())[0]
        cell = rng.choice([c for c in self.pool if c[0] == source])
        answers, weights, photos = self.pool[cell]
        answer = answers[int(np.searchsorted(weights, rng.random() * weights[-1]))]
        return cell, answer, rng.choice(photos[answer])

    def question(self, cell: tuple[str, str], answer: str, photo_id: int) -> dict:
        source, kind = cell
        if kind == "gap":
            text = self.collection.photos[photo_id].text
            text = re.sub(r"\b" + re.escape(answer) + r"\b", "____", text, flags=re.I)[:400]
            question = f'Fill the gap in the description of this photo: "{text}"'
            truth = [answer]
        else:
            question = QUESTIONS[kind]
            truth = [answer] if kind == "year" else self.collection.all_answers(photo_id, kind)
        return dict(photo=photo_id, source=source, kind=kind, truth=truth,
                    text="Question: " + question)

    def plain(self) -> dict:
        return self.question(*self.draw())


class StartPhotos:
    """Photos whose content the navigator has lately found out, in some attempts at least.

    Puzzles start from them: the first step of a puzzle should not be the hopeless one.
    """

    ENOUGH = 20

    def __init__(self, pool: QuestionPool, programs: Programs, rng, known=(), size: int = 400):
        self.pool, self.programs, self.rng = pool, programs, rng
        self.known = collections.deque(known, maxlen=size)

    def __len__(self) -> int:
        return len(self.known)

    def add(self, photo_id: int) -> None:
        if photo_id not in self.known:
            self.known.append(photo_id)

    def draw(self) -> int:
        if len(self.known) >= self.ENOUGH and self.rng.random() < 0.85:
            return self.rng.choice(self.known)
        return self.pool.draw()[2]

    def leads_somewhere(self, photo_id: int, kinds=("person", "article")) -> bool:
        programs = self.programs
        return any(programs.menu(programs.start(photo_id, k)[:8]) for k in kinds)

    def for_proposer(self) -> int:
        """Mostly photos with a person or an article: places make dull puzzles."""
        while True:
            q = self.draw()
            if self.leads_somewhere(q) or (
                    self.rng.random() < 0.15 and self.leads_somewhere(q, ("place",))):
                return q

    def candidates(self, n: int) -> list[dict]:
        """Plain questions that tell which photos the navigator can identify."""
        out = []
        while len(out) < n:
            cell, answer, q = self.pool.draw()
            kind = cell[1]
            good = kind in ("person", "article", "place") and self.leads_somewhere(q)
            if good or (kind == "place" and self.rng.random() < 0.1):
                out.append(self.pool.question(cell, answer, q))
        return out


class PuzzleSource:
    """Puzzles drawn straight from the graph, of two or three steps."""

    def __init__(self, starts: StartPhotos, programs: Programs, rng):
        self.starts, self.programs, self.rng = starts, programs, rng
        self.lately = collections.deque(maxlen=60)  # answers that do not come again soon

    def draw(self) -> dict:
        programs = self.programs
        while True:
            q = self.starts.draw()
            program = programs.draw(q, self.rng.choice((2, 3)), self.rng, 4)
            if not program or VAGUE & set(program["steps"]):
                continue
            if not makes_sense(programs, q, program):
                continue
            if any(answer in self.lately for answer in program["truth"]):
                continue
            self.lately.extend(program["truth"])
            _, trail = programs.run(q, program["start"], program["steps"])
            names = programs.collection.names
            return dict(program, photo=q, source=programs.collection.photos[q].source,
                        kind="program", trail=[names(entries) for entries in trail[:-1]],
                        text="Question: " + program["question"])


class Replay:
    """Tasks that were solved in some attempts only.  They return until always right or never."""

    def __init__(self, tasks=(), size: int = 300):
        self.tasks = collections.deque(tasks, maxlen=size)

    def __len__(self) -> int:
        return len(self.tasks)

    def of_kind(self, puzzles: bool) -> list[dict]:
        return [t for t in self.tasks if (t["kind"] == "program") == puzzles]

    def update(self, task: dict, solved: float) -> None:
        key = (task["text"], task["photo"])
        old = [i for i, t in enumerate(self.tasks) if (t["text"], t["photo"]) == key]
        undecided = 0 < solved < 1
        if old and not undecided:
            del self.tasks[old[0]]
        elif undecided and not old:
            self.tasks.append({k: v for k, v in task.items() if k != "walk_index"})


def save_state(folder: Path, starts: StartPhotos, replay: Replay, limit: int) -> None:
    """What an interrupted run needs to go on as before."""
    (folder / "able.json").write_text(json.dumps([int(q) for q in starts.known]))
    (folder / "mixed.json").write_text(json.dumps(list(replay.tasks), ensure_ascii=False))
    (folder / "limit.json").write_text(json.dumps(dict(limit=limit)))


def load_state(folder: Path) -> tuple[list[int], list[dict], int | None]:
    def read(name, default):
        path = folder / name
        return json.loads(path.read_text()) if path.exists() else default

    return read("able.json", []), read("mixed.json", []), read("limit.json", {}).get("limit")
