"""Programs over the archive.

A program starts at what a photo shows (a person, a place, an article) and walks by named steps:

    person -> director of -> cast
    "Find an actor in a film directed by the person in this photo."

The archive runs the program, so its answer is known to be right as far as the graph is right.
"""

from __future__ import annotations

import collections

from arxives.archive.archive import FACT_KINDS, FACTS_PER_KIND
from arxives.data.collection import Collection

#: steps along facts: relation -> the words used in the question
FACT_STEPS = {
    "cast of": "a film starring {}",
    "director of": "a film directed by {}",
    "cast": "an actor in {}",
    "director": "the director of {}",
    "writer": "the writer of {}",
    "producer": "the producer of {}",
    "year": "the year of {}",
    "spouse": "the spouse of {}",
    "father": "the father of {}",
    "mother": "the mother of {}",
    "child": "a child of {}",
    "sibling": "a sibling of {}",
    "born in": "the birthplace of {}",
    "died in": "the place of death of {}",
    "party": "the political party of {}",
    "position held": "a position held by {}",
    "student of": "a teacher of {}",
    "influenced by": "someone who influenced {}",
    "award": "an award received by {}",
    "educated at": "the place of study of {}",
    "creator": "the creator of {}",
    "founded by": "the founder of {}",
    "conflict": "a war fought by {}",
    "is in": "the place that contains {}",
    "writer of": "a film written by {}",
    "producer of": "a film produced by {}",
    "child of": "a parent of {}",
    "student of of": "a student of {}",
    "influenced by of": "someone influenced by {}",
    "born in of": "a person born in {}",
    "died in of": "a person who died in {}",
    "educated at of": "a person who studied at {}",
    "employer": "an employer of {}",
    "employer of": "a person employed by {}",
    "member of": "a group {} belonged to",
    "member of of": "a member of {}",
    "award of": "a person who received {}",
    "founded by of": "something founded by {}",
    "creator of": "a work by {}",
    "notable work": "a notable work of {}",
    "conflict of": "a person who fought in {}",
    "participant": "a participant in {}",
    "participant of": "an event with the participation of {}",
    "party of": "a member of the political party {}",
    "succeded or preceded by": "the predecessor or successor of {}",  # spelt so in the source data
    "religion": "the religion of {}",
    "headquarters": "the headquarters of {}",
    "headquarters of": "an organisation with its headquarters in {}",
}
#: steps along photos: who or what appears most often together with an entry
SEEN_STEPS = {
    "most seen with": "the person seen most often in the photos of {}",
    "most seen in": "the place seen most often in the photos of {}",
}
STEPS = {**FACT_STEPS, **SEEN_STEPS}
#: steps that make no sense from a place
ONLY_FROM_PEOPLE = {
    "cast of", "director of", "writer of", "producer of", "spouse", "father", "mother", "child",
    "child of", "sibling", "born in", "died in", "educated at", "student of", "student of of",
    "party", "position held", "employer",
}
STARTS = {
    "person": "the person in this photo",
    "place": "the place in this photo",
    "article": "the subject of this photo",
}
MANY = 8  # a step that is taken from more entries than this is no puzzle


class Programs:
    """Runs, checks, words and draws programs."""

    def __init__(self, collection: Collection):
        self.collection = collection
        self.photos_of = collections.defaultdict(list)
        for q, photo in collection.photos.items():
            if photo.split == "train":
                for entry in photo.entries:
                    self.photos_of[entry].append(q)
        self.memo: dict[tuple[int, str], list[int]] = {}

    # ---- walking -------------------------------------------------------------------------------
    def start(self, photo_id: int, kind: str) -> list[int]:
        """The entries a program can start from."""
        photo = self.collection.photos[photo_id]
        if kind == "person":
            return [e for e in photo.people if self.collection.is_person(e)]
        if kind == "place":
            return photo.places[:1]
        return photo.articles[:3] if kind == "article" else []

    def go(self, entry: int, step: str) -> list[int]:
        """One step from one entry."""
        place = "place" in self.collection.kinds.get(entry, ())
        if step in ONLY_FROM_PEOPLE and place and not self.collection.is_person(entry):
            return []
        if step in FACT_STEPS:
            facts = self.collection.facts.get(entry, ())
            return list(dict.fromkeys(other for relation, other in facts if relation == step))
        if step in SEEN_STEPS:
            if (entry, step) not in self.memo:
                self.memo[entry, step] = self._most_seen(entry, step)
            return self.memo[entry, step]
        return []

    def _most_seen(self, entry: int, step: str) -> list[int]:
        """The clear winner, counted in photos as on the page, or nobody."""
        people = step == "most seen with"
        events, count = collections.defaultdict(set), collections.Counter()
        for q in self.photos_of.get(entry, ())[:3000]:
            photo = self.collection.photos[q]
            for other in photo.people if people else photo.places:
                if other != entry and (not people or self.collection.is_person(other)):
                    events[other].add(photo.event)
                    count[other] += 1
        top = count.most_common(2)
        if not top or len(events[top[0][0]]) < 3:
            return []
        clear = len(top) < 2 or top[0][1] >= 1.4 * top[1][1]
        return [top[0][0]] if clear else []

    def step(self, entries: list[int], step: str, seen: set[int], go=None) -> list[int]:
        """One step from several entries, never back to where the walk has been."""
        go = go or self.go
        reached = dict.fromkeys(z for e in entries[:MANY] for z in go(e, step))
        return [z for z in reached if z not in seen]

    def menu(self, entries: list[int]) -> list[str]:
        """The steps that lead somewhere."""
        return [step for step in STEPS if any(self.go(e, step) for e in entries)]

    def run(self, photo_id: int, start: str, steps: list[str]):
        """-> (entries reached, entries after every step), or ``None`` if it leads nowhere."""
        entries = self.start(photo_id, start)
        trail, seen = [entries], set(entries)
        for step in steps:
            if len(entries) > MANY:
                return None
            entries = self.step(entries, step, seen)
            trail.append(entries)
            seen |= set(entries)
            if not entries:
                return None
        return (entries, trail) if len(entries) <= 60 else None

    # ---- fairness ------------------------------------------------------------------------------
    def shown(self, entry: int) -> dict[str, list[int]]:
        """The links that the page of an entry really displays."""
        facts: dict[str, list[int]] = {}
        for relation, other in self.collection.facts.get(entry, ()):
            facts.setdefault(relation, []).append(other)
        return {r: others[:FACTS_PER_KIND] for r, others in list(facts.items())[:FACT_KINDS]}

    def fair(self, photo_id: int, start: str, steps: list[str]) -> bool:
        """Can a right answer be reached by following displayed links only?"""
        def go(entry, step):
            return self.shown(entry).get(step, ()) if step in FACT_STEPS else self.go(entry, step)

        entries = self.start(photo_id, start)
        seen = set(entries)
        for step in steps:
            entries = self.step(entries, step, seen, go)
            seen |= set(entries)
        return bool(entries)

    # ---- questions -----------------------------------------------------------------------------
    def ask(self, start: str, steps: list[str]) -> str:
        """The program in words."""
        text = STARTS[start]
        for step in steps:
            text = STEPS[step].format(text)
        return f"Find {text}."

    def draw(self, photo_id: int, depth: int, rng, tries: int = 12) -> dict | None:
        """A random program of this depth with one to three right answers."""
        starts = [k for k in ("person", "article", "place")
                  if 0 < len(self.start(photo_id, k)) <= 3]
        for _ in range(tries if starts else 0):
            kind = rng.choice(starts)
            entries, steps = self.start(photo_id, kind), []
            seen = set(entries)
            for d in range(depth):
                menu = self.menu(entries)
                if not menu:
                    break
                step = rng.choice(menu)
                entries = self.step(entries, step, seen)
                seen |= set(entries)
                steps.append(step)
                if not 0 < len(entries) <= (3 if d == depth - 1 else MANY):
                    break
            else:
                return dict(start=kind, steps=steps, truth=self.collection.names(entries),
                            question=self.ask(kind, steps))
        return None
