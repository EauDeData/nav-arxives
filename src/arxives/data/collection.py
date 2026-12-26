"""The collection: photos, entries (people, places, themes, articles, films) and facts."""

from __future__ import annotations

import pickle
import re
from dataclasses import dataclass, field
from pathlib import Path

from arxives.textnorm import display_name, entry_key, normalise, short_name

YEAR = re.compile(r"\b(1[89]\d\d|20[012]\d)\b")
SPLITS = ("train", "val", "test")


@dataclass(slots=True)
class Photo:
    """One photo and what its record says.  Entries are positions in ``Collection.entries``."""

    text: str = ""
    years: tuple[int, int] = (0, 0)  # (0, 0) = unknown
    day: tuple[str, str] = ("", "")  # exact dates in words, if any
    entries: list[int] = field(default_factory=list)  # everything the record names, in order
    people: list[int] = field(default_factory=list)
    places: list[int] = field(default_factory=list)
    articles: list[int] = field(default_factory=list)
    event: object = None  # photos of one event always share a split
    split: str = "train"
    source: str = "main"  # collection of origin: only for sampling and reports, never shown
    file: str | None = None  # relative to the image folder


class Collection:
    """Everything the archive knows, without vectors or pixels."""

    def __init__(
        self,
        entries: list[str],
        kinds: dict[int, list[str]],
        photos: dict[int, Photo],
        facts: dict[int, list[tuple[str, int]]],
        coords: dict[int, tuple[float, float]] | None = None,
        persons: set[str] | None = None,
        text_in_photo: dict[int, list] | None = None,
    ):
        self.entries = entries
        self.kinds = kinds
        self.photos = photos
        self.facts = facts
        self.coords = coords or {}
        #: names that really are people ("person" entries may also be companies or ensembles)
        self.persons = persons if persons is not None else {
            name for i, name in enumerate(entries) if "person" in kinds.get(i, ())
        }
        self.text_in_photo = text_in_photo or {}
        self.index = {normalise(name): i for i, name in enumerate(entries)}

    # ---- files ---------------------------------------------------------------------------------
    def save(self, path: str | Path) -> None:
        keys = ("entries", "kinds", "photos", "facts", "coords", "persons", "text_in_photo")
        with open(path, "wb") as f:
            pickle.dump({k: getattr(self, k) for k in keys}, f, protocol=4)

    @classmethod
    def load(cls, path: str | Path) -> "Collection":
        """Reads a file written by :meth:`save`.  It is a pickle: only open files you built."""
        with open(path, "rb") as f:
            return cls(**pickle.load(f))

    # ---- names ---------------------------------------------------------------------------------
    def names(self, ids) -> list[str]:
        return [self.entries[e] for e in ids]

    def is_person(self, entry: int) -> bool:
        return self.entries[entry] in self.persons

    def exact(self, name: str) -> int | None:
        """The entry with this name, qualifiers ignored."""
        return self.index.get(entry_key(name))

    def by_short_name(self, name: str) -> int | None:
        return self.index.get(normalise(short_name(display_name(name))))

    # ---- questions about a photo ---------------------------------------------------------------
    def askable(self, photo_id: int) -> list[tuple[str, str]]:
        """What can be asked about a photo, as (kind, answer)."""
        photo = self.photos[photo_id]
        people = [self.entries[e] for e in photo.people[:6] if self.is_person(e)][:3]
        out = [("person", name) for name in people]
        out += [("place", self.entries[e]) for e in photo.places[:2]]
        out += [("article", self.entries[e]) for e in photo.articles[:2]]
        first, last = photo.years
        if first and last and last - first <= 2:
            out.append(("year", str(first) if first == last else f"{first}-{last}"))
        return out

    def all_answers(self, photo_id: int, kind: str) -> list[str]:
        """Every accepted answer of one kind (names only; years are in :meth:`askable`)."""
        photo = self.photos[photo_id]
        if kind == "person":
            return [self.entries[e] for e in photo.people if self.is_person(e)]
        return self.names(photo.places if kind == "place" else photo.articles)

    def record(self, photo_id: int) -> str:
        """The record in words.  Shown to the proposer only, never to the navigator."""
        photo = self.photos[photo_id]
        date = photo.day[0] or (photo.years[0] or "unknown")
        names = "; ".join(self.names(photo.entries[:8]))
        return f"Record: {photo.text or 'no description'} | names: {names} | date: {date}"

    def is_right(self, kind: str, truth, answer, entry: int | None = None) -> bool:
        """Is the answer accepted?  ``truth`` may be a list.  Years may be off by one."""
        if isinstance(truth, list):
            return any(self.is_right(kind, t, answer, entry) for t in truth)
        answer = str(answer or "")
        if kind == "year":
            found = YEAR.findall(answer)
            years = [int(y) for y in truth.split("-")]
            return bool(found) and years[0] - 1 <= int(found[0]) <= years[-1] + 1
        target = self.exact(truth)
        return normalise(answer) == normalise(truth) or (target is not None and entry == target)

    def events(self, photo_ids) -> set:
        return {self.photos[q].event for q in photo_ids}
