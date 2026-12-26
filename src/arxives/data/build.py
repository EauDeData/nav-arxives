"""Builds a :class:`Collection` from the documented JSON-lines files (``docs/data_format.md``).

    arxives-build INPUT_FOLDER --out archive.pkl
"""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

from arxives.data.collection import SPLITS, Collection, Photo
from arxives.textnorm import display_name, entry_key, normalise, short_name

MAX_TEXT = 600
FIELD_KIND = {"people": "person", "places": "place", "themes": "theme", "articles": "article"}
PHOTO_FIELDS = {
    "id", "file", "description", "years", "dates", "event", "split", "source", *FIELD_KIND
}


def read_jsonl(path: Path):
    """Yields the objects of a JSON-lines file; a missing file is an empty one."""
    if not path.exists():
        return
    with open(path, encoding="utf-8") as f:
        for number, line in enumerate(f, 1):
            if line.strip():
                try:
                    yield json.loads(line)
                except json.JSONDecodeError as error:
                    raise ValueError(f"{path.name}, line {number}: {error}") from None


class Builder:
    """Collects entries, photos and facts.  One name = one entry, whatever its kind."""

    def __init__(self, merge_second_surnames: bool = False):
        self.entries: list[str] = []
        self.index: dict[str, int] = {}
        self.kinds: dict[int, set[str]] = collections.defaultdict(set)
        self.photos: dict[int, Photo] = {}
        self.facts: dict[int, list] = collections.defaultdict(list)
        self.coords: dict[int, tuple[float, float]] = {}
        self.not_people: set[str] = set()
        self.merge_second_surnames = merge_second_surnames

    def entry(self, name: str, kind: str | None = None) -> int | None:
        """The entry with this name, made if it is new; ``None`` for a name without letters."""
        key = entry_key(name)
        if not key:
            return None
        if key not in self.index:
            self.index[key] = len(self.entries)
            self.entries.append(display_name(name))
        if kind:
            self.kinds[self.index[key]].add(kind)
        return self.index[key]

    def person(self, name: str) -> int | None:
        """With ``merge_second_surnames`` a longer Catalan name joins an existing shorter one."""
        if self.merge_second_surnames:
            short = short_name(name)
            if normalise(short) in self.index and normalise(name) not in self.index:
                name = short
        return self.entry(name, "person")

    def add_entry(self, row: dict) -> None:
        """A line of ``entries.jsonl``: declares an entry, its kinds, position and personhood."""
        entry = self.entry(row["name"])
        if entry is None:
            raise ValueError(f"entry without a usable name: {row}")
        self.kinds[entry].update(row.get("kinds", ()))
        if "lat" in row:
            self.coords[entry] = (float(row["lat"]), float(row["lon"]))
        if row.get("is_person") is False:
            self.not_people.add(self.entries[entry])

    def add_photo(self, row: dict) -> None:
        """A line of ``photos.jsonl``."""
        unknown = set(row) - PHOTO_FIELDS
        if unknown:
            raise ValueError(f"photo {row.get('id')}: unknown fields {sorted(unknown)}")
        if row.get("split", "train") not in SPLITS:
            raise ValueError(f"photo {row['id']}: split must be one of {SPLITS}")
        photo_id = int(row["id"])
        if photo_id in self.photos:
            raise ValueError(f"photo {photo_id} appears twice")
        found = {}
        for name, kind in FIELD_KIND.items():
            add = self.person if name == "people" else lambda n, k=kind: self.entry(n, k)
            ids = [add(n) for n in row.get(name, ())]
            found[name] = [e for e in ids if e is not None]
        in_order = [e for name in ("articles", "people", "places", "themes") for e in found[name]]
        years = tuple(row.get("years") or (0, 0))
        self.photos[photo_id] = Photo(
            text=(row.get("description") or "")[:MAX_TEXT],
            years=(int(years[0]), int(years[-1])),
            day=tuple(row.get("dates") or ("", "")),
            entries=list(dict.fromkeys(in_order)),
            people=found["people"],
            places=found["places"],
            articles=found["articles"],
            event=row.get("event", f"photo-{photo_id}"),
            split=row.get("split", "train"),
            source=row.get("source", "main"),
            file=row.get("file"),
        )

    def add_fact(self, row: dict) -> None:
        """A line of ``facts.jsonl``: ``a --relation--> b`` and the way back.

        The way back is called ``inverse``, by default ``"<relation> of"``; ``false`` = none.
        """
        a, b = self.entry(row["a"], row.get("a_kind")), self.entry(row["b"], row.get("b_kind"))
        if a is None or b is None or a == b:
            return
        relation, inverse = row["relation"], row.get("inverse")
        self.facts[a].append((relation, b))
        if inverse is not False:
            self.facts[b].append((inverse or relation + " of", a))

    def finish(self, text_in_photo: dict[int, list] | None = None) -> Collection:
        """Checks the rule that matters most (no event in two splits) and returns the result."""
        split_of: dict[object, str] = {}
        for photo_id, photo in self.photos.items():
            if split_of.setdefault(photo.event, photo.split) != photo.split:
                raise ValueError(f"event {photo.event!r} is in two splits (photo {photo_id})")
        kinds = {e: sorted(k) for e, k in self.kinds.items()}
        persons = {self.entries[e] for e, k in kinds.items() if "person" in k} - self.not_people
        facts = {e: list(dict.fromkeys(pairs)) for e, pairs in self.facts.items()}
        return Collection(
            self.entries, kinds, self.photos, facts, self.coords, persons, text_in_photo
        )


def build(folder: str | Path, merge_second_surnames: bool = False) -> Collection:
    """Reads ``entries``, ``photos``, ``facts`` and ``text`` (all ``.jsonl``) from a folder."""
    folder = Path(folder)
    builder = Builder(merge_second_surnames)
    for row in read_jsonl(folder / "entries.jsonl"):
        builder.add_entry(row)
    for row in read_jsonl(folder / "photos.jsonl"):
        builder.add_photo(row)
    if not builder.photos:
        raise ValueError(f"no photos found in {folder / 'photos.jsonl'}")
    for row in read_jsonl(folder / "facts.jsonl"):
        builder.add_fact(row)
    text = {int(row["id"]): row["lines"] for row in read_jsonl(folder / "text.jsonl")}
    return builder.finish(text)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder")
    parser.add_argument("--out", required=True)
    parser.add_argument("--merge-second-surnames", action="store_true",
                        help="join 'Name Surname i Second' with an existing 'Name Surname'")
    args = parser.parse_args()
    collection = build(args.folder, args.merge_second_surnames)
    collection.save(args.out)
    splits = collections.Counter(p.split for p in collection.photos.values())
    print(f"{len(collection.photos)} photos {dict(splits)}, {len(collection.entries)} entries, "
          f"{sum(map(len, collection.facts.values()))} facts -> {args.out}")


if __name__ == "__main__":
    main()
