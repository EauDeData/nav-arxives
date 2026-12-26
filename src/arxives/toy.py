"""A tiny invented archive: made-up people, places and films, and drawn coloured shapes.

    arxives-toy OUT_FOLDER

It has the documented input format and is large enough for every part of the code to run on a
CPU in seconds.  Nothing in it is real, and scores on it mean nothing.  ``ToyEncoder`` and
``ToyDetector`` stand in for CLIP and OWLv2.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

FIRST = ("Alda", "Bero", "Cinta", "Dorval", "Elna", "Fero", "Gisca", "Hulo", "Irma", "Jorn",
         "Kelda", "Loric")
LAST = ("Vantor", "Mirelle", "Oskund", "Tarrava", "Quillfer")
TOWNS = ("Port Almar", "Vell de Brum", "Santa Ondra", "Tolvic", "Marrow Bay", "Esquerol",
         "Nimbra", "Castell Odar", "Rivolta", "Pell")
REGIONS = ("Upper Zembla", "Lower Zembla")
THEMES = ("festivals", "bridges", "harbours", "sport", "theatre")
FILMS = ("The Glass Ferry", "A Winter in Tolvic", "Nine Lanterns", "Paper Harbour",
         "The Clockmaker's Dog", "Salt", "Midnight Tram", "The Last Orchard")
ARTICLES = ("Zembla lighthouse", "Brum viaduct", "Order of the Lantern", "Almar regatta")


def photo_rows(rng: random.Random, people: list[str]) -> list[dict]:
    """Three collections, like the real one: a town archive, an encyclopedia, film stills."""
    rows, photo_id = [], 0

    def split(i):
        return "val" if i % 10 == 8 else "test" if i % 10 == 9 else "train"

    for event in range(420):
        who = rng.sample(people, rng.choice((1, 1, 2)))
        where, theme, year = rng.choice(TOWNS), rng.choice(THEMES), rng.randint(1920, 1985)
        for shot in range(rng.choice((1, 1, 2, 3))):
            rows.append(dict(
                id=photo_id, description=f"{who[0]} at the {theme} of {where}, picture {shot + 1}",
                years=[year, year + rng.choice((0, 0, 1))], people=who, places=[where],
                themes=[theme], event=f"town-{event}", split=split(event), source="town"))
            photo_id += 1
    for event in range(120):
        rows.append(dict(id=1000 + event, description="", articles=[rng.choice(ARTICLES)],
                         event=f"wiki-{event}", split=split(event), source="wiki"))
    for event in range(80):
        film = event % len(FILMS)
        cast = [people[(film * 3 + k) % len(people)] for k in range(3)]
        rows.append(dict(
            id=2000 + event, description=f"A scene from a film with {cast[0]} and {cast[1]}",
            years=[1930 + film, 1930 + film], people=cast, themes=["theatre"],
            event=f"film-{event}", split=split(event), source="film"))
    return rows


def fact_rows(rng: random.Random, people: list[str]) -> list[dict]:
    rows = []

    def add(a, relation, b, a_kind, b_kind, inverse=None):
        rows.append(dict(a=a, relation=relation, b=b, a_kind=a_kind, b_kind=b_kind,
                         inverse=inverse))

    for i, town in enumerate(TOWNS):
        add(town, "is in", REGIONS[i % 2], "place", "place", "contains")
    for i, film in enumerate(FILMS):
        for k in range(3):
            add(people[(i * 3 + k) % len(people)], "cast of", film, "person", "film", "cast")
        add(people[(i * 5 + 1) % len(people)], "director of", film, "person", "film", "director")
        add(film, "year", str(1930 + i), "film", "year")
    for i, person in enumerate(people):
        add(person, "born in", rng.choice(TOWNS), "person", "place")
        if i % 4 == 0:
            add(person, "spouse", people[i + 1], "person", "person", "spouse")
        if i % 3 == 0:
            add(person, "award", "Order of the Lantern", "person", "article")
    return rows


def draw_photo(row: dict) -> Image.Image:
    """Shapes and colours that follow from the names, so that alike photos look alike."""
    names = [*row.get("people", ()), *row.get("places", ()), *row.get("articles", ())]
    colours = [tuple(hashlib.md5(n.encode()).digest()[:3]) for n in names] or [(90, 90, 90)]
    image = Image.new("RGB", (160, 120), colours[-1])
    draw, rng = ImageDraw.Draw(image), random.Random(row["id"])
    for i, colour in enumerate(colours):
        x, y = 15 + 45 * i + rng.randint(-8, 8), 30 + rng.randint(-10, 10)
        draw.ellipse((x, y, x + 40, y + 55), fill=colour, outline=(255, 255, 255))
    return image


def write_toy(folder: str | Path, seed: int = 0) -> Path:
    """Writes the input files and the drawings."""
    folder, rng = Path(folder), random.Random(seed)
    (folder / "images").mkdir(parents=True, exist_ok=True)
    people = [f"{first} {last}" for last in LAST for first in FIRST]
    photos, texts = photo_rows(rng, people), []
    for row in photos:
        row["file"] = f"{row['id']:05d}.png"
        draw_photo(row).save(folder / "images" / row["file"])
        if row["id"] % 7 == 0:
            texts.append(dict(id=row["id"], lines=[["GRAND FAIR", 97.0], ["blurred", 20.0]]))
    entries = [dict(name=town, kinds=["place"], lat=41 + i / 20, lon=2 + i / 30)
               for i, town in enumerate(TOWNS)]
    for name, rows in (("entries", entries), ("photos", photos),
                       ("facts", fact_rows(rng, people)), ("text", texts)):
        with open(folder / f"{name}.jsonl", "w", encoding="utf-8") as f:
            f.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    return folder


class ToyEncoder:
    """Vectors without a model: words are hashed, pictures are shrunk to a few colours."""

    size = 64

    def _word(self, word: str) -> np.ndarray:
        seed = int.from_bytes(hashlib.md5(word.lower().encode()).digest()[:4], "little")
        return np.random.RandomState(seed).randn(self.size)

    def text(self, texts: list[str]) -> torch.Tensor:
        rows = [sum((self._word(w) for w in t.split()), np.zeros(self.size) + 1e-6)
                for t in texts]
        return torch.nn.functional.normalize(torch.tensor(np.array(rows)).float(), dim=-1)

    def names(self, names: list[str]) -> torch.Tensor:
        return self.text(names)

    def images(self, images: list[np.ndarray]) -> torch.Tensor:
        project = torch.from_numpy(np.random.RandomState(0).randn(48, self.size)).float()
        small = [np.array(Image.fromarray(np.ascontiguousarray(i)).resize((4, 4))) for i in images]
        x = torch.tensor(np.array(small)).float().flatten(1) / 255 - 0.5
        return torch.nn.functional.normalize(x @ project, dim=-1)


class ToyDetector:
    """Finds everything in the middle of the picture, except ghosts."""

    def __call__(self, images, parts):
        return [([500.0, 500.0, 400.0, 400.0], 0.01 if part == "ghost" else 0.9)
                for part in parts]


@dataclass
class Toy:
    """The toy archive, open."""

    folder: Path
    collection: object
    vectors: object
    archive: object
    reader: object
    encoder: ToyEncoder


def open_toy(folder: str | Path) -> Toy:
    """Builds and opens the archive in a folder written by :func:`write_toy`, on the CPU."""
    from arxives.archive.archive import Archive
    from arxives.archive.vectors import Vectors
    from arxives.archive.words import WordIndex, build_word_index
    from arxives.clip.embed import embed_names, embed_photos
    from arxives.data.build import build
    from arxives.data.photos import PhotoReader

    folder = Path(folder)
    collection = build(folder)
    encoder, reader = ToyEncoder(), PhotoReader(collection, folder / "images")
    ids = sorted(collection.photos)
    with ThreadPoolExecutor(4) as pool:
        photos = torch.from_numpy(embed_photos(encoder, reader.square, ids, pool))
    vectors = Vectors(torch.tensor(ids), photos, embed_names(encoder, collection.entries))
    index = folder / "words.db"
    index.unlink(missing_ok=True)
    build_word_index(collection, index)
    archive = Archive(collection, vectors, WordIndex(index), encoder, ToyDetector(),
                      reader.square, "cpu")
    return Toy(folder, collection, vectors, archive, reader, encoder)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    print("toy archive ->", write_toy(args.folder, args.seed))


if __name__ == "__main__":
    main()
