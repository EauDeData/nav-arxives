"""The word index of the search bar (SQLite FTS5, accents ignored)."""

from __future__ import annotations

import re
import sqlite3
import threading
from pathlib import Path

from arxives.data.collection import Collection


def build_word_index(collection: Collection, path: str | Path) -> None:
    """Indexes description and names of every photo in view."""
    db = sqlite3.connect(path)
    db.execute(
        "CREATE VIRTUAL TABLE w USING fts5"
        "(t, content='', tokenize=\"unicode61 remove_diacritics 2\")"
    )
    rows = (
        (q + 1, photo.text + " " + " ".join(collection.names(photo.entries)))
        for q, photo in collection.photos.items()
        if photo.split == "train"
    )
    db.executemany("INSERT INTO w(rowid, t) VALUES (?, ?)", rows)
    db.execute("INSERT INTO w(w) VALUES('optimize')")
    db.commit()
    db.close()


class WordIndex:
    """Photos that contain the words of a query, best first."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.local = threading.local()  # one connection per thread

    def _ask(self, words: list[str], joiner: str, limit: int) -> list[int]:
        if not hasattr(self.local, "db"):
            uri = f"{self.path.resolve().as_uri()}?mode=ro"
            self.local.db = sqlite3.connect(uri, uri=True)
        match = joiner.join(f'"{w}"' for w in words)
        sql = "SELECT rowid FROM w WHERE w MATCH ? ORDER BY rank LIMIT ?"
        return [row[0] - 1 for row in self.local.db.execute(sql, (match, limit))]

    def search(self, query: str, limit: int = 60) -> list[int]:
        """All words first; with few hits, also any of the four longest words."""
        words = [w for w in re.findall(r"\w+", query) if len(w) > 1][:12]
        if not words:
            return []
        hits = self._ask(words, " AND ", limit)
        long = [w for w in words if len(w) > 4]
        if len(hits) < 8 and long:
            more = self._ask(sorted(long, key=len)[-4:], " OR ", limit)
            hits += [q for q in more if q not in hits]
        return hits
