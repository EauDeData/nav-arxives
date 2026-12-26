"""The archive: what each tool returns.

A request is a dict with ``photo`` (the photo the question is about) and ``action``:

=========== ============================ ======================================================
action      arguments                    result
=========== ============================ ======================================================
search      query, from?, to?            photos by words and by meaning; entries with a like name
similar     part?, query?                photos like this one (or a part of it); what fits best
open        entry                        the page of an entry: facts, company, places, photos
find        entry, other                 photos with both; the chain of facts that joins them
compare     entries                      candidates side by side against the photo
read_text   --                           text read in the photo beforehand
answer      entry                        the entry with that name, if there is one
=========== ============================ ======================================================

What a player must not see is removed here, for every action: the photo itself, all photos of its
event and near-copies.  Only photos of the training split are ever returned.
"""

from __future__ import annotations

import collections
import re
import threading
import warnings
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
import torch
from PIL import Image

from arxives.archive.vectors import Vectors
from arxives.archive.words import WordIndex
from arxives.data.collection import Collection
from arxives.data.photos import SIDE
from arxives.textnorm import entry_key, normalise

NEAR_COPY = 0.93  # photos more alike than this are hidden together with the pending one
BATCH = 64
MAX_VISITORS = 200
BLANK = -1  # the visitor without a photo
VOTERS = 50  # similar photos that vote for what a photo shows
FACT_KINDS, FACTS_PER_KIND = 12, 5  # what a page shows
KIND_OF_GROUP = (("people", "person"), ("places", "place"), ("articles", "article"))


@dataclass
class Pending:
    """The photo a request is about."""

    hidden: set[int]
    hidden_rows: torch.Tensor
    vector: torch.Tensor
    likeness: torch.Tensor  # to every photo in view


class Archive:
    """All tools over one collection.

    encoder    needs ``text(list)``, ``names(list)`` and ``images(list)`` (``ClipEncoder``)
    detector   finds a named part (``PartDetector``)
    read_square   photo id -> square uint8 image
    """

    def __init__(self, collection: Collection, vectors: Vectors, words: WordIndex, encoder,
                 detector, read_square, device: str = "cuda"):
        self.collection, self.words, self.device = collection, words, device
        self.encoder, self.detector, self.read_square = encoder, detector, read_square
        self.entries, self.photos = collection.entries, collection.photos
        if len(vectors.names) != len(self.entries):
            raise ValueError("the name vectors do not belong to this collection: embed it again")
        self.lock, self.pool = threading.Lock(), ThreadPoolExecutor(16)
        self.visitors: dict[int, tuple] = {}  # photos from outside, see add_visitor
        self.next_visitor = BLANK - 1
        self._index_photos(vectors)
        self._index_entries(vectors)

    # ---- preparation ---------------------------------------------------------------------------
    def _index_photos(self, vectors: Vectors) -> None:
        vectors = vectors.only_known(self.photos)
        ids = vectors.ids.tolist()
        self.all_vectors = vectors.photos  # pending photos included; stays in main memory
        self.row_of = {q: i for i, q in enumerate(ids)}
        self.in_view = [q for q in ids if self.photos[q].split == "train"]
        rows = torch.tensor([self.row_of[q] for q in self.in_view], dtype=torch.long)
        self.view_vectors = vectors.photos[rows].to(self.device)
        self.position = {q: i for i, q in enumerate(self.in_view)}
        self.of_event = collections.defaultdict(list)
        for q in self.in_view:
            self.of_event[self.photos[q].event].append(q)
        self.years = torch.tensor([self.photos[q].years for q in self.in_view],
                                  device=self.device)

    def _index_entries(self, vectors: Vectors) -> None:
        kinds, n = self.collection.kinds, len(self.entries)
        pairs = [(e, i) for i, q in enumerate(self.in_view) for e in self.photos[q].entries]
        where = torch.tensor(pairs).T
        with warnings.catch_warnings():  # "sparse CSR support is in beta state"
            warnings.simplefilter("ignore")
            links = torch.sparse_coo_tensor(where, torch.ones(where.shape[1]),
                                            (n, len(self.in_view))).coalesce()
            self.photos_by_entry = links.to_sparse_csr()
        self.links = links.to(self.device)
        self.photo_count = torch.sparse.sum(self.links, 1).to_dense()
        self.name_vectors = vectors.names.to(self.device)

        def mask(test):
            return torch.tensor([test(e) for e in range(n)], device=self.device)

        self.group = {
            group: mask(lambda e, k=kind: k in kinds.get(e, ())
                        and (k != "person" or self.collection.is_person(e)))
            for group, kind in KIND_OF_GROUP
        }
        self.searchable = mask(lambda e: not set(kinds.get(e, [])) <= {"year", "film"})
        # "Vic, Osona" can be asked for as "Vic" when there is only one Vic
        full = collections.defaultdict(set)
        for e, name in enumerate(self.entries):
            if ", " in name and {"place", "film"} & set(kinds.get(e, ())):
                full[normalise(name.rsplit(", ", 1)[0])].add(e)
        self.alias = {k: min(v) for k, v in full.items()
                      if len(v) == 1 and k not in self.collection.index}
        self.mapped = list(self.collection.coords)
        self.map_radians = np.radians(
            np.array([self.collection.coords[e] for e in self.mapped]).reshape(-1, 2))

    # ---- small helpers -------------------------------------------------------------------------
    def entry(self, name) -> int | None:
        """The entry a player means, also under an unambiguous shorter name."""
        text = str(name or "")
        key = entry_key(text)
        if key in self.collection.index:
            return self.collection.index[key]
        if key in self.alias:
            return self.alias[key]
        return self.collection.by_short_name(text)

    def similar_names(self, name, k: int = 5) -> list[str]:
        vector = self.encoder.names([str(name)[:200]])[0].half()
        best = (self.name_vectors @ vector).topk(min(k, len(self.entries))).indices.tolist()
        return list(dict.fromkeys(self.entries[i] for i in best))

    def card(self, photo_id: int) -> dict:
        """What a result shows of a photo.  ``photo`` is for checks; players never see it."""
        photo = self.photos[photo_id]
        first, last = photo.years
        if first and first == last:
            when = f"{first}"
        elif first and last:
            when = f"{first}-{last}"
        else:
            when = str(first or "")
        start, end = photo.day or ("", "")
        whole_years = start[:5] == "01/01" and end[:5] == "31/12"
        if start and not whole_years:
            when = start if start == end or not end else f"{start} to {end}"
        return dict(photo=photo_id, who=self.collection.names(photo.entries[:5]), when=when,
                    text=photo.text[:170])

    def pick(self, ranked, hidden: set[int], k: int) -> list[int]:
        """The first ``k`` photos, one per event, without the hidden ones."""
        out, seen = [], set()
        for q in ranked:
            event = self.photos[q].event
            if q in hidden or event in seen:
                continue
            seen.add(event)
            out.append(q)
            if len(out) == k:
                break
        return out

    def best(self, scores: torch.Tensor, n: int = 300) -> list[int]:
        return [self.in_view[i] for i in scores.topk(min(n, len(scores))).indices.tolist()]

    def _columns(self, entry: int) -> torch.Tensor:
        start = self.photos_by_entry.crow_indices()
        return self.photos_by_entry.col_indices()[int(start[entry]):int(start[entry + 1])]

    def photos_of(self, entry: int) -> list[int]:
        return [self.in_view[i] for i in self._columns(entry).tolist()]

    def nearby(self, entry: int, km: float = 15, k: int = 6) -> list[str]:
        """The nearest places on the map."""
        if entry not in self.collection.coords:
            return []
        lat, lon = np.radians(self.collection.coords[entry])
        north = self.map_radians[:, 0] - lat
        east = np.cos(lat) * (self.map_radians[:, 1] - lon)
        distance = 6371 * np.sqrt(north**2 + east**2)
        out = []
        for i in np.argsort(distance)[:60]:
            name = self.entries[self.mapped[i]]
            if self.mapped[i] != entry and distance[i] <= km and ", " not in name:
                out.append(f"{name} ({distance[i]:.0f} km)")
        return out[:k]

    def fits(self, likeness: torch.Tensor, vector: torch.Tensor, hidden_rows) -> dict:
        """What the photo probably shows: its CLIP names plus the votes of similar photos."""
        likeness = likeness.clone().float()
        likeness[hidden_rows] = -1
        top = likeness.topk(min(VOTERS, len(likeness)))
        weight = (top.values * 50).softmax(0)
        vote = torch.zeros(len(likeness), device=self.device).scatter(0, top.indices, weight)
        votes = torch.sparse.mm(self.links, vote[:, None])[:, 0]
        names = 100 * (self.name_vectors @ vector.half()).float()
        score = names + 5 * (votes + 1e-3).log()
        out = {}
        for group, allowed in self.group.items():
            ranked = score.masked_fill(~allowed, -1e9).topk(min(5, len(score)))
            out[group] = [self.entries[i] for i in ranked.indices.tolist()]
        years = collections.Counter()
        for (first, last), w in zip(self.years[top.indices].tolist(), weight.tolist()):
            if first and last - first <= 5:
                for year in range(first - 1, last + 2):
                    years[year] += w * (1 if year in (first, last) else 0.5)
        return dict(out, years=[str(y) for y, _ in years.most_common(4)])

    def chain(self, start: int, goal: int) -> list[str] | None:
        """The shortest chain of facts between two entries, up to three facts."""
        before = {start: None}
        frontier = [start]
        for _ in range(3):
            reached = []
            for entry in frontier:
                links = self.collection.facts.get(entry, ())
                if len(links) > 400 and entry != start:
                    continue  # everything is linked through a hub
                for relation, other in links:
                    if other in before:
                        continue
                    before[other] = (entry, relation)
                    reached.append(other)
                    if other == goal:
                        out = []
                        while before[other]:
                            origin, relation = before[other]
                            out.append(f"{self.entries[origin]} --{relation}--> "
                                       f"{self.entries[other]}")
                            other = origin
                        return out[::-1]
                if len(before) > 6000:
                    return None
            frontier = reached
        return None

    # ---- photos from outside -------------------------------------------------------------------
    @torch.no_grad()
    def add_visitor(self, image: np.ndarray | None = None) -> int:
        """Lets the archive be used about a photo that is not in the collection.

        ``image`` is a uint8 array (height x width x 3), or ``None`` for a request without a
        photo.  Returns the (negative) id to use in requests.  The oldest ones are forgotten.
        """
        if image is None and BLANK in self.visitors:
            return BLANK
        vector = torch.zeros(self.view_vectors.shape[1], dtype=self.view_vectors.dtype)
        if image is not None:
            with self.lock:
                vector = self.encoder.images([image])[0].to(vector).cpu()
        with self.lock:
            if image is None:
                photo_id = BLANK
            else:
                photo_id, self.next_visitor = self.next_visitor, self.next_visitor - 1
            self.visitors[photo_id] = (vector, image)
            while len(self.visitors) > MAX_VISITORS:
                del self.visitors[max(q for q in self.visitors if q != BLANK)]
        return photo_id

    def _square(self, photo_id: int) -> np.ndarray:
        if photo_id not in self.visitors:
            return self.read_square(photo_id)
        image = Image.fromarray(self.visitors[photo_id][1])
        return np.array(image.resize((SIDE, SIDE), Image.BICUBIC))

    def _visiting(self, photo_id: int) -> Pending:
        """Nothing is hidden for a photo from outside: there is no answer to protect."""
        vector = self.visitors[photo_id][0].to(self.device)
        none = torch.zeros(0, dtype=torch.long, device=self.device)
        return Pending({photo_id}, none, vector.float(), self.view_vectors @ vector)

    def _no_photo(self, request: dict) -> dict | None:
        """The answer for tools that a request without a photo, or an unread one, cannot use."""
        known = self.visitors.get(request["photo"])
        if known is None:
            return None
        if known[1] is None and request["action"] in ("similar", "compare", "read_text"):
            return dict(error="this request has no photo, so this tool cannot be used")
        if request["action"] == "read_text":
            return dict(error="the text in this photo has not been read")
        return None

    # ---- requests ------------------------------------------------------------------------------
    def step(self, requests: list[dict]) -> list[dict]:
        """Answers a list of requests, in order."""
        out = []
        for i in range(0, len(requests), BATCH):
            out += self._safely(requests[i:i + BATCH])
        return out

    def _safely(self, requests: list[dict]) -> list[dict]:
        """One odd request must not spoil the others: on trouble, halve and try again."""
        try:
            with self.lock:
                return self._answer(requests)
        except torch.OutOfMemoryError:
            trouble = "out of memory"
        except Exception as error:  # noqa: BLE001 - whatever a model wrote must not stop it
            trouble = repr(error)[:300]
        if trouble == "out of memory":
            torch.cuda.empty_cache()
            if len(requests) == 1:
                raise RuntimeError(trouble)
        elif len(requests) == 1:
            print("odd request:", trouble, "| action", requests[0].get("action"), flush=True)
            return [dict(error="the archive could not do this")]
        half = len(requests) // 2
        return self._safely(requests[:half]) + self._safely(requests[half:])

    def _pending(self, photo_id: int) -> Pending:
        if photo_id in self.visitors:
            return self._visiting(photo_id)
        vector = self.all_vectors[self.row_of[photo_id]].to(self.device)
        likeness = self.view_vectors @ vector
        copies = (likeness > NEAR_COPY).nonzero()[:, 0].tolist()
        hidden = set(self.of_event.get(self.photos[photo_id].event, ())) | {photo_id}
        hidden |= {self.in_view[i] for i in copies}
        rows = torch.tensor([self.position[q] for q in hidden if q in self.position],
                            device=self.device, dtype=torch.long)
        return Pending(hidden, rows, vector.float(), likeness)

    @torch.no_grad()
    def _answer(self, requests: list[dict]) -> list[dict]:
        results: list[dict | None] = [self._no_photo(r) for r in requests]
        pending = {q: self._pending(q) for q in {r["photo"] for r in requests}}
        self._search(requests, pending, results)
        self._similar(requests, pending, results)
        tools = dict(read_text=self._read_text, answer=self._resolve, open=self._open,
                     find=self._find, compare=self._compare)
        for i, request in enumerate(requests):
            if results[i] is None:
                tool = tools.get(request["action"])
                results[i] = tool and tool(request, pending[request["photo"]])
                results[i] = results[i] or dict(error="unknown or incomplete action")
        return results

    # ---- search --------------------------------------------------------------------------------
    def _search(self, requests, pending, results) -> None:
        mine = [i for i, r in enumerate(requests)
                if results[i] is None and r["action"] == "search" and str(r.get("query") or "").strip()]
        if not mine:
            return
        queries = [str(requests[i]["query"])[:300] for i in mine]
        vectors = self.encoder.text(queries)
        by_word = list(self.pool.map(self.words.search, queries))
        for i, vector, hits in zip(mine, vectors, by_word):
            hidden = pending[requests[i]["photo"]].hidden
            hits = [q for q in hits if q in self.position]
            meaning = (self.view_vectors @ vector.half()).float()
            low = _year(requests[i].get("from"), 0)
            high = _year(requests[i].get("to"), 9999)
            if low or high < 9999:
                first, last = self.years[:, 0], self.years[:, 1].clamp(min=1)
                meaning = meaning.masked_fill(~((first > 0) & (first <= high) & (last >= low)), -1)
                hits = [q for q in hits if self._dated(q, low, high)]
            chosen = self.pick(hits, hidden, 5)
            events = self.collection.events(chosen)
            others = [q for q in self.best(meaning) if self.photos[q].event not in events]
            chosen += self.pick(others, hidden, 8 - len(chosen))
            names = (self.name_vectors @ vector.half()).float().masked_fill(~self.searchable, -1)
            like = names.topk(min(6, len(names))).indices.tolist()
            results[i] = dict(photos=[self.card(q) for q in chosen],
                              entries=self.collection.names(like))

    def _dated(self, photo_id: int, low: int, high: int) -> bool:
        first, last = self.photos[photo_id].years
        return bool(first) and first <= high and max(last, first) >= low

    # ---- similar -------------------------------------------------------------------------------
    def _similar(self, requests, pending, results) -> None:
        mine = [i for i, r in enumerate(requests) if results[i] is None and r["action"] == "similar"]
        parts = [i for i in mine if str(requests[i].get("part") or "").strip()]
        seen_parts = self._crop(requests, parts, results) if parts else {}
        for i in mine:
            if results[i] is not None:
                continue
            photo = pending[requests[i]["photo"]]
            vector, likeness, box = seen_parts.get(i) or (photo.vector, photo.likeness, None)
            likeness = likeness.float()
            score = likeness
            query = str(requests[i].get("query") or "").strip()
            if query:
                words = self.view_vectors @ self.encoder.text([query[:300]])[0].half()
                score = _standard(likeness) + _standard(words.float())
            chosen = self.pick(self.best(score), photo.hidden, 8)
            results[i] = dict(photos=[self.card(q) for q in chosen],
                              fit=self.fits(likeness, vector, photo.hidden_rows))
            if box:
                results[i]["box"] = box

    def _crop(self, requests, mine, results) -> dict:
        """Cuts the named parts out; a part that is not there gives an error."""
        if self.detector is None:
            for i in mine:
                results[i] = dict(error="looking for parts is switched off in this archive")
            return {}
        images = list(self.pool.map(lambda i: self._square(requests[i]["photo"]), mine))
        parts = [str(requests[i]["part"])[:60] for i in mine]
        crops = []
        for i, image, part, (box, sure) in zip(mine, images, parts, self.detector(images, parts)):
            if sure < 0.1:
                results[i] = dict(error=f"no '{part}' found in the photo")
                continue
            x, y, width, height = box
            corners = (x - width / 2, y - height / 2, x + width / 2, y + height / 2)
            x1, y1, x2, y2 = (min(1000, max(0, c)) * 0.378 for c in corners)
            x1, y1 = int(min(x1, 340)), int(min(y1, 340))
            crop = image[y1:max(int(y2), y1 + 32), x1:max(int(x2), x1 + 32)]
            crops.append((i, crop, [round(c / 0.378) for c in (x1, y1, x2, y2)]))
        if not crops:
            return {}
        vectors = self.encoder.images([crop for _, crop, _ in crops])
        return {i: (v, self.view_vectors @ v.half(), box)
                for (i, _, box), v in zip(crops, vectors)}

    # ---- the other tools -----------------------------------------------------------------------
    def _read_text(self, request, pending) -> dict:
        lines = self.collection.text_in_photo.get(request["photo"], [])
        text = " | ".join(line for line, sure in lines if sure > 60)[:600]
        return dict(say="Text in the photo: " + (text or "none found"))

    def _resolve(self, request, pending) -> dict:
        return dict(id=self.entry(request.get("entry")), say="")

    def _open(self, request, pending) -> dict:
        entry = self.entry(request.get("entry"))
        if entry is None:
            return dict(error="no entry has exactly this name. Similar names: "
                              + ", ".join(self.similar_names(request.get("entry"))))
        photos = [q for q in self.photos_of(entry) if q not in pending.hidden]
        company = collections.Counter(
            e for q in photos[:3000] for e in self.photos[q].entries if e != entry)
        years = sorted(self.photos[q].years[0] for q in photos if self.photos[q].years[0])
        facts = collections.defaultdict(list)
        for relation, other in self.collection.facts.get(entry, ()):
            facts[relation].append(self.entries[other])

        def most_seen(kind):
            return [f"{self.entries[e]} ({n})" for e, n in company.most_common(60)
                    if kind in self.collection.kinds.get(e, ())][:6]

        seen = {"with": most_seen("person"), "places": most_seen("place"),
                "themes": most_seen("theme"), "years": []}
        if years:
            quarter, three = years[len(years) // 4], years[3 * len(years) // 4]
            seen["years"] = [f"{years[0]}-{years[-1]}, mostly {quarter}-{three}"]
        if photos:  # the ones most like the pending photo first
            rows = torch.tensor([self.position[q] for q in photos[:20000]], device=self.device)
            order = pending.likeness[rows].float().sort(descending=True).indices[:40].tolist()
            photos = [photos[j] for j in order]
        return dict(
            entry=self.entries[entry],
            facts={r: names[:FACTS_PER_KIND] for r, names in list(facts.items())[:FACT_KINDS]},
            seen={k: v for k, v in seen.items() if v},
            n_photos=int(self.photo_count[entry]),
            nearby=self.nearby(entry),
            photos=[self.card(q) for q in self.pick(photos, pending.hidden, 4)],
        )

    def _find(self, request, pending) -> dict | None:
        if not (request.get("entry") and request.get("other")):
            return None
        a, b = self.entry(request["entry"]), self.entry(request["other"])
        if a is None or b is None:
            missing = request["entry"] if a is None else request["other"]
            return dict(error=f"no entry called '{str(missing)[:80]}'. Similar names: "
                              + ", ".join(self.similar_names(missing)))
        both = np.intersect1d(self._columns(a).numpy(), self._columns(b).numpy()).tolist()
        photos = {self.in_view[i] for i in both} - pending.hidden
        company = collections.Counter(
            e for q in list(photos)[:3000] for e in self.photos[q].entries if e not in (a, b))
        say = "No photo has both."
        if photos:
            others = ", ".join(f"{self.entries[e]} ({n})" for e, n in company.most_common(8))
            say = f"{len(photos)} photos have both. Also in them: {others}."
        chain = self.chain(a, b)
        if chain:
            say += " Facts: " + "; ".join(chain) + "."
        ranked = list(photos)
        if len(photos) < 400:
            ranked = sorted(photos, key=lambda q: -float(pending.likeness[self.position[q]]))[:60]
        return dict(say=say, photos=[self.card(q) for q in self.pick(ranked, pending.hidden, 4)])

    def _compare(self, request, pending) -> dict | None:
        names = request.get("entries")
        if not isinstance(names, list) or not names:
            return None
        lines = []
        for name in list(dict.fromkeys(str(n) for n in names))[:6]:
            entry = self.entry(name)
            if entry is None:
                lines.append((-9, f"- {name[:80]}: no such entry"))
                continue
            rows = [self.position[q] for q in self.photos_of(entry) if q not in pending.hidden]
            photo = None
            if rows:
                rows = torch.tensor(rows[:20000], device=self.device)
                photo = float(pending.likeness[rows].max())
            like_name = float(self.name_vectors[entry].float() @ pending.vector)
            shown = "no photos" if photo is None else round(100 * photo)
            facts = ", ".join(f"{relation} {self.entries[other]}" for relation, other
                              in self.collection.facts.get(entry, ())[:4])
            lines.append((like_name + 0.3 * (photo or 0),
                          f"- {self.entries[entry]}: likeness to its photos {shown}, "
                          f"to its name {round(100 * like_name)}; {facts}"))
        lines.sort(key=lambda line: -line[0])
        return dict(say="Candidates, most like the photo first:\n"
                        + "\n".join(text for _, text in lines))


def _standard(x: torch.Tensor) -> torch.Tensor:
    return (x - x.mean()) / x.std()


def _year(value, default: int) -> int:
    """The year a player wrote, whatever its form."""
    return int(re.sub(r"\D", "", str(value))[:4] or default) if value else default
