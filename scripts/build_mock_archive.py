"""Builds ``mock_archive/`` from Wikidata and Wikimedia Commons alone.

    python scripts/build_mock_archive.py              download photos, facts and licences
    python scripts/build_mock_archive.py --embed      then compute the vectors (small CLIP, CPU)

``selection.json`` holds the choice, made by hand: Wikidata ids, Commons titles, and our own short
descriptions.  Nothing else goes in, so nothing of any other collection can.  Photos are only
taken when their Commons page says public domain or CC0.
"""

from __future__ import annotations

import argparse
import html
import io
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image, ImageOps

FOLDER = Path(__file__).resolve().parents[1] / "mock_archive"
AGENT = {"User-Agent": "mock-archive-builder/1.0"}
FREE = re.compile(r"(public domain|cc0\b)", re.I)
SIDE = 640
#: Wikidata property -> (relation, name of the way back); None = "<relation> of"
RELATIONS = {
    "P26": ("spouse", "spouse"), "P22": ("father", "child"), "P25": ("mother", "child"),
    "P3373": ("sibling", "sibling"), "P19": ("born in", None), "P20": ("died in", None),
    "P69": ("educated at", None), "P166": ("award", None), "P102": ("party", None),
    "P39": ("position held", None), "P1066": ("student of", None),
    "P184": ("student of", None), "P607": ("conflict", None), "P108": ("employer", None),
    "P112": ("founded by", None), "P737": ("influenced by", None), "P131": ("is in", "contains"),
    "P119": ("buried in", None), "P551": ("lived in", None), "P136": ("genre", None),
    "P264": ("record label", None), "P1344": ("participant of", "participant"),
}
#: properties that say the same from the other side
TURNED = {"P40": "P22", "P802": "P1066", "P185": "P184"}
CLIP = ("ViT-B-32", "laion2b_s34b_b79k")


def fetch(url: str) -> bytes:
    """Gently: one request at a time, longer and longer pauses when the server is busy."""
    for attempt in range(8):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=AGENT),
                                        timeout=60) as answer:
                data = answer.read()
            time.sleep(1.5)
            return data
        except (urllib.error.URLError, TimeoutError) as error:
            print("waiting:", error, flush=True)
            time.sleep(10 * (attempt + 1))
    raise SystemExit("the server does not answer")


def ask(host: str, **parameters) -> dict:
    query = urllib.parse.urlencode(dict(parameters, format="json", formatversion=2))
    return json.loads(fetch(f"https://{host}/w/api.php?{query}"))


def plain(value) -> str:
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", str(value or "")))).strip()


def facts(entries: list[dict]) -> tuple[list[dict], list[dict]]:
    """-> facts between the chosen entries, and the entries with their positions on the map."""
    names = {e["wikidata"]: e["name"] for e in entries}
    rows, seen, places = [], set(), []

    def add(a, prop, b):
        if a not in names or b not in names or a == b:
            return
        relation, back = RELATIONS[prop]
        if (a, relation, b) in seen or (relation == back and (b, relation, a) in seen):
            return
        seen.add((a, relation, b))
        rows.append(dict(a=names[a], relation=relation, b=names[b], inverse=back))

    ids, found = list(names), {}
    for i in range(0, len(ids), 40):
        found.update(ask("www.wikidata.org", action="wbgetentities", props="claims",
                         ids="|".join(ids[i:i + 40]))["entities"])
    male = {q for q in ids if any(
        c["mainsnak"].get("datavalue", {}).get("value", {}).get("id") == "Q6581097"
        for c in found[q]["claims"].get("P21", ()))}
    for prop in [*RELATIONS, *TURNED]:  # by kind, so that pages read well
        for q in ids:
            for claim in found[q]["claims"].get(prop, ()):
                value = claim["mainsnak"].get("datavalue", {}).get("value")
                if claim["rank"] == "deprecated" or not isinstance(value, dict):
                    continue
                other = value.get("id")
                if prop == "P40":
                    add(other, "P22" if q in male else "P25", q)
                elif prop in TURNED:
                    add(other, TURNED[prop], q)
                else:
                    add(q, prop, other)
    for e in entries:
        row = dict(name=e["name"], kinds=[e["kind"]])
        for claim in found[e["wikidata"]]["claims"].get("P625", ())[:1]:
            value = claim["mainsnak"].get("datavalue", {}).get("value")
            if value and e["kind"] == "place":
                row.update(lat=round(value["latitude"], 4), lon=round(value["longitude"], 4))
        places.append(row)
    return rows, places


def thumbnail(info: dict) -> str:
    """A ready-made size: Commons does not like programs that take the original files."""
    size = max([w for w in (250, 330, 500, 960) if w < info["width"]], default=250)
    if "/thumb/" in info["thumburl"]:
        return re.sub(r"/\d+px-", f"/{size}px-", info["thumburl"])
    head, tail = info["url"].split("?")[0].split("/commons/", 1)
    return f"{head}/commons/thumb/{tail}/{size}px-{tail.rsplit('/', 1)[-1]}"


def licences(titles: list[str]) -> dict[str, dict]:
    out = {}
    for i in range(0, len(titles), 20):
        answer = ask("commons.wikimedia.org", action="query", titles="|".join(titles[i:i + 20]),
                     prop="imageinfo", iiprop="url|size|extmetadata", iiurlwidth=960)
        for page in answer["query"]["pages"]:
            info = page["imageinfo"][0]
            data = {k: plain(v["value"]) for k, v in info["extmetadata"].items()}
            out[page["title"]] = dict(
                licence=data.get("LicenseShortName", ""), link=data.get("LicenseUrl", ""),
                author=data.get("Artist", "")[:160] or "not stated",
                page=info["descriptionurl"], download=thumbnail(info))
    return out


def write_lines(name: str, rows: list[dict]) -> None:
    text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    (FOLDER / name).write_text(text, encoding="utf-8")


def build() -> None:
    from arxives.data.build import build as build_collection
    from arxives.programs.graph import Programs

    chosen = json.loads((FOLDER / "selection.json").read_text(encoding="utf-8"))
    known = licences([p["commons"] for p in chosen["photos"]])
    credits, rows, demo = [], [], []
    (FOLDER / "images").mkdir(exist_ok=True)
    for p in chosen["photos"]:
        info, file = known[p["commons"]], f"{p['id']:03d}.jpg"
        if not FREE.match(info["licence"]):
            raise SystemExit(f"{p['commons']}: licence {info['licence']!r} is not free enough")
        target = FOLDER / "images" / file
        if not target.exists():
            image = Image.open(io.BytesIO(fetch(info["download"])))
            image = ImageOps.exif_transpose(image).convert("RGB")
            image.thumbnail((SIDE, SIDE))
            image.info.clear()
            image.save(target, quality=82, optimize=True)
        credits.append((file, p, info))
        years = [p["year"]] * 2 if p["year"] else None
        rows.append(dict(id=p["id"], file=file, description=p["description"], years=years,
                         people=p["people"], places=p["places"], articles=p["articles"],
                         split="val" if "demo" in p else "train", source="commons"))
    write_lines("photos.jsonl", rows)
    links, entries = facts(chosen["entries"])
    write_lines("facts.jsonl", links)
    write_lines("entries.jsonl", entries)
    write_credits(credits)
    collection = build_collection(FOLDER)
    programs = Programs(collection)
    for p in chosen["photos"]:
        if "demo" in p:
            start, steps = p["demo"]["start"], p["demo"]["steps"]
            if steps:
                question = programs.ask(start, steps)
                truth = collection.names(programs.run(p["id"], start, steps)[0])
            else:
                question, truth = "Who is a person in this photo?", p["people"]
            demo.append(dict(photo=p["id"], question=question, start=start, steps=steps,
                             truth=truth))
            print(question, truth)
    write_lines("demo_answers.jsonl", demo)
    shown = [dict(photo=d["photo"], question=d["question"]) for d in demo]
    (FOLDER / "demo.json").write_text(json.dumps(shown, indent=1, ensure_ascii=False) + "\n",
                                      encoding="utf-8")
    print(len(rows), "photos,", len(entries), "entries,", len(links), "facts")


def write_credits(credits) -> None:
    lines = ["# Sources of the mock archive", "",
             "Facts: [Wikidata](https://www.wikidata.org), CC0. The descriptions were written for "
             "this repository.", "",
             "Photos: Wikimedia Commons. Every photo was resized to at most 640 pixels. The "
             "licence is what its Commons page said when it was downloaded; the public-domain "
             "reasons on those pages are often about the United States, so check them for your "
             "country. Persons shown may have personality rights.", "",
             "| file | title | author | licence |", "|---|---|---|---|"]
    for file, p, info in credits:
        title = p["commons"].removeprefix("File:").replace("|", "/")
        page = info["page"].replace("(", "%28").replace(")", "%29")
        licence = f"[{info['licence']}]({info['link']})" if info["link"] else info["licence"]
        lines.append(f"| {file} | [{title}]({page}) | {info['author'].replace('|', '/')} | "
                     f"{licence} |")
    (FOLDER / "ATTRIBUTION.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def embed() -> None:
    import torch

    from arxives.archive.vectors import Vectors
    from arxives.clip.embed import embed_names, embed_photos
    from arxives.clip.model import ClipEncoder
    from arxives.data.build import build as build_collection
    from arxives.data.photos import PhotoReader

    collection = build_collection(FOLDER)
    collection.save(FOLDER / "archive.pkl")
    encoder = ClipEncoder("cpu", None, *CLIP)
    ids = sorted(collection.photos)
    with ThreadPoolExecutor(4) as pool:
        photos = torch.from_numpy(embed_photos(
            encoder, PhotoReader(collection, FOLDER / "images").square, ids, pool))
    names = embed_names(encoder, collection.entries)
    Vectors(torch.tensor(ids), photos, names).save(FOLDER / "vectors.pt")
    print(tuple(photos.shape), tuple(names.shape), "vectors of", *CLIP)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--embed", action="store_true")
    embed() if parser.parse_args().embed else build()


if __name__ == "__main__":
    main()
