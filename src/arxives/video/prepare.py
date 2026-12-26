"""From a recording to the data of a film: asks the archive for every screen again.

    arxives-film-data --paths configs/paths.yaml --recordings recordings.json \\
        --pick 12:3 --title "From here to there" --out film_data/

``--pick RECORDING:ATTEMPT``.  Every screen is compared with the text that the model really read;
if one differs, for example because the archive has changed, nothing is written.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from arxives.config import Paths
from arxives.play.actions import describe, to_request
from arxives.play.loop import MAX_RESULT
from arxives.play.prompts import REPEATED
from arxives.programs.graph import Programs
from arxives.textnorm import normalise
from arxives.video.record import possible_steps

COUNTER = re.compile(r"\n?\((\d+ actions left|Last action.*)\)$", re.S)


class Different(RuntimeError):
    """The archive no longer says what the model read."""


def bare(text: str) -> str:
    """Without the count of actions and without differences in white space."""
    return re.sub(r"\s+", "", COUNTER.sub("", text.strip()))


class FilmData:
    """Writes ``NAME.json`` and small copies of the photos, numbered in order of appearance."""

    def __init__(self, archive, programs: Programs, read_photo, folder: str | Path):
        self.archive, self.programs, self.read_photo = archive, programs, read_photo
        self.collection, self.folder = programs.collection, Path(folder)
        self.names: dict[tuple[int, int], str] = {}
        (self.folder / "photos").mkdir(parents=True, exist_ok=True)

    def picture(self, photo_id: int, side: int = 420) -> str:
        key = (photo_id, side)
        if key not in self.names:
            name = f"photos/{len(self.names):03d}.jpg"
            image = self.read_photo(photo_id).convert("RGB")
            image.thumbnail((side, side))
            image.info.clear()
            image.save(self.folder / name, quality=90)
            self.names[key] = name
        return self.names[key]

    def make(self, recording: dict, attempt: int, title: str, note: str = "") -> dict:
        """The data of one film.  Raises :class:`Different` when a screen has changed."""
        played = recording["tries"][attempt]
        steps = [self._screen(recording["photo"], turn) for turn in played["steps"]]
        walk, idle = self._walk(recording["walk"])
        return dict(
            title=title, note=note, made_by=recording["made_by"], record=recording["record"],
            photo=self.picture(recording["photo"], 900), first=recording["first"], walk=walk,
            idle=idle, nodes=self._nodes(recording["photo"], walk),
            question=recording["question"], path=recording["path"], truth=recording["truth"],
            route=self._route(recording, played), steps=steps, answer=played["answer"],
            right=played["right"], solved=sum(t["right"] for t in recording["tries"]),
            attempts=len(recording["tries"]), photos=sum(
                p.split == "train" for p in self.collection.photos.values()),
            entries=len(self.collection.entries),
        )

    # ---- the navigator's screens ---------------------------------------------------------------
    def _screen(self, photo_id: int, turn: dict) -> dict:
        action, reply = turn["action"], turn["reply"]
        if action is None:
            return dict(action=None, note="Not understood", say=COUNTER.sub("", reply))
        if action["action"] == "answer":
            return dict(action=action)
        if reply.startswith(REPEATED):
            return dict(action=action, note="Already done", say=REPEATED)
        result = self.archive([to_request(action, photo_id)])[0]
        now, then = bare(describe(result)[:MAX_RESULT]), bare(reply)
        if now != then:
            raise Different(f"{action}\nnow:  {now[:300]}\nthen: {then[:300]}")
        photos = [dict(card, src=self.picture(card["photo"])) for card in result.get("photos", ())]
        for card in photos:
            del card["photo"]
        return dict(action=action, result=dict(result, photos=photos))

    # ---- the proposer's walk -------------------------------------------------------------------
    def _walk(self, turns: list[dict]) -> tuple[list[dict], str]:
        """The turns to show, and a remark when the last ones changed nothing."""
        out = []
        for turn in turns:
            reply, path = turn["reply"], turn["path"]
            question = self.programs.ask(path[0], path[1:]) if path[1:] else ""
            out.append(dict(action=turn["action"], path=path, question=question, menu=possible_steps(reply),
                            at=turn["at"][-1] if turn["at"] else [],
                            error=reply.split("\n")[0] if reply.startswith("Error") else None))
        tail, before = 0, []
        for turn in out:
            finish = (turn["action"] or {}).get("action") == "finish"
            tail = 0 if turn["path"] != before or finish else tail + 1
            before = turn["path"]
        if tail:
            return out[:-tail], "Its last tries are not valid. Its turns are over: the path stands."
        return out, ""

    def _nodes(self, photo_id: int, walk: list[dict]) -> dict[str, str | None]:
        """A photo for every entry on the way, if there is one."""
        out, used = {}, set()
        for turn in walk:
            for name in turn["at"][:1]:
                if name in out:
                    continue
                page = self.archive([dict(photo=photo_id, action="open", entry=name)])[0]
                known = [card["photo"] for card in page.get("photos", ())]
                fresh = [q for q in known if q not in used] or known
                out[name] = self.picture(fresh[0]) if fresh else None
                used.update(fresh[:1])
        return out

    def _route(self, recording: dict, played: dict) -> list[str]:
        """One way that really leads from the photo to the answer."""
        collection, levels = self.collection, recording["walk"][-1]["at"]
        reached = next((name for name in recording["truth"] if played["right"] and (
            normalise(name) == normalise(str(played["answer"]))
            or collection.exact(name) == played["entry"])), recording["truth"][0])
        route = [reached]
        for level, step in zip(levels[-2::-1], recording["path"][:0:-1]):
            goal = collection.exact(route[0])
            route.insert(0, next((name for name in level
                                  if goal in self.programs.go(collection.exact(name), step)),
                                 level[0]))
        return route


def main() -> None:
    from arxives.archive.client import ArchiveClient
    from arxives.data.collection import Collection
    from arxives.data.photos import PhotoReader

    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--paths", required=True)
    parser.add_argument("--recordings", required=True)
    parser.add_argument("--pick", required=True, metavar="RECORDING:ATTEMPT")
    parser.add_argument("--title", required=True)
    parser.add_argument("--note", default="", help="a remark for the last picture")
    parser.add_argument("--name", default="film")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    paths = Paths.load(args.paths)
    collection = Collection.load(paths.collection)
    number, attempt = args.pick.split(":")
    known = {r["id"]: r for r in json.loads(Path(args.recordings).read_text(encoding="utf-8"))}
    maker = FilmData(ArchiveClient(paths.archive_urls), Programs(collection),
                     PhotoReader(collection, paths.images), args.out)
    data = maker.make(known[number], int(attempt), args.title, args.note)
    target = Path(args.out) / f"{args.name}.json"
    target.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    print("every screen is as recorded ->", target)


if __name__ == "__main__":
    main()
