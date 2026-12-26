import json
import random

import pytest
from helpers import RandomEngine

from arxives.play.loop import Player
from arxives.programs.graph import Programs
from arxives.video.prepare import Different, FilmData
from arxives.video.record import record


@pytest.fixture(scope="module")
def recordings(toy):
    engine, programs = RandomEngine(3), Programs(toy.collection)
    photos = [q for q, p in toy.collection.photos.items() if p.people and p.split == "train"][:6]
    player = Player(toy.archive.step, toy.reader)
    return record(player, programs, engine.sampler(), engine.sampler(), photos,
                  random.Random(0), "Played by chance on an invented archive")


def test_recordings(recordings):
    assert recordings
    json.loads(json.dumps(recordings))
    for r in recordings:
        assert len(r["tries"]) == 8 and r["walk"][-1]["path"] == r["path"]
        assert set(r["walk"][-1]["at"][-1]) == set(r["truth"])


def test_every_screen_is_checked(toy, recordings, tmp_path):
    maker = FilmData(toy.archive.step, Programs(toy.collection), toy.reader, tmp_path)
    for r in recordings[:4]:
        data = maker.make(r, 2, "A test")
        assert len(data["route"]) == len(r["path"]) and data["route"][-1] in data["truth"]
        text = json.dumps(data)
        assert '"photo": "photos/' in text and ".png" not in text
        assert all((tmp_path / name).exists() for name in maker.names.values())
    broken = json.loads(json.dumps(recordings[0]))
    for turn in broken["tries"][2]["steps"]:
        turn["reply"] = turn["reply"].replace("a", "e")
    broken["tries"][2]["steps"].insert(0, dict(say="", reply="Page: something else",
                                               action=dict(action="open", entry="Tolvic")))
    with pytest.raises(Different):
        maker.make(broken, 2, "A test")
