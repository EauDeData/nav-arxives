import numpy as np
import pytest

from arxives.bench import build, guard, score
from arxives.clip.baseline import ClipBaseline
from arxives.programs.graph import Programs

SMALL = dict(single=dict(practice=(12, 3), val=(12, 0), test=(12, 7)),
             steps=dict(practice=(8, 1), val=(8, 2), test=(8, 3)))


@pytest.fixture(scope="module")
def questions(toy):
    return build.build(toy.collection, **SMALL)


def test_the_test_split_is_sealed(tmp_path, monkeypatch):
    monkeypatch.delenv(guard.PERMISSION, raising=False)
    with pytest.raises(guard.Sealed):
        guard.load_questions(tmp_path, "single", "test")
    monkeypatch.setenv(guard.PERMISSION, "yes")
    (tmp_path / "single_test.json").write_text("[]")
    assert guard.load_questions(tmp_path, "single", "test") == []


def test_questions_are_fair(toy, questions):
    build.check_events(toy.collection, questions)
    programs = Programs(toy.collection)
    for (track, split), rows in questions.items():
        assert rows, (track, split)
        events = [toy.collection.photos[x["photo"]].event for x in rows]
        assert len(events) == len(set(events))
        assert len({x["id"] for x in rows}) == len(rows)
        for x in rows:
            assert score.is_right(toy.collection, x, x["truth"][0])
            if track == "steps":
                assert programs.fair(x["photo"], x["start"], x["steps"])


def test_building_twice_gives_the_same(toy, questions):
    assert build.build(toy.collection, **SMALL) == questions


def test_shared_events_are_refused(toy, questions):
    broken = {("single", "val"): questions["single", "practice"]}
    with pytest.raises(ValueError, match="archive shows"):
        build.check_events(toy.collection, broken)


def test_scores(toy, questions):
    rows = questions["single", "val"]
    truth = [dict(id=x["id"], answer=x["truth"][0]) for x in rows]
    perfect = score.score(toy.collection, rows, truth)
    half = score.score(toy.collection, rows, truth[::2])
    assert perfect["percent"] == 100 and perfect["interval"] == (100, 100)
    assert half["unanswered"] == len(rows) // 2
    both = score.compare(perfect, half)
    assert both["only_second"] == 0 and both["only_first"] == half["unanswered"]
    assert both["interval"][0] < both["points"] < both["interval"][1]
    with pytest.raises(ValueError, match="not in this file"):
        score.score(toy.collection, rows, [dict(id="other", answer="x")])


def test_intervals_draw_whole_groups():
    values = np.tile([0.0, 1.0], 50)
    alone = score.interval(values, list(range(100)))
    paired = score.interval(values, [i // 2 for i in range(100)])
    assert alone[0] < 45 and alone[1] > 55
    assert paired == (50, 50)


def test_clip_baseline_runs(toy, questions):
    clip = ClipBaseline(toy.collection, toy.vectors, "cpu")
    rows = questions["single", "practice"]
    settings = clip.choose(rows)
    assert all(clip.single(x, settings) for x in rows)
    programs = Programs(toy.collection)
    for x in questions["steps", "practice"]:
        assert len(clip.steps(x, programs)) == 2
    assert clip.single(dict(photo=-1, kind="year")) is None
