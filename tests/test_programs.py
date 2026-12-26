import random
import re
from types import SimpleNamespace

import pytest

from arxives.config import Walk
from arxives.programs.graph import Programs
from arxives.programs.sense import makes_sense
from arxives.programs.walker import Walker


@pytest.fixture(scope="module")
def programs(toy):
    return Programs(toy.collection)


def draw_many(programs, n=60):
    rng, out = random.Random(0), []
    photos = list(programs.collection.photos)
    while len(out) < n:
        q = rng.choice(photos)
        program = programs.draw(q, rng.choice((1, 2, 3)), rng)
        if program:
            out.append((q, program))
    return out


def test_drawn_programs_have_their_answers(programs):
    for q, program in draw_many(programs):
        entries, trail = programs.run(q, program["start"], program["steps"])
        assert programs.collection.names(entries) == program["truth"]
        assert 1 <= len(program["truth"]) <= 3 and len(trail) == len(program["steps"]) + 1
        walked = [e for step in trail for e in step]
        assert len(walked) == len(set(walked))  # never back to where it has been


def test_the_question_in_words(programs):
    assert programs.ask("person", ["cast of", "director"]) == (
        "Find the director of a film starring the person in this photo.")


def test_hidden_links_are_not_fair(programs):
    collection = programs.collection
    q = next(q for q, p in collection.photos.items() if p.people)
    person = collection.photos[q].people[0]
    before = collection.facts.get(person, [])
    others = [e for e in range(len(collection.entries)) if e not in collection.photos[q].people]
    try:  # twelve other kinds of facts come first: the page has no room for the spouse
        collection.facts[person] = [(f"fact {i}", others[i]) for i in range(12)]
        collection.facts[person].append(("spouse", others[20]))
        assert programs.run(q, "person", ["spouse"])
        assert others[20] not in programs.shown(person).get("spouse", ())
        photo = collection.photos[q]
        alone, photo.people = photo.people, [person]
        assert not programs.fair(q, "person", ["spouse"])
        photo.people = alone
    finally:
        collection.facts[person] = before


def test_sense(programs):
    for q, program in draw_many(programs):
        if makes_sense(programs, q, program):
            assert len(set(program["steps"])) == len(program["steps"])
            assert programs.fair(q, program["start"], program["steps"])


@pytest.mark.parametrize("options", [
    Walk(), Walk(False, False, False, False), Walk(look_ahead=False, spread_directions=False)])
def test_a_random_walker_ends_with_a_puzzle(programs, options):
    rng = random.Random(0)
    walker, ended = Walker(programs, options, rng), 0
    photos = [q for q, p in programs.collection.photos.items() if p.people][:40]
    for i, q in enumerate(photos):
        task = dict(photo=q, cap=3, walk=i % 4)
        episode = SimpleNamespace(task=task, path=[], outcome=None, invalid=0)
        text = walker.brief(q, 3)
        for turn in range(8):
            steps = (re.findall(r"([a-z][a-z ]*?) \(\d+\)", text)
                     or re.findall(r"(\w+) in this photo", text))
            if steps and len(episode.path) < 3:
                action = dict(action="take", step=rng.choice(steps))
            else:
                action = dict(action="undo" if "only undo" in text else "finish")
            text = walker.act(episode, action, turn == 7)
            if episode.outcome:
                break
        if episode.outcome:
            ended += 1
            puzzle = episode.outcome
            assert 1 <= len(puzzle["steps"]) <= 3 and 1 <= len(puzzle["truth"]) <= 3
            if options.require_shown_links:
                assert programs.fair(q, puzzle["start"], puzzle["steps"])
    assert ended >= (30 if options.look_ahead else 10)


def test_wrong_steps_are_explained(programs):
    q = next(q for q, p in programs.collection.photos.items() if p.people)
    walker = Walker(programs, Walk(), random.Random(0))
    episode = SimpleNamespace(task=dict(photo=q, cap=2, walk=0), path=[], outcome=None, invalid=0)
    assert "not possible" in walker.act(episode, dict(action="take", step="fly"), False)
    assert "no valid action" in walker.act(episode, None, False)
    assert "only finish after" in walker.act(episode, dict(action="finish"), False)
    assert episode.invalid == 3 and episode.outcome is None
