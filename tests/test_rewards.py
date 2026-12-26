import math

import pytest

from arxives.play.loop import Episode
from arxives.rl import credit, rewards


def episode(actions, **values):
    task = dict(dict(photo=0, kind="person", truth=["A B"]), **values.pop("task", {}))
    return Episode(task, [], actions=actions, **values)


ANSWER = dict(action="answer", entry="A B")


def test_a_right_answer():
    e = episode([dict(action="similar"), ANSWER], outcome="A B", entry=1, came_up=0)
    assert rewards.navigator_rewards(e, True) == pytest.approx([0.19, 0.99])


def test_useless_actions_and_no_answer():
    e = episode([None, dict(action="similar"), dict(action="similar")], repeated_turns=[2])
    assert rewards.navigator_rewards(e, False) == pytest.approx([-0.11, -0.01, -0.31])


def test_unknown_name_and_near_year():
    e = episode([ANSWER], outcome="nobody")
    assert rewards.navigator_rewards(e, False) == pytest.approx([-0.06])
    e = episode([ANSWER], outcome="1955")
    e.task.update(kind="year", truth=["1950"])
    assert rewards.navigator_rewards(e, False) == pytest.approx([-0.01 + 0.15])


def test_pages_on_the_way_are_paid_once():
    task = dict(trail=[["Ana Bru"], ["Salt", "Nine"]])
    visit = [dict(action="open", entry=n) for n in ("ana bru", "Ana Bru", "Nine", "Salt")]
    e = episode([*visit, ANSWER], outcome="x", entry=3, task=task)
    assert rewards.navigator_rewards(e, False) == pytest.approx([0.14, -0.01, 0.14, -0.01, -0.01])


def test_puzzle_pay():
    best = rewards.puzzle_pay(0.5, 0, 0, 3)
    assert best == pytest.approx(1.05)
    assert rewards.puzzle_pay(0.5, 0, 0, 3, copies=2) == pytest.approx(best / 2)
    assert rewards.puzzle_pay(0.5, 0, 0, 1) == pytest.approx(0.4)
    assert rewards.puzzle_pay(0.5, 1, 0, 2) == pytest.approx(0.05)
    assert rewards.puzzle_pay(1, 0, 0, 2) == rewards.puzzle_pay(0, 0, 0, 2)


def test_memory():
    memory, puzzle = rewards.PuzzleMemory(), dict(steps=["spouse"], truth=["A"])
    assert memory.similarity(puzzle) == 0
    for _ in range(8):
        memory.add(puzzle)
    assert memory.similarity(puzzle) == 1


def test_written_questions():
    verdict = rewards.question_verdict
    assert verdict("Tolvic", "Where?") == "no question"
    assert verdict("Port Almar", "What lies near Almar and the sea?") == "gives the answer away"
    assert verdict("Port Almar", "Which harbour town is this?") == "ok"


def test_credit_per_turn():
    paid = [[0, 1], [0, 0], [0, 0], [0.0]]
    advantage = credit.turn_advantages(paid, 4)
    assert advantage[0] == pytest.approx([0.75, 2 / 3])
    assert advantage[1] == pytest.approx([-0.25, -1 / 3])
    assert credit.turn_advantages([[0.1], [0.0], [0.05]], 3) == [[0], [0], [0]]


def test_only_written_tokens_get_credit():
    assert credit.per_token([1, 2], [0, 1, 1, 0, 1, 0]) == [0, 1, 1, 0, 2, 0]
    assert credit.per_token([1.0], [1, 0, 1], scale=2) == [0.5, 0, 0.5]


def test_entropy_controls():
    constant = credit.EntropyBonus(0.01, "constant")
    constant.observe(4)
    assert constant.current() == 0.01
    brake = credit.EntropyBonus(0.01, "brake")
    assert brake.current() == pytest.approx(0.01)
    brake.observe(0.275)
    assert brake.current() == pytest.approx(0.005)
    brake.observe(1)
    assert brake.current() == 0
    thermostat = credit.EntropyBonus(0.01, "thermostat")
    thermostat.observe(0.2)
    assert math.isclose(thermostat.current(), 0, abs_tol=1e-9)
    for _ in range(20):
        thermostat.observe(9)
    assert thermostat.current() == pytest.approx(-0.03)
