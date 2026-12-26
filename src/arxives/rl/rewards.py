"""What the navigator and the proposer are paid for."""

from __future__ import annotations

import collections

from arxives.data.collection import YEAR
from arxives.play.loop import Episode
from arxives.textnorm import entry_key, normalise

# ---- navigator ---------------------------------------------------------------------------------
RIGHT = 1.0
ANSWER_CAME_UP = 0.2  # once, when the answer first shows up in a result
ON_THE_WAY = 0.15  # once per step of a puzzle, for reaching the page of an entry on its path
ACTION = -0.01
USELESS = -0.1  # an action that was invalid or repeated
UNKNOWN_NAME = -0.05  # the answer is not an entry of the archive
NO_ANSWER = -0.2
NEAR_YEAR = 0.3  # shrinks to nothing at ten years


def navigator_rewards(episode: Episode, right: bool) -> list[float]:
    """The reward of every turn."""
    task, rewards = episode.task, []
    ahead = [set(map(normalise, names)) for names in task.get("trail", [])]
    for turn, action in enumerate(episode.actions):
        reward = ACTION
        if action is None or turn in episode.repeated_turns:
            reward += USELESS
        if episode.came_up == turn:
            reward += ANSWER_CAME_UP
        name = action and action["action"]
        if ahead and name in ("open", "find"):
            opened = {entry_key(str(action.get(k) or "")) for k in ("entry", "other")}
            reached = [names for names in ahead if names & opened]
            if reached:
                reward += ON_THE_WAY
                ahead = [names for names in ahead if names != reached[0]]
        if name == "answer":
            if right:
                reward += RIGHT
            elif episode.entry is None and task["kind"] not in ("year", "gap"):
                reward += UNKNOWN_NAME
            if not right and task["kind"] == "year":
                guess = YEAR.findall(str(episode.outcome))
                if guess:
                    away = abs(int(guess[0]) - int(task["truth"][0][:4]))
                    reward += NEAR_YEAR * max(0, 1 - away / 10)
        rewards.append(reward)
    if episode.outcome is None:
        rewards[-1] += NO_ANSWER
    return rewards


# ---- proposer ----------------------------------------------------------------------------------
INVALID_TURN = -0.01


def turn_rewards(episode: Episode, pay: float) -> list[float]:
    """The pay comes with the last turn; invalid turns before it cost a little."""
    return [INVALID_TURN * (action is None) for action in episode.actions[:-1]] + [pay]


class PuzzleMemory:
    """The last puzzles, to pay less for asking the same again."""

    def __init__(self, size: int = 400):
        self.seen = collections.deque(maxlen=size)

    def similarity(self, puzzle: dict) -> float:
        """0 = new steps and a new answer, 1 = both have been used often lately."""
        same_steps = sum(steps == tuple(puzzle["steps"]) for steps, _ in self.seen)
        same_answer = sum(answer == puzzle["truth"][0] for _, answer in self.seen)
        return 0.5 * min(1, same_steps / 8) + 0.5 * min(1, same_answer / 6)

    def add(self, puzzle: dict) -> None:
        self.seen.append((tuple(puzzle["steps"]), puzzle["truth"][0]))


def puzzle_pay(solved: float, guessed: float, similarity: float, steps: int, copies: int = 1
               ) -> float:
    """Pay for a puzzle.

    solved      share of the navigator's attempts that were right: half is best
    guessed     share that was right without the archive: such puzzles are worth nothing
    similarity  to earlier puzzles
    steps       deeper puzzles are worth more
    copies      walks from the same photo that ended in the same puzzle share the pay
    """
    value = 4 * solved * (1 - solved) * (1 - guessed) * (1 - 0.9 * similarity)
    value *= min(1, 0.4 + 0.3 * (steps - 1))
    return float(1 / copies) * float(value + 0.05 * (steps > 1))


# ---- the first proposer, which wrote questions in its own words --------------------------------
def word_pairs(text: str) -> set[tuple[str, str]]:
    words = normalise(text).split()
    return set(zip(words, words[1:]))


class QuestionMemory:
    """The last written questions, as word pairs."""

    def __init__(self, size: int = 400):
        self.seen = collections.deque(maxlen=size)

    def similarity(self, question: str) -> float:
        pairs = word_pairs(question)
        return max([len(pairs & old) / max(1, len(pairs | old)) for old in self.seen] or [0])

    def add(self, question: str) -> None:
        self.seen.append(word_pairs(question))


def question_pay(solved: float, similarity: float) -> float:
    return float(4 * solved * (1 - solved) * (1 - 0.5 * similarity) + 0.05)


def question_verdict(truth: str, question: str | None) -> str:
    """Is a written question a fair task?"""
    words = normalise(question or "").split()
    telling = [w for w in normalise(truth).split() if len(w) > 3 or w.isdigit()]
    if len(words) < 4:
        return "no question"
    return "gives the answer away" if any(w in words for w in telling) else "ok"


