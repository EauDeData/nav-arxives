"""Who deserves the credit: from rewards per turn to a weight per token.

As in GRPO, attempts at the same task are compared with each other, but turn by turn: the credit
of a turn is the reward still to come, minus what the other attempts still had to come then.
"""

from __future__ import annotations

import numpy as np

ENOUGH = 3  # attempts still playing, for a fair comparison at a turn
FLAT = 0.12  # total rewards closer together than this teach nothing


def turn_advantages(rewards: list[list[float]], group: int, skip_flat: bool = True
                    ) -> list[list[float]]:
    """``rewards``: one list per attempt, with the ``group`` attempts of a task in a row."""
    out = []
    for g in range(0, len(rewards), group):
        to_come = [np.cumsum(r[::-1])[::-1] for r in rewards[g:g + group]]
        totals = [y[0] for y in to_come]
        flat = skip_flat and np.ptp(totals) < FLAT

        def baseline(turn):
            playing = [y[turn] for y in to_come if turn < len(y)]
            return np.mean(playing) if len(playing) >= ENOUGH else np.mean(totals)

        for y in to_come:
            out.append([0.0 if flat else y[t] - baseline(t) for t in range(len(y))])
    return out


def spread(advantages: list[list[float]]) -> float:
    """The scale of all advantages of a round, to divide by."""
    return float(np.std([x for turns in advantages for x in turns]) + 1e-3)


def per_token(turns: list[float], written: list[int], scale: float = 1.0) -> list[float]:
    """Every token of a turn gets the credit of that turn; text of the archive gets none."""
    out, turn, before = [], -1, 0
    for mine in written:
        if mine and not before:
            turn += 1
        before = mine
        out.append(turns[min(turn, len(turns) - 1)] / scale if mine else 0.0)
    return out


class EntropyBonus:
    """The weight of the bonus for keeping options open.

    constant     always the same (the first stages)
    brake        fades out while the average surprise per token grows from .20 to .35
                 (the published adapters)
    thermostat   aims at a surprise of .20 and turns negative above it (the improved version)
    """

    def __init__(self, weight: float, control: str = "thermostat"):
        self.weight, self.control = weight, control
        self.surprise: float | None = None

    def current(self) -> float:
        if self.control == "constant":
            return self.weight
        if self.control == "brake":
            surprise = 0.2 if self.surprise is None else self.surprise
            return self.weight * min(1, max(0, (0.35 - surprise) / 0.15))
        surprise = 0.15 if self.surprise is None else self.surprise
        return self.weight * min(1, max(-3, (0.2 - surprise) / 0.08))

    def observe(self, surprise: float) -> None:
        """The mean negative log-probability per token of the first pass of a round."""
        if self.control == "thermostat":
            before = surprise if self.surprise is None else self.surprise
            self.surprise = 0.75 * before + 0.25 * min(1.0, surprise)
        else:
            self.surprise = surprise
