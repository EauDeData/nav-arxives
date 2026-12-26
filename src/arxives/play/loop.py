"""The loop: the model writes an action, the archive answers, until the last action."""

from __future__ import annotations

import collections
import json
import re
import time
from dataclasses import dataclass, field
from typing import Callable

from arxives.play.actions import describe, parse_action, to_request
from arxives.play.prompts import (
    FINAL_ACTION, INVALID, REPEATED, SOLVE, WALK, system_prompt,
)
from arxives.textnorm import normalise

MAX_RESULT = 3500  # characters of a result that are shown


@dataclass
class Episode:
    """One attempt at one task.

    ``task`` needs ``photo`` (id) and ``text`` (the first message); ``truth`` (a name or a list)
    is only used to note when the answer comes up, never shown.
    """

    task: dict
    messages: list[dict]
    actions: list[dict | None] = field(default_factory=list)  # None = no usable action
    outcome: object = None  # answer, written question or puzzle
    entry: int | None = None  # the entry that the answer names
    invalid: int = 0
    repeated_turns: list[int] = field(default_factory=list)
    came_up: int | None = None  # turn in which the answer first showed up in a result
    path: list[str] = field(default_factory=list)  # of the walking proposer
    plan: list[str] | None = None  # tools to use, for warm-up rounds
    hint: str | None = None  # the tool to use in this turn
    done: set[str] = field(default_factory=set)
    # kept by the token recorder, for training
    tokens: list[int] = field(default_factory=list)
    written: list[int] = field(default_factory=list)  # 1 = this token was written by the model
    logprobs: list[float] = field(default_factory=list)

    @property
    def photo(self) -> int:
        return self.task["photo"]


class Player:
    """Plays tasks in waves.

    generate     (episodes, images) -> one text per episode
    archive      list of requests -> list of results (``ArchiveClient`` or ``Archive.step``)
    read_photo   photo id -> image
    """

    def __init__(self, archive: Callable, read_photo: Callable, max_actions: int = 8,
                 wave: int = 152, combined_similar: bool = False):
        self.archive, self.read_photo = archive, read_photo
        self.max_actions, self.wave = max_actions, wave
        self.combined_similar = combined_similar
        self.clock = collections.Counter()  # seconds spent on photos, model and archive

    def play(self, generate: Callable, tasks: list[dict], role: str = SOLVE, rng=None,
             plan: Callable | None = None, walker=None, max_actions: int | None = None
             ) -> list[Episode]:
        """Plays every task once.  ``plan(i)`` gives the tools for a warm-up attempt."""
        out = []  # small waves: the engine then still remembers the earlier turns of all
        for i in range(0, len(tasks), self.wave):
            out += self._play(generate, tasks[i:i + self.wave], role, rng, plan, walker,
                              max_actions or self.max_actions)
        return out

    def _play(self, generate, tasks, role, rng, plan, walker, max_actions) -> list[Episode]:
        episodes = []
        for i, task in enumerate(tasks):
            system = system_prompt(role, rng, self.combined_similar)
            first = [dict(type="image"), dict(type="text", text=task["text"])]
            messages = [dict(role="system", content=system), dict(role="user", content=first)]
            episodes.append(Episode(task, messages, plan=plan(i) if plan else None))
        live = episodes
        for turn in range(max_actions):
            if not live:
                break
            for episode in live:
                if episode.plan is not None:
                    planned = turn < len(episode.plan)
                    episode.hint = episode.plan[turn] if planned else FINAL_ACTION[role]
            started = time.time()
            images = [self.read_photo(e.photo) for e in live]
            read = time.time()
            texts = generate(live, images)
            thought = time.time()
            replies = self._replies(live, texts, role, turn, max_actions, walker)
            self.clock.update(photos=read - started, model=thought - read,
                              archive=time.time() - thought, turns=1, actions=len(live))
            live = [e for e in live if e.outcome is None]
            left = max_actions - turn - 1
            for episode in live:
                reply = replies[id(episode)][:MAX_RESULT]
                if left > 1:
                    reply += f"\n({left} actions left)"
                else:
                    reply += f'\n(Last action: you must use "{FINAL_ACTION[role]}" now.)'
                episode.messages.append(dict(role="user", content=reply))
        return episodes

    def _replies(self, live, texts, role, turn, max_actions, walker) -> dict[int, str]:
        """Carries out the actions; returns what each player reads next."""
        replies, asking = {}, []
        for episode, text in zip(live, texts):
            episode.messages.append(dict(role="assistant", content=text))
            action = parse_action(text, self.combined_similar)
            episode.actions.append(action)
            name = action and action["action"]
            if name == "propose" and role != SOLVE:
                episode.outcome = action.get("question", "")
            elif role == WALK:
                replies[id(episode)] = walker.act(episode, action, turn == max_actions - 1)
            elif name is None or name == "propose" or (name == "answer" and role != SOLVE):
                episode.invalid += 1
                replies[id(episode)] = INVALID
            else:
                key = json.dumps(action, sort_keys=True).lower()
                if key in episode.done:
                    episode.repeated_turns.append(turn)
                    replies[id(episode)] = REPEATED
                else:
                    episode.done.add(key)
                    asking.append((episode, to_request(action, episode.photo)))
        results = self.archive([request for _, request in asking]) if asking else []
        for (episode, request), result in zip(asking, results):
            if request["action"] == "answer":
                episode.outcome, episode.entry = request.get("entry", ""), result.get("id")
                continue
            text = replies[id(episode)] = describe(result)
            if episode.came_up is None and _mentions(text, episode.task.get("truth")):
                episode.came_up = turn
        return replies


def _mentions(text: str, truth) -> bool:
    """Does an accepted answer appear in the text?"""
    truth = truth if isinstance(truth, list) else [truth]
    if not truth[0]:
        return False
    text = normalise(text)
    names = [normalise(name) for name in truth]
    return any(re.search(r"\b" + re.escape(name) + r"\b", text) for name in names if name)


def repeat(tasks: list[dict], times: int) -> list[dict]:
    """Every task ``times`` times in a row: a group of attempts."""
    return [task for task in tasks for _ in range(times)]
