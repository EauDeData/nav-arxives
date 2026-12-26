"""The proposer's game: walking over the graph.  The path is the puzzle, the end its answer."""

from __future__ import annotations

import re

from arxives.config import Walk
from arxives.programs.graph import MANY, STARTS, STEPS, Programs

WALKS_PER_PHOTO = 4
DULL = "is in"  # "the place that contains ..." was all that an early proposer asked
NOTHING_LEFT = "none, finish"
INVALID = (
    "Error: no valid action. Write it like this: "
    '<action>{"tool":"take","step":"born in"}</action>'
)


class Walker:
    """Answers the proposer's actions.  ``rng`` hides a part of the menu, so that walks differ."""

    def __init__(self, programs: Programs, options: Walk | None = None, rng=None):
        self.programs, self.options, self.rng = programs, options or Walk(), rng
        self.names = programs.collection.names

    # ---- what the proposer reads ---------------------------------------------------------------
    def brief(self, photo_id: int, cap: int) -> str:
        """The first message."""
        record = self.programs.collection.record(photo_id)
        return (f"{record}\nThis puzzle may have at most {cap} step(s) after the start.\n"
                f"{self.look(photo_id, [], cap)[1]}")

    def look(self, photo_id: int, path: list[str], cap: int = 9, walk: int | None = None,
             hide: bool = False) -> tuple[list[int], str]:
        """-> (entries at the end of the path, where you are and which steps are possible)."""
        programs = self.programs
        if not path:
            kinds = [k for k in ("person", "place", "article") if programs.start(photo_id, k)]
            starts = ", ".join(f"{k} in this photo" for k in kinds)
            return [], f"You are at the beginning. Possible steps: {starts}"
        start, steps = path[0], path[1:]
        if steps:
            here, trail = programs.run(photo_id, start, steps)
        else:
            here = programs.start(photo_id, start)
            trail = [here]
        options = self._options(photo_id, path, here, {e for t in trail for e in t}, cap, walk)
        if hide:
            self.rng.shuffle(options)
            options = options[:max(3, round(0.6 * len(options)))]
        possible = ", ".join(f"{step} ({n})" for step, n in options)
        if not possible:
            may_finish = not self.options.look_ahead or (steps and 0 < len(here) <= 3)
            possible = "none, finish or undo" if may_finish else "none, you can only undo"
        at = ", ".join(self.names(here[:4]))
        at += f" and {len(here) - 4} more" if len(here) > 4 else ""
        return here, (f"Path: {' -> '.join(path)}. You are at: {at}\n"
                      f"Possible steps, with the number of entries they lead to: {possible}")

    def _options(self, photo_id, path, here, visited, cap, walk) -> list[tuple[str, int]]:
        programs, options = self.programs, []
        for step in programs.menu(here) if len(here) <= MANY else []:
            n = len(programs.step(here, step, visited))
            shown = (not self.options.offer_only_shown_links
                     or programs.fair(photo_id, path[0], path[1:] + [step]))
            if 0 < n <= 40 and step != DULL and shown:
                options.append((step, n))
        if self.options.look_ahead:
            if len(path) > cap:
                return []
            options = [o for o in options if self._leads_on(photo_id, path, o[0], cap)]
        if self.options.spread_directions and walk is not None:
            if len(path) == 1 and len(options) > 1:
                first = walk % min(WALKS_PER_PHOTO, len(options))
                options = options[first::WALKS_PER_PHOTO] or options
        return options

    def _leads_on(self, photo_id: int, path: list[str], step: str, cap: int) -> bool:
        """Does the step land on one to three entries, or can the walk go on from there?"""
        if len(path) > 1 and step == path[-1]:
            return False
        programs, start = self.programs, path[0]
        steps = path[1:] + [step]
        result = programs.run(photo_id, start, steps)
        if not result:
            return False
        reached = result[0]
        if len(reached) <= 3 and (len(path) > 1 or cap == 1):
            return True
        if len(path) >= cap or len(reached) > MANY:
            return False
        most = 3 if len(path) + 1 >= cap else MANY
        for after in programs.menu(reached):
            if after in (DULL, step):
                continue
            result = programs.run(photo_id, start, steps + [after])
            if result and len(result[0]) <= most and programs.fair(photo_id, start,
                                                                   steps + [after]):
                return True
        return False

    # ---- what the proposer does ----------------------------------------------------------------
    def act(self, episode, action: dict | None, last: bool) -> str | None:
        """Carries out one action.  Sets ``episode.outcome`` when a puzzle is finished."""
        task = episode.task
        photo_id, cap, path = task["photo"], task["cap"], episode.path
        name, problem = action and action["action"], None
        if name == "take":
            problem = self._take(photo_id, path, str(action.get("step") or ""), cap)
        elif name == "undo":
            if path:
                path.pop()
        elif name != "finish":
            problem = INVALID
        here, text = self.look(photo_id, path, cap, task.get("walk"), hide=self.rng is not None)
        if name == "finish" or last:
            stuck = NOTHING_LEFT in text
            enough = 1 if cap == 1 or stuck else 2
            if len(path) == 2 and cap > 1 and not last and not stuck:
                problem = ("Error: one step is too easy. "
                           "Take another step, or undo and go another way.")
            elif (self.options.require_shown_links and len(path) > 1 and 0 < len(here) <= 3
                  and not self.programs.fair(photo_id, path[0], path[1:])):
                problem = ("Error: the archivist cannot follow this path, because the pages do "
                           "not show one of its links. Undo and go another way.")
            elif len(path) > enough and 0 < len(here) <= 3:
                episode.outcome = self.puzzle(photo_id, path[0], path[1:])
                return None
            problem = problem or ("Error: you can only finish after at least one step from the "
                                  "start, at one, two or three entries.")
        if problem:
            episode.invalid += 1
            return problem + "\n" + text
        return text

    def _take(self, photo_id: int, path: list[str], step: str, cap: int) -> str | None:
        """Adds a step to the path, or says why not."""
        step = re.sub(r"\s*\(\d+\)$", "", step).strip().lower()
        if not path:
            step = re.sub(r" in this photo$", "", step)
            if step in STARTS and self.programs.start(photo_id, step):
                path.append(step)
                return None
        elif len(path) > cap:
            return (f"Error: {cap} step(s) from the start is the most for this puzzle. "
                    "Finish, or undo.")
        elif step != DULL and step in STEPS:
            if self.programs.run(photo_id, path[0], path[1:] + [step]):
                path.append(step)
                return None
        return f"Error: '{step[:40]}' is not possible here."

    def puzzle(self, photo_id: int, start: str, steps: list[str]) -> dict:
        """A finished puzzle.  ``trail`` = the entries on the way, for the navigator's reward."""
        end, trail = self.programs.run(photo_id, start, steps)
        return dict(start=start, steps=list(steps), truth=self.names(end),
                    trail=[self.names(entries) for entries in trail[:-1]])
