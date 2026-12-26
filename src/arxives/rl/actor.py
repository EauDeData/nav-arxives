"""The actor: plays with the newest adapters and hands the attempts to the learners.

One round:

1. the navigator's tasks: plain questions, puzzles from the graph, half-solved tasks that return;
2. the proposer walks over the graph from a few photos, four times each;
3. the navigator tries every task and every new puzzle eight times;
4. the navigator tries the proposer's puzzles without the archive, to find those that a guess
   solves;
5. rewards; the attempts go to the two learners, which never wait long for the actor or it for
   them.

    python -m arxives.rl.actor --paths configs/paths.yaml --stage configs/stages/improved.yaml
"""

from __future__ import annotations

import argparse
import collections
import json
import random
import time
from pathlib import Path

import numpy as np

from arxives.bench.build import practice_puzzles
from arxives.config import Paths, Stage
from arxives.data.collection import Collection
from arxives.play import prompts
from arxives.play.loop import Episode, Player, repeat
from arxives.programs.graph import Programs
from arxives.programs.walker import WALKS_PER_PHOTO, Walker
from arxives.rl import rewards, runs
from arxives.rl.tasks import (
    PuzzleSource, QuestionPool, Replay, StartPhotos, load_state, save_state,
)
from arxives.textnorm import entry_key, normalise

WRITER_ACTIONS = 5
GUESSES = 4  # tries without the archive
HARDER = 0.33  # puzzles get longer when this share of the longest ones is solved
IDENTIFYING = ("person", "article", "place")  # kinds that show a photo can be a start


class Actor:
    """Plays rounds.  ``engine`` gives players: ``sampler(...)`` and ``greedy(...)``."""

    def __init__(self, stage: Stage, collection: Collection, player: Player, engine,
                 folder: Path, exam: list[dict], puzzle_exam: list[dict] | None = None,
                 kept_out: set | None = None, seed: int | None = None):
        self.stage, self.options = stage, stage.actor
        self.collection, self.player, self.engine = collection, player, engine
        self.folder, self.exam = Path(folder), exam
        for role in runs.ROLES:
            (self.folder / role).mkdir(parents=True, exist_ok=True)
        # a restarted run must not play the same tasks again, hence the clock
        moment = int(time.time()) % 1000 if seed is None else 0
        self.rng = random.Random((stage.seed if seed is None else seed) + moment)
        kept_out = set(kept_out or ()) | collection.events(task["photo"] for task in exam)
        self.pool = QuestionPool(collection, self.rng, kept_out, self.options.source_shares)
        self.programs = Programs(collection)
        self.puzzle_exam = puzzle_exam
        if puzzle_exam is None and self.options.proposer == "walk":
            self.puzzle_exam = practice_puzzles(collection, self.programs, kept_out)
        known, mixed, limit = load_state(self.folder)
        self.starts = StartPhotos(self.pool, self.programs, self.rng, known)
        self.puzzles = PuzzleSource(self.starts, self.programs, self.rng)
        self.replay = Replay(mixed)
        self.limit = limit or self.options.walk.start_limit
        self.deepest = collections.deque(maxlen=40)  # success on puzzles of the longest kind
        self.walker = Walker(self.programs, self.options.walk, self.rng)
        self.memory = rewards.PuzzleMemory()
        self.questions_seen = rewards.QuestionMemory()
        self.round = len(runs.read_log(self.folder, "play"))

    # ---- adapters ------------------------------------------------------------------------------
    def newest(self, role: str) -> tuple[int, tuple | None]:
        """-> (version, adapter); version 0 is the untrained model."""
        known = runs.versions(self.folder / role)
        if not known:
            return 0, None
        v = known[-1]
        unique = v * 2 + (role == runs.PROPOSER)  # vLLM tells adapters apart by number
        return v, (f"{role}{v}", unique, self.folder / role / f"lora_{v}")

    def averaged(self, otherwise) -> tuple | None:
        """The averaged weights of the navigator, for exams."""
        known = runs.versions(self.folder / runs.SOLVER, "ema")
        if not known:
            return otherwise
        v = known[-1]
        return f"ema{v}", 1_000_000 + v, self.folder / runs.SOLVER / f"ema_{v}"

    def sampler(self, adapter):
        return self.engine.sampler(self.options.max_tokens, self.options.min_p, adapter)

    def right(self, episode: Episode) -> bool:
        task = episode.task
        return self.collection.is_right(task["kind"], task["truth"], episode.outcome,
                                        episode.entry)

    # ---- the main loop -------------------------------------------------------------------------
    def run(self) -> None:
        """Plays until converged or until a limit of the stage is reached."""
        self._wait_for_start()
        while True:
            if self.round % self.options.exam_every == 0 and self.examine():
                break
            if self._limit_reached():
                runs.finish(self.folder, "stopped", round=self.round)
                break
            self._wait_for_learners()
            self.play_round()

    def _wait_for_start(self) -> None:
        """A learner that starts from an adapter first saves it as version 1."""
        given = (self.stage.start.solver, self.stage.start.proposer)
        for role, start in zip(runs.ROLES, given):
            while start and not runs.versions(self.folder / role):
                time.sleep(1)

    def _limit_reached(self) -> bool:
        stop = self.stage.stop
        reached = ((stop.rounds, self.round),
                   (stop.solver_step, self.newest(runs.SOLVER)[0]),
                   (stop.proposer_step, self.newest(runs.PROPOSER)[0]))
        return any(limit is not None and now >= limit for limit, now in reached)

    def _wait_for_learners(self) -> None:
        """Attempts that are two versions old teach little: do not play far ahead."""
        solver, proposer = (self.folder / role for role in runs.ROLES)
        while max(len(runs.rolls(solver)), len(runs.rolls(proposer)) - 1) >= 2:
            if runs.finished(self.folder):
                return
            time.sleep(1)

    # ---- exams ---------------------------------------------------------------------------------
    def examine(self) -> bool:
        """Greedy exams on the practice questions.  -> converged?"""
        version, adapter = self.newest(runs.SOLVER)
        generate = self.engine.greedy(self.averaged(adapter))
        episodes, right = self._exam(generate, self.exam)
        cells = collections.defaultdict(list)
        for ok, e in zip(right, episodes):
            cells[f"{e.task['source']}_{e.task['kind']}"].append(ok)
        runs.log(self.folder, "exam", v=version, right=float(np.mean(right)),
                 acts=_mean(len(e.actions) for e in episodes),
                 came_up=_mean(e.came_up is not None for e in episodes),
                 kinds=_count_tools(episodes), **{k: _mean(v) for k, v in sorted(cells.items())})
        if self.puzzle_exam:
            episodes, right = self._exam(generate, self.puzzle_exam)
            depth = collections.defaultdict(list)
            for ok, e in zip(right, episodes):
                depth[f"steps_{e.task['depth']}"].append(ok)
            runs.log(self.folder, "exam_puzzles", v=version, right=float(np.mean(right)),
                     **{k: _mean(v) for k, v in sorted(depth.items())})
        scores = [line["right"] for line in runs.read_log(self.folder, "exam")]
        if version >= self.options.min_steps and converged(scores, self.options.exam_window):
            runs.finish(self.folder, "converged", v=version)
            return True
        return False

    def _exam(self, generate, tasks) -> tuple[list[Episode], list[bool]]:
        asked = [dict(t, text="Question: " + t["question"]) for t in tasks]
        episodes = self.player.play(generate, asked, prompts.SOLVE, random.Random(0))
        return episodes, [self.right(e) for e in episodes]

    # ---- a round -------------------------------------------------------------------------------
    def play_round(self) -> None:
        started, options = time.time(), self.options
        solver_version, solver = self.newest(runs.SOLVER)
        proposer_version, proposer = self.newest(runs.PROPOSER)
        walking = options.proposer == "walk"
        if walking and len(self.starts) < self.starts.ENOUGH:
            self.find_starts(solver)
        warm = self.round < options.warm_rounds
        tasks = self.own_tasks(warm)
        own, walks, first = len(tasks), [], {}
        if not warm and options.proposer_photos:
            if walking:
                walks, first, new = self.propose(proposer)
            else:
                walks, new = self.write(proposer)
            tasks += new
        plan = self._random_plan if warm else None
        episodes = self.player.play(self.sampler(solver), repeat(tasks, options.attempts),
                                    prompts.SOLVE, self.rng, plan)
        right = [self.right(e) for e in episodes]
        solved = np.array(right, float).reshape(-1, options.attempts).mean(1)
        self.round += 1
        paid = [rewards.navigator_rewards(e, ok) for e, ok in zip(episodes, right)]
        self._hand_over(runs.SOLVER, solver_version, episodes, paid, options.attempts,
                        _followed_plan(episodes) if warm else None)
        report = {}
        if walks:
            pay = self._pay_puzzles if walking else self._pay_questions
            pays, report = pay(walks, first, tasks[own:], solved[own:], solver)
            self._hand_over(runs.PROPOSER, proposer_version, walks,
                            [rewards.turn_rewards(e, p) for e, p in zip(walks, pays)],
                            WALKS_PER_PHOTO)
        self._remember(tasks, solved, own)
        n = len(tasks[:options.questions])
        built = solved[n:own]
        runs.log(
            self.folder, "play", k=self.round, v=solver_version, v_proposer=proposer_version,
            warm=warm, right=float(np.mean(right)), plain=_mean(solved[:n]),
            built_solved=_mean(built), built_half=_mean((built > 0) & (built < 1)),
            learnable=_mean((solved > 0) & (solved < 1)),
            came_up=_mean(e.came_up is not None for e in episodes),
            reward=_mean(sum(r) for r in paid), acts=_mean(len(e.actions) for e in episodes),
            invalid=_mean(e.invalid for e in episodes),
            repeated=_mean(len(e.repeated_turns) for e in episodes),
            tokens=_mean(len(e.tokens) for e in episodes), kinds=_count_tools(episodes),
            seconds=time.time() - started,
            clock={k: round(v) for k, v in self.player.clock.items()}, **report,
        )
        self.player.clock.clear()

    def own_tasks(self, warm: bool = False) -> list[dict]:
        """The tasks that do not come from the proposer."""
        options, rng = self.options, self.rng
        questions, puzzles = self.replay.of_kind(False), self.replay.of_kind(True)
        tasks = []
        for _ in range(options.questions + (options.proposer_photos * 4 if warm else 0)):
            again = (len(questions) >= options.replay_min_questions
                     and rng.random() < options.replay_share)
            tasks.append(rng.choice(questions) if again else self.pool.plain())
        for _ in range(options.built_puzzles):
            again = (len(puzzles) >= options.replay_min_puzzles
                     and rng.random() < options.replay_share)
            tasks.append(rng.choice(puzzles) if again else self.puzzles.draw())
        return tasks

    def _random_plan(self, _: int) -> list[str]:
        """Tools for a warm-up attempt, so that every tool gets practice."""
        names = list(prompts.tools(self.options.combined_similar))
        return [self.rng.choice(names)
                for _ in range(self.rng.randint(2, self.options.max_actions - 2))]

    def find_starts(self, solver) -> None:
        """Photos to start puzzles from: those the navigator identifies in 2 of 3 attempts."""
        tasks = self.starts.candidates(240)
        episodes = self.player.play(self.sampler(solver), repeat(tasks, 3), prompts.SOLVE,
                                    self.rng)
        right = np.array([self.right(e) for e in episodes]).reshape(-1, 3).sum(1)
        for task, n in zip(tasks, right):
            if n >= 2:
                self.starts.known.append(task["photo"])
        print("photos to start puzzles from:", len(self.starts), flush=True)

    # ---- the proposer that walks ---------------------------------------------------------------
    def propose(self, proposer) -> tuple[list[Episode], dict[int, list[int]], list[dict]]:
        """-> (walks, first copy -> all copies of a puzzle, the new tasks)."""
        photos = [self.starts.for_proposer() for _ in range(self.options.proposer_photos)]
        tasks = []
        for q in photos:
            cap = self.rng.randint(min(2, self.limit), self.limit)
            tasks += [dict(photo=q, kind="program", cap=cap, walk=j,
                           source=self.collection.photos[q].source,
                           text=self.walker.brief(q, cap)) for j in range(WALKS_PER_PHOTO)]
        walks = self.player.play(self.sampler(proposer), tasks, prompts.WALK, self.rng,
                                 walker=self.walker)
        copies = collections.defaultdict(list)
        for i, e in enumerate(walks):
            if isinstance(e.outcome, dict):
                copies[e.photo, e.outcome["start"], tuple(e.outcome["steps"])].append(i)
        first = {same[0]: same for same in copies.values()}
        new = []
        for i in sorted(first):
            puzzle = walks[i].outcome
            question = self.programs.ask(puzzle["start"], puzzle["steps"])
            new.append(dict(puzzle, photo=walks[i].photo, source=walks[i].task["source"],
                            kind="program", text="Question: " + question, walk_index=i))
        return walks, first, new

    def _pay_puzzles(self, walks, first, tasks, solved, solver) -> tuple[list[float], dict]:
        ended = [isinstance(e.outcome, dict) for e in walks]
        pays = [0.0 if ok else self.options.walk.unfinished_reward for ok in ended]
        guessed = self._guess(tasks, solver)
        similar = []
        for task, s, g in zip(tasks, solved, guessed):
            copies = first[task["walk_index"]]
            similar.append(self.memory.similarity(task))
            pay = rewards.puzzle_pay(s, g, similar[-1], len(task["steps"]), len(copies))
            for i in copies:
                pays[i] = pay
        longest = [s for task, s in zip(tasks, solved) if len(task["steps"]) == self.limit]
        self.deepest.extend(longest)
        for task in tasks:
            self.memory.add(task)
        report = dict(
            finished=_mean(ended), guessed=_mean(guessed), limit=self.limit,
            depth=_mean(len(t["steps"]) for t in tasks), similar=_mean(similar),
            different=len(first) / max(1, sum(ended)), proposed_solved=_mean(solved),
            proposed_half=_mean((solved > 0.2) & (solved < 0.8)), proposer_reward=_mean(pays),
            starts=len(self.starts), replay=len(self.replay),
        )
        full = len(self.deepest) == self.deepest.maxlen
        if self.limit < self.options.walk.max_steps and full and np.mean(self.deepest) > HARDER:
            self.limit += 1
            self.deepest.clear()
            print("puzzles may now have", self.limit, "steps", flush=True)
        return pays, report

    def _guess(self, tasks, solver) -> np.ndarray:
        """The share of right answers without the archive."""
        if not tasks:
            return np.zeros(0)
        blind = [dict(t, text=t["text"] + prompts.WITHOUT_ARCHIVE) for t in tasks]
        episodes = self.player.play(self.sampler(solver), repeat(blind, GUESSES), prompts.SOLVE,
                                    self.rng, max_actions=1)
        right = np.array([self.right(e) for e in episodes], float)
        return right.reshape(-1, GUESSES).mean(1)

    # ---- the first proposer, which wrote questions ---------------------------------------------
    def write(self, proposer) -> tuple[list[Episode], list[dict]]:
        chosen = []
        while len(chosen) < self.options.proposer_photos:
            cell, answer, q = self.pool.draw()
            if cell[1] != "gap":
                chosen.append((cell, answer, q))
        tasks = [
            dict(photo=q, source=source, kind=kind, truth=answer,
                 text=f"{self.collection.record(q)}\n"
                      f"The ANSWER of your task must be: {answer} ({kind})")
            for (source, kind), answer, q in chosen for _ in range(WALKS_PER_PHOTO)
        ]
        episodes = self.player.play(self.sampler(proposer), tasks, prompts.WRITE, self.rng,
                                    max_actions=WRITER_ACTIONS)
        new = []
        for i, e in enumerate(episodes):
            if rewards.question_verdict(e.task["truth"], e.outcome) == "ok":
                new.append(dict(e.task, truth=[e.task["truth"]], walk_index=i,
                                text="Question: " + e.outcome[:400]))
        return episodes, new

    def _pay_questions(self, episodes, _first, tasks, solved, _solver
                       ) -> tuple[list[float], dict]:
        pays, written = [0.0] * len(episodes), [episodes[t["walk_index"]].outcome for t in tasks]
        for task, question, s in zip(tasks, written, solved):
            similar = self.questions_seen.similarity(question)
            pays[task["walk_index"]] = rewards.question_pay(s, similar)
        for question in written:
            self.questions_seen.add(question)
        return pays, dict(valid=len(tasks) / len(episodes), proposed_solved=_mean(solved),
                          proposer_reward=_mean(pays))

    # ---- after a round -------------------------------------------------------------------------
    def _remember(self, tasks, solved, own) -> None:
        """Which photos can start puzzles, and which tasks come back."""
        options = self.options
        if options.proposer == "walk":
            for task, s in zip(tasks[:own], solved):
                if s > 0 and task["kind"] in IDENTIFYING:
                    self.starts.add(task["photo"])
        if options.replay_share:
            returning = tasks if options.replay_puzzles else tasks[:options.questions]
            for task, s in zip(returning, solved):
                self.replay.update(task, s)
        save_state(self.folder, self.starts, self.replay, self.limit)

    def _hand_over(self, role, version, episodes, paid, group, imitate=None) -> None:
        """Writes the attempts of a round for the learner of a role."""
        attempts = [dict(photo=e.photo, tokens=e.tokens, written=e.written, logprobs=e.logprobs)
                    for e in episodes]
        runs.save_whole(
            dict(version=version, attempts=attempts, group=group, imitate=imitate,
                 rewards=[[float(x) for x in r] for r in paid]),
            self.folder / role / f"roll_{self.round:05d}.pt",
        )


def converged(scores: list[float], window: int, gain: float = 0.005) -> bool:
    """The last exams are on average not half a point better than those before them."""
    if len(scores) < 2 * window:
        return False
    return np.mean(scores[-window:]) < np.mean(scores[-2 * window:-window]) + gain


def on_the_way(episode: Episode) -> float:
    """The share of a puzzle's path whose pages were opened (a figure for analyses)."""
    trail = episode.task["trail"]
    opened = {entry_key(str(a.get(k) or "")) for a in episode.actions
              if a and a["action"] in ("open", "find") for k in ("entry", "other")}
    return sum(bool(opened & set(map(normalise, names))) for names in trail) / len(trail)


def _followed_plan(episodes: list[Episode]) -> list[list[float]]:
    """1 for every turn that used the tool it was told to use: only those are imitated."""
    out = []
    for e in episodes:
        plan = e.plan + [prompts.FINAL_ACTION[prompts.SOLVE]] * 9
        out.append([float(a is not None and a["action"] == plan[t])
                    for t, a in enumerate(e.actions)])
    return out


def _mean(values) -> float | None:
    values = list(values)
    return float(np.mean(values)) if values else None


def _count_tools(episodes) -> dict[str, int]:
    return dict(collections.Counter(a["action"] if a else "invalid"
                                    for e in episodes for a in e.actions))


def main() -> None:
    from arxives.archive.client import ArchiveClient
    from arxives.data.photos import PhotoReader
    from arxives.play.engine import Engine

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paths", required=True)
    parser.add_argument("--stage", required=True)
    args = parser.parse_args()
    paths, stage = Paths.load(args.paths), Stage.load(args.stage)
    collection, options = Collection.load(paths.collection), stage.actor
    exam = json.loads((Path(paths.bench) / "single_practice.json").read_text(encoding="utf-8"))
    player = Player(ArchiveClient(paths.archive_urls), PhotoReader(collection, paths.images),
                    options.max_actions, options.wave, options.combined_similar)
    engine = Engine(stage.model, options.max_model_len, options.gpu_memory,
                    max(stage.solver.rank, stage.proposer.rank), seed=stage.seed)
    Actor(stage, collection, player, engine, Path(paths.runs) / stage.run, exam).run()


if __name__ == "__main__":
    main()
