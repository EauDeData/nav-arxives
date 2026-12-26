"""Configuration: where things are (``paths.yaml``) and how a stage is trained (``stages/*.yaml``).

Nothing in the code knows a path, a GPU or a port.  An unknown key is an error, so that a typing
mistake cannot silently change an experiment.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path

import yaml

BASE_MODEL = "Qwen/Qwen3-VL-4B-Instruct"


def _fill(cls, values: dict | None, where: str):
    """Makes a dataclass (also nested ones) from a dict, refusing unknown keys."""
    values = dict(values or {})
    known = {f.name: f for f in dataclasses.fields(cls)}
    unknown = set(values) - set(known)
    if unknown:
        raise ValueError(f"{where}: unknown settings {sorted(unknown)}; known: {sorted(known)}")
    for name, value in values.items():
        nested = known[name].metadata.get("cls")
        if nested:
            values[name] = _fill(nested, value, f"{where}.{name}")
    return cls(**values)


def _nested(cls):
    return field(default_factory=cls, metadata=dict(cls=cls))


@dataclass
class Paths:
    """Locations of the data and of what is made from it.  Relative to the YAML file."""

    collection: str
    images: str
    vectors: str
    word_index: str
    bench: str  # folder with the question files
    runs: str = "runs"  # training output
    clip_weights: str | None = None  # changed weights of a fine-tuned CLIP
    clip_model: str = field(default="ViT-H-14-378-quickgelu", metadata=dict(name=True))
    clip_pretrained: str = field(default="dfn5b", metadata=dict(name=True))
    archive_urls: list[str] = field(default_factory=lambda: ["http://127.0.0.1:8781"])

    @classmethod
    def load(cls, path: str | Path) -> "Paths":
        path = Path(path)
        paths = _fill(cls, yaml.safe_load(path.read_text()), path.name)
        for f in dataclasses.fields(cls):
            value = getattr(paths, f.name)
            if isinstance(value, str) and not f.metadata.get("name"):
                setattr(paths, f.name, str(path.parent / Path(value).expanduser()))
        return paths


@dataclass
class Walk:
    """How the proposer walks over the graph.  The defaults are the improved version."""

    require_shown_links: bool = True  # a puzzle must be solvable through links the pages show
    offer_only_shown_links: bool = True  # and other links are not even offered
    look_ahead: bool = True  # offer only steps from which the walk can end well
    spread_directions: bool = True  # the walks from one photo start in different directions
    unfinished_reward: float = -0.3
    max_steps: int = 4  # the limit grows up to this
    start_limit: int = 2


@dataclass
class Actor:
    """The process that plays and writes attempts for the learners."""

    proposer: str = "walk"  # "walk" (puzzles from the graph) or "written" (free questions)
    questions: int = 20  # plain questions per round
    built_puzzles: int = 10  # puzzles drawn from the graph per round
    proposer_photos: int = 4  # photos per round for the proposer, four attempts each
    attempts: int = 8  # tries per question
    max_actions: int = 8
    warm_rounds: int = 0  # first rounds: imitate attempts whose tools were drawn at random
    replay_share: float = 0.4  # share of tasks that are half-solved ones coming back
    replay_puzzles: bool = True  # half-solved puzzles come back too, not only plain questions
    replay_min_questions: int = 30
    replay_min_puzzles: int = 20
    combined_similar: bool = False  # the first version had one tool for similar, part and like
    max_tokens: int = 90  # per turn, in training
    min_p: float = 0.0
    exam_every: int = 25  # rounds
    exam_window: int = 8  # exams compared by the convergence rule
    min_steps: int = 400  # no convergence before this many updates
    wave: int = 152  # conversations at a time (what the prefix cache can hold)
    max_model_len: int = 12288
    gpu_memory: float = 0.88
    source_shares: dict[str, float] = field(default_factory=dict)  # empty = all alike
    walk: Walk = _nested(Walk)


@dataclass
class Learner:
    """The policy-gradient learner of one role."""

    rank: int = 128
    lr: float = 3e-5
    warm_lr: float = 2e-5  # while imitating
    passes: int = 1  # updates per round
    max_kl: float = 0.03  # no further pass beyond this
    ema: float = 0.0  # > 0: also keep averaged weights with this decay
    entropy: float = 0.01
    entropy_control: str = "thermostat"  # "constant", "brake" or "thermostat"
    budget: int = 24000  # tokens per batch
    longest: int = 11000  # longer attempts are left out
    max_steps: int = 6000
    keep_every: int = 50
    checkpointing: bool = True


@dataclass
class Hardware:
    """GPUs by number.  Learners of one role share the work in proportion to ``*_shares``."""

    actor: int = 0
    solver: list[int] = field(default_factory=lambda: [1])
    solver_shares: list[float] = field(default_factory=lambda: [1.0])
    proposer: int = 1
    port: int = 29950  # first port for the learners of one role to find each other


@dataclass
class Start:
    """Where a stage starts.  Paths are relative to ``runs``.

    ``RUN/solver/latest`` stands for the newest adapter of that run.
    """

    solver: str | None = None  # adapter folder; none = the untrained model
    proposer: str | None = None
    state: str | None = None  # run whose able.json, mixed.json and limit.json are taken over


@dataclass
class Stop:
    """Where a stage was cut by hand.  Without any limit it runs until it has converged."""

    rounds: int | None = None
    solver_step: int | None = None
    proposer_step: int | None = None


@dataclass
class Stage:
    """One training stage."""

    run: str  # stages with the same run continue each other
    model: str = BASE_MODEL
    seed: int = 0
    start: Start = _nested(Start)
    stop: Stop = _nested(Stop)
    actor: Actor = _nested(Actor)
    solver: Learner = _nested(Learner)
    proposer: Learner = _nested(Learner)
    hardware: Hardware = _nested(Hardware)

    @classmethod
    def load(cls, path: str | Path) -> "Stage":
        path = Path(path)
        stage = _fill(cls, yaml.safe_load(path.read_text()), path.name)
        stage.check()
        return stage

    def check(self) -> None:
        if self.actor.proposer not in ("walk", "written"):
            raise ValueError("actor.proposer must be 'walk' or 'written'")
        for learner in (self.solver, self.proposer):
            if learner.entropy_control not in ("constant", "brake", "thermostat"):
                raise ValueError("entropy_control must be constant, brake or thermostat")
        if len(self.hardware.solver) != len(self.hardware.solver_shares):
            raise ValueError("hardware.solver and hardware.solver_shares differ in length")
