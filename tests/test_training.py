"""One whole round on a CPU: the actor plays, a tiny random model learns from it."""

import json
import random
from pathlib import Path

import pytest
import torch
from helpers import RandomEngine

from arxives.bench import build
from arxives.config import Actor as ActorOptions
from arxives.config import Hardware, Learner, Paths, Stage, Stop
from arxives.play.loop import Player
from arxives.programs.graph import Programs
from arxives.rl import launch, runs
from arxives.rl.actor import Actor, converged
from arxives.rl.tasks import Replay

CONFIGS = Path(__file__).parents[1] / "configs"


def some_puzzles(toy, n=5):
    programs, rng, out = Programs(toy.collection), random.Random(0), []
    for q in toy.collection.photos:
        puzzle = programs.draw(q, 1, rng)
        if puzzle and len(out) < n:
            out.append(dict(puzzle, photo=q, source="town", kind="program", depth=1))
    return out


def make_actor(toy, folder, **options):
    settings = dict(questions=3, built_puzzles=2, proposer_photos=2, attempts=4, exam_every=2)
    stage = Stage("toy", actor=ActorOptions(**{**settings, **options}), stop=Stop(rounds=3))
    exam = build.single_questions(toy.collection, "practice", 3, 3)
    player = Player(toy.archive.step, toy.reader, combined_similar=stage.actor.combined_similar)
    puzzles = some_puzzles(toy) if stage.actor.proposer == "walk" else None
    return Actor(stage, toy.collection, player, RandomEngine(5), folder, exam, puzzles, seed=0)


def test_rounds_of_the_walking_proposer(toy, tmp_path):
    actor = make_actor(toy, tmp_path)
    actor._wait_for_learners = lambda: None
    actor.run()
    assert runs.finished(tmp_path)["reason"] == "stopped"
    log = runs.read_log(tmp_path, "play")
    assert [line["k"] for line in log] == [1, 2, 3]
    assert len(runs.read_log(tmp_path, "exam")) == 2
    assert len(runs.read_log(tmp_path, "exam_puzzles")) == 2
    for role in runs.ROLES:
        assert len(runs.rolls(tmp_path / role)) == 3
        for path in runs.rolls(tmp_path / role):
            roll = torch.load(path, weights_only=True)
            assert roll["group"] == 4 and len(roll["attempts"]) % 4 == 0
            assert len(roll["attempts"]) == len(roll["rewards"])
    assert len(roll["attempts"]) == 8
    assert json.loads((tmp_path / "limit.json").read_text()) == dict(limit=2)
    runs.clean(tmp_path)
    assert not runs.rolls(tmp_path / runs.SOLVER) and runs.finished(tmp_path) is None


def test_rounds_of_the_first_recipe(toy, tmp_path):
    actor = make_actor(toy, tmp_path, proposer="written", combined_similar=True, warm_rounds=1,
                       built_puzzles=0, replay_share=0.0)
    actor.play_round()
    warm = torch.load(runs.rolls(tmp_path / runs.SOLVER)[0], weights_only=True)
    assert warm["imitate"] and not runs.rolls(tmp_path / runs.PROPOSER)
    actor.play_round()
    assert len(runs.rolls(tmp_path / runs.PROPOSER)) == 1
    assert runs.read_log(tmp_path, "play")[1]["valid"] > 0


def test_half_solved_tasks_return():
    replay, task = Replay(), dict(text="q", photo=1, kind="person", walk_index=3)
    replay.update(task, 0.5)
    replay.update(task, 0.25)
    assert list(replay.tasks) == [dict(text="q", photo=1, kind="person")]
    replay.update(task, 1.0)
    assert not replay.tasks


def test_convergence():
    assert not converged([0.3] * 15, 8)
    assert converged([0.3] * 16, 8)
    assert not converged([0.3] * 8 + [0.31] * 8, 8)


def tiny_model():
    transformers = pytest.importorskip("transformers")
    pytest.importorskip("peft")
    config = transformers.Qwen3VLConfig(
        text_config=dict(hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                         num_attention_heads=2, num_key_value_heads=2, head_dim=16,
                         vocab_size=151700, pad_token_id=151643,
                         rope_parameters=dict(rope_type="default", rope_theta=10000.0,
                                              mrope_section=[4, 2, 2])),
        vision_config=dict(depth=2, hidden_size=32, intermediate_size=64, num_heads=2,
                           out_hidden_size=32, deepstack_visual_indexes=[0]))
    torch.manual_seed(0)
    return transformers.Qwen3VLForConditionalGeneration(config).to(torch.bfloat16)


@pytest.mark.parametrize("passes, ema", [(1, 0.0), (2, 0.95)])
def test_the_learner_learns(toy, tmp_path, passes, ema):
    base = tiny_model()
    from peft import LoraConfig, get_peft_model
    from transformers import Qwen2VLImageProcessor

    from arxives.rl.learner import TARGETS, RoleLearner

    actor = make_actor(toy, tmp_path, proposer_photos=0, built_puzzles=0, questions=4)
    actor.play_round()
    path = runs.rolls(tmp_path / runs.SOLVER)[0]
    model = get_peft_model(base, LoraConfig(r=4, lora_alpha=4, target_modules=TARGETS))
    options = Learner(rank=4, lr=1e-2, passes=passes, ema=ema, max_kl=9, checkpointing=False)
    learner = RoleLearner(model, Qwen2VLImageProcessor(patch_size=16, merge_size=2), toy.reader,
                          options, tmp_path / runs.SOLVER)
    before = [p.detach().clone() for p in learner.weights]
    runs.finish(tmp_path, "stopped")
    figures = [learner.learn(torch.load(path, weights_only=True)) for _ in range(3)]
    assert learner.step == 3 and figures[0]["grad"] > 0 and figures[0]["tokens"] > 0
    assert any((a != b).any() for a, b in zip(before, learner.weights))
    learner.save()
    names = {p.name for p in (tmp_path / runs.SOLVER).glob("*_3")}
    assert names == ({"lora_3", "ema_3"} if ema else {"lora_3"})
    learner.run()  # the run is over: nothing more is learned
    assert learner.step == 3


def test_all_stage_files_can_be_read():
    files = sorted((CONFIGS / "stages").glob("*.yaml"))
    assert len(files) >= 6
    for path in files:
        Stage.load(path)


def test_unknown_settings_are_refused(tmp_path):
    (tmp_path / "s.yaml").write_text("run: x\nactor: {qestions: 3}\n")
    with pytest.raises(ValueError, match="qestions"):
        Stage.load(tmp_path / "s.yaml")


def test_launch_commands():
    stage = Stage("x", hardware=Hardware(actor=3, solver=[0, 1], solver_shares=[2, 1], proposer=2))
    found = launch.commands(stage, "p.yaml", "s.yaml", attempt=1)
    assert [name for name, _, _ in found] == ["solver0", "solver1", "proposer", "actor"]
    assert found[1][2]["RANK"] == "1" and found[1][2]["MASTER_PORT"] == "29951"
    assert found[3][2]["CUDA_VISIBLE_DEVICES"] == "3"


def test_paths_are_relative_to_their_file(tmp_path):
    (tmp_path / "paths.yaml").write_text(
        "collection: c.pkl\nimages: im\nvectors: v.pt\nword_index: w.db\nbench: /abs/b\n")
    paths = Paths.load(tmp_path / "paths.yaml")
    assert paths.collection == str(tmp_path / "c.pkl") and paths.bench == "/abs/b"
