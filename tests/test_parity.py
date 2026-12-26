"""The package against the scripts that the published adapters were made with.

These tests need the private originals and their archive, so they are skipped everywhere else:

    ARXIVES_ORIGINAL=folder/of/the/scripts pytest tests/test_parity.py

``ARXIVES_ORIGINAL_VECTORS`` names the folder with the vectors of the fine-tuned CLIP.  The test
split of the benchmark is never opened.  A failing test prints positions, not names.
"""

from __future__ import annotations

import collections
import json
import os
import pickle
import random
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch

ORIGINAL = os.environ.get("ARXIVES_ORIGINAL")
VECTORS = os.environ.get("ARXIVES_ORIGINAL_VECTORS")
pytestmark = pytest.mark.skipif(not ORIGINAL, reason="needs the private originals")


def differ(pairs, same=lambda a, b: a == b) -> list[int]:
    """Positions where the two versions do not agree."""
    return [i for i, (a, b) in enumerate(pairs) if not same(a, b)]


def run_source(path: str, until: str, argv: list[str], **given) -> dict:
    """Runs a script up to a marker and returns its names."""
    source = Path(ORIGINAL, path).read_text(encoding="utf-8")
    space, before = dict(given, __name__="original"), sys.argv
    sys.argv = [path, *argv]
    try:
        exec(compile(source[:source.index(until)], path, "exec"), space)
    finally:
        sys.argv = before
    return space


@pytest.fixture(scope="module")
def old(tmp_path_factory):
    sys.path.insert(0, ORIGINAL)
    before = os.getcwd()
    os.chdir(tmp_path_factory.mktemp("cwd"))  # some scripts make folders where they run
    import one_play
    from src import bench, one, one_exam, programs

    world = one_play.World()
    world.ix_of = {n: i for i, n in enumerate(world.E)}.get
    with open(one.D + "one/one.pkl", "rb") as f:
        stored = pickle.load(f)
    graph = programs.Programs(stored["E"], stored["items"], stored["facts"], stored["kinds"],
                              one_play.HUM)
    yield types.SimpleNamespace(play=one_play, bench=bench, one=one, exam=one_exam, world=world,
                                programs=graph, stored=stored)
    os.chdir(before)
    sys.path.remove(ORIGINAL)


@pytest.fixture(scope="module")
def new(old):
    from arxives.data.collection import Collection, Photo
    from arxives.programs.graph import Programs

    stored, photos = old.stored, {}
    for q, x in stored["items"].items():
        photos[q] = Photo(
            text=x["text"], years=tuple(x["y"]), day=tuple(x.get("day") or ("", "")),
            entries=x["e"], people=x["people"], places=x["places"],
            articles=x["e"] if x["src"] == "w" else [], event=x["ev"], split=x["split"],
            source=x["src"])
    texts = json.loads(Path(old.one.D + "ocr.json").read_text(encoding="utf-8"))
    collection = Collection(stored["E"], stored["kinds"], photos, stored["facts"], stored["geo"],
                            set(old.play.HUM), {int(k): v for k, v in texts.items()})
    return types.SimpleNamespace(collection=collection, programs=Programs(collection))


@pytest.fixture(scope="module")
def sample(old):
    """Training photos of every source."""
    rng, by_source = random.Random(5), collections.defaultdict(list)
    for q, x in old.world.items.items():
        if x["split"] == "train":
            by_source[x["src"]].append(q)
    return [q for photos in by_source.values() for q in rng.sample(photos, 1000)]


# ---- names, records, answers -------------------------------------------------------------------
def test_names(old, new):
    from arxives import textnorm

    names = random.Random(0).sample(old.world.E, 30000)
    assert not differ((old.one.nz(n), textnorm.normalise(n)) for n in names)
    assert not differ((old.one.show(n), textnorm.display_name(n)) for n in names)
    assert not differ((old.one.short(n), textnorm.short_name(n)) for n in names)
    assert old.world.ix == new.collection.index


def test_records_and_answers(old, new, sample):
    world, collection, rng = old.world, new.collection, random.Random(1)
    assert not differ((world.truths(q), collection.askable(q)) for q in sample)
    assert not differ((world.record(q), collection.record(q)) for q in sample)
    pairs = []
    for q in sample:
        for kind, truth in world.truths(q):
            answers = [truth, truth.lower() + "!", str(rng.randint(1900, 1990)), "", None,
                       rng.choice(world.E)]
            for answer in answers:
                entry = world.ix.get(old.one.nz(str(answer or "")))
                pairs.append((bool(world.right(kind, truth, answer, entry)),
                              bool(collection.is_right(kind, truth, answer, entry))))
    assert len(pairs) > 10000 and not differ(pairs)


# ---- programs ----------------------------------------------------------------------------------
def test_programs(old, new, sample):
    from arxives.programs.sense import makes_sense

    a, b = old.programs, new.programs
    assert not differ((a.start(q, k), b.start(q, k)) for q in sample
                      for k in ("person", "place", "article"))
    drawn = 0
    for q in sample:
        for depth in (1, 2, 3):
            one = a.draw(q, depth, random.Random(q))
            two = b.draw(q, depth, random.Random(q))
            assert one == two
            if not one:
                continue
            drawn += 1
            start, steps = one["start"], one["steps"]
            assert a.fair(q, start, steps) == b.fair(q, start, steps)
            assert bool(old.bench.sense(a, q, one)) == makes_sense(b, q, two)
            end, trail = a.run(q, start, steps)
            assert (end, trail) == tuple(b.run(q, start, steps))
            assert a.menu(end[:8]) == b.menu(end[:8])
    assert drawn > 2000




@pytest.fixture(scope="module")
def rounds(old):
    """The training script, up to its rewards."""
    return run_source("prog_rl.py", "from vllm import", ["--name", "parity"])


def test_walker(old, new, rounds, sample):
    from arxives.config import Walk
    from arxives.play.loop import Episode
    from arxives.programs.walker import Walker

    choose, finished = random.Random(3), 0
    for n, q in enumerate(sample):
        rounds["rng"] = random.Random(n)
        walker = Walker(new.programs, Walk(), random.Random(n))
        cap, walk = choose.randint(1, 4), choose.randrange(4)
        if not new.programs.start(q, "person") and not new.programs.start(q, "place"):
            continue
        assert rounds["brief"](q, cap) == walker.brief(q, cap)
        x = dict(q=q, task=dict(cap=cap, j=walk), bad=0, out=None)
        episode = Episode(dict(photo=q, cap=cap, walk=walk, text=""), [])
        shown = walker.brief(q, cap)
        for turn in range(8):
            action = random_walk_action(choose, shown)
            text = rounds["walk"](x, action, turn == 7)
            shown = walker.act(episode, action, turn == 7)
            assert (text, x["path"], x["bad"]) == (shown, episode.path, episode.invalid)
            assert x["out"] == episode.outcome
            if episode.outcome:
                finished += 1
                break
    assert finished > 200


def random_walk_action(rng, shown):
    import re

    steps = re.findall(r"([a-z][a-z ]*?) \(\d+\)", shown) or re.findall(
        r"(\w+) in this photo", shown)
    pick = rng.random()
    if pick < 0.05:
        return None
    if pick < 0.1:
        return dict(action="take", step=rng.choice(("is in", "nonsense", "born in (3)")))
    if pick < 0.2:
        return dict(action="undo")
    if pick < 0.45 or not steps:
        return dict(action="finish")
    return dict(action="take", step=rng.choice(steps))


# ---- play --------------------------------------------------------------------------------------
TEXTS = (
    '<action>{"tool":"search","query":"a \\"b\\" c","from":1930,"to":"1939"}</action>',
    'So. <action>{"tool": "open", "entry": "X"}</action> and <action>{"tool":"similar"}</action>',
    '<action>"search","query":"boats","from":1920</action>', '<action>"open": "X"</action>',
    '<action>tool":"answer","entry":"X"}</action>', '{"tool":"answer","entry":"X"}',
    '<action>{"tool":"answer","entry":"..."}</action>', '<action>{"tool":"answer"}</action>',
    '<action>"compare","entries":["A","B"]</action>', '<action>{"tool":"undo"}</action>',
    '<action>{"tool":"compare","entries":["A",1,"B","C","D","E","F"]}</action>',
    '<action>{"tool":"take","step":"born in"}', '<action>{"tool":"fly"}</action>', "", "nothing",
    '<action>[1,2]</action>', '<action>{"tool":5}</action>', '<action>read_text</action>',
    '<action>{"tool":"like","query":""}</action>', '<action>{"tool":"part","part":"hat"}</action>',
    '<action>{"tool":"propose","question":"Who?"}</action>', "<action></action>",
    '<action>{"tool":"find","entry":"A","other":null}</action>',
)


def test_actions_and_prompts(old):
    from arxives.play.actions import parse_action
    from arxives.play.prompts import SOLVE, WALK, WRITE, system_prompt

    rng, noisy = random.Random(4), list(TEXTS)
    for _ in range(20000):  # damaged texts
        text = list(rng.choice(TEXTS))
        for _ in range(rng.randint(1, 4)):
            if text:
                i = rng.randrange(len(text))
                text[i:i + 1] = rng.choice(("", '"', "}", "{", " ", "tool", text[i] * 2))
        noisy.append("".join(text))
    bad = differ((old.play.parse(t), parse_action(t)) for t in noisy)
    assert not bad, [noisy[i] for i in bad[:3]]
    for old_role, role in (("solve", SOLVE), ("make", WRITE), ("prog", WALK)):
        for seed in range(20):
            assert (old.play.system(old_role, random.Random(seed))
                    == system_prompt(role, random.Random(seed)))


def scripted(rng, names):
    """Plausible, bad and repeated actions; both versions get the same texts."""
    def write():
        a, b = rng.choice(names), rng.choice(names)
        action = rng.choice((
            dict(tool="similar"), dict(tool="like", query=a), dict(tool="open", entry=a),
            dict(tool="open", entry=a), dict(tool="find", entry=a, other=b),
            dict(tool="search", query=a, **{"from": 1930, "to": 1960}),
            dict(tool="compare", entries=[a, b]), dict(tool="read_text"), dict(tool="zz"),
            dict(tool="answer", entry=a)))
        return "I look. <action>" + json.dumps(action, ensure_ascii=False) + "</action>"
    return write


def test_loop_and_reward(old, new, rounds, sample, archives):
    """Whole visits: messages, actions, flags, answers and rewards."""
    from arxives.play.loop import Player
    from arxives.rl.rewards import navigator_rewards

    rng, tasks = random.Random(6), []
    for q in sample[::25]:
        program = old.programs.draw(q, 2, rng)
        if program:
            _, trail = old.programs.run(q, program["start"], program["steps"])
            tasks.append(dict(q=q, kind="program", truth=program["truth"], text="Question: x",
                              trail=[[old.world.E[e] for e in t] for t in trail[:-1]]))
        for kind, truth in old.world.truths(q)[:2]:
            tasks.append(dict(q=q, kind=kind, truth=[truth], text="Question: y"))
    names = {n: [*t["truth"], *sum(t.get("trail", []), []), "nobody at all", "1950"]
             for n, t in enumerate(tasks)}
    book = {}

    def text_of(n, turn):
        if (n, turn) not in book:
            book[n, turn] = scripted(random.Random(n * 100 + turn // 2 * 2), names[n])()
        return book[n, turn]

    where = {id(t): n for n, t in enumerate(tasks)}
    old.play.ask = lambda requests, ports: archives.old.step(requests)
    old.world.img = lambda q: None
    first = old.play.play(
        lambda live, images: [text_of(where[id(x["task"])], len(x["acts"])) for x in live],
        old.world, tasks, "solve", None, 8, random.Random(7))
    mine = [dict(t, photo=t["q"]) for t in tasks]
    where_mine = {id(t): n for n, t in enumerate(mine)}
    player = Player(archives.new.step, lambda q: None, wave=152)
    second = player.play(
        lambda live, images: [text_of(where_mine[id(e.task)], len(e.actions)) for e in live],
        mine, rng=random.Random(7))
    assert len(first) == len(second) > 100
    for x, e in zip(first, second):
        assert x["msgs"] == e.messages
        assert (x["acts"], x["out"], x["eid"]) == (e.actions, e.outcome, e.entry)
        assert (x["bad"], x["reps"], x["hit"]) == (e.invalid, e.repeated_turns, e.came_up)
        for right in (True, False):
            assert np.allclose(rounds["solver_reward"](x, right), navigator_rewards(e, right),
                               atol=1e-12)
    assert any(e.came_up is not None for e in second) and any(e.repeated_turns for e in second)


# ---- archive -----------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def archives(old, new):
    """Both archives in memory with the same vectors, encoder and detector, on the CPU."""
    from arxives.archive.archive import Archive
    from arxives.archive.vectors import Vectors
    from arxives.archive.words import WordIndex

    if VECTORS:
        os.environ["CLIP_FT"] = VECTORS
    first = old.one.One("cpu")
    ids = torch.tensor(sorted(first.row, key=first.row.get))
    encoder = types.SimpleNamespace(
        text=first.enc_text, images=first.enc_image,
        names=lambda names: first.enc_text([f"A picture of {n}" for n in names]))
    vectors = Vectors(ids=ids, photos=first.Q, names=first.N.cpu())
    second = Archive(new.collection, vectors, WordIndex(old.one.D + "one/words.db"), encoder,
                     first.detect, first.image, device="cpu")
    return types.SimpleNamespace(old=first, new=second)


def same_result(a, b) -> bool:
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(
            same_result(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(map(same_result, a, b))
    return a == b


def test_archive(old, archives, sample):
    """Every tool, on photos of every source."""
    rng, world, requests = random.Random(8), old.world, []
    for n, q in enumerate(sample[::125]):  # the big models are slow on a CPU
        x = world.items[q]
        names = [world.E[e] for e in x["e"][:2]] or ["Paris"]
        other = world.E[rng.choice(world.items[rng.choice(sample)]["e"] or [0])]
        requests += [
            dict(action="similar"), dict(action="similar", query="a crowd in the street"),
            dict(action="similar", part=("face", "hat")[n % 2]) if n % 4 < 2 else
            dict(action="similar"),
            dict(action="search", query=x["text"][:150] or "x"),
            {"action": "search", "query": names[0], "from": 1930, "to": 1960},
            dict(action="open", entry=names[0]), dict(action="open", entry="Zzyzx Qwfp"),
            dict(action="open", entry=other), dict(action="answer", entry=names[-1]),
            dict(action="find", entry=names[0], other=names[-1]),
            dict(action="find", entry=names[0], other=other),
            dict(action="compare", entries=[names[0], other, "nobody"]),
            dict(action="read_text"), dict(action="zz"), dict(action="find", entry=names[0]),
        ]
        for request in requests[-15:]:
            request["photo"] = q
    first, second = archives.old.step(requests), archives.new.step(requests)
    bad = differ(zip(first, second), same_result)
    assert not bad, collections.Counter(requests[i]["action"] for i in bad)
    assert sum("error" not in r for r in first) > 0.6 * len(first)


# ---- CLIP --------------------------------------------------------------------------------------
@pytest.mark.skipif(not VECTORS, reason="needs the vectors of the fine-tuned CLIP")
def test_clip_baseline(old, new):
    """The same answers to all practice and validation questions."""
    from arxives.archive.vectors import Vectors
    from arxives.clip.baseline import CHOSEN, ClipBaseline

    source = Path(ORIGINAL, "one_clip.py").read_text(encoding="utf-8")
    source = source.replace("dv = 'cuda'", "dv = 'cpu'")
    source = source[:source.index("B = max(")]
    source = source.replace("LAST[x['q'], x['kind']] = bool(r and r[0])",
                            "LAST[x['q'], x['kind']] = bool(r and r[0]); FIRST[x['q']] = g[:1]")
    space, before = dict(__name__="original", FIRST={}), sys.argv
    sys.argv = ["one_clip.py", VECTORS + "/all.pt"]
    try:
        exec(compile(source, "one_clip.py", "exec"), space)
    finally:
        sys.argv = before
    stored = torch.load(VECTORS + "/all.pt")
    baseline = ClipBaseline(new.collection, Vectors(
        ids=stored["ids"], photos=stored["V"], names=stored["N"]), device="cpu")
    weight, temperature = CHOSEN
    from arxives.bench.score import is_right

    for name in ("dev", "val"):
        space["FIRST"].clear()
        share, n, _ = space["run"](name, weight, temperature, 50)
        questions = json.loads(Path(old.one.D, f"one/exam_{name}.json").read_text("utf-8"))
        questions = [dict(x, photo=x["q"]) for x in questions if x["q"] in space["row"]]
        mine = [baseline.single(x) for x in questions]
        theirs = [(space["FIRST"][x["q"]] or [None])[0] for x in questions]
        assert len(questions) == n and not differ(zip(theirs, mine))
        right = np.mean([is_right(new.collection, x, a) for x, a in zip(questions, mine)])
        assert right == pytest.approx(share)


def test_clip_loss():
    from arxives.clip.finetune import contrastive_loss

    source = Path(ORIGINAL, "one_clip_ft.py").read_text(encoding="utf-8").splitlines()
    ce = next(line.strip() for line in source if line.strip().startswith("def ce("))
    line = next(line.strip() for line in source if line.strip().startswith("a1 = s * v @ t.T"))
    line = line[:line.index("loss.backward()")]
    torch.manual_seed(0)
    v, t, n = (torch.nn.functional.normalize(torch.randn(24, 8), dim=1) for _ in range(3))
    hn = torch.rand(24) > 0.3
    pos = (torch.eye(24).bool() | (torch.rand(24, 24) > 0.9)) & hn[None]
    same = torch.eye(24).bool()
    same[0, 1] = same[1, 0] = True
    space = dict(torch=torch, s=torch.tensor(50.0), v=v, t=t, n=n, hn=hn, pos=pos, same=same)
    exec(ce + "\n" + line, space)
    mine = contrastive_loss(v, t, n, space["s"], same, pos, hn)
    assert float(mine) == pytest.approx(float(space["loss"]), rel=1e-6)


# ---- learning ----------------------------------------------------------------------------------
def learner_source() -> str:
    return Path(ORIGINAL, "archive_rl.py").read_text(encoding="utf-8")


def test_credit():
    from arxives.rl import credit

    source = learner_source()
    begin = source.index("d = torch.load(F_[0]);") + len("d = torch.load(F_[0]);")
    end = source.index("T = T + [dict(x, adv=")
    block = source[begin:end].strip()
    head, rest = block.split("\n", 1)
    import textwrap

    code = head.strip() + "\n" + textwrap.dedent(" " * 8 + rest.lstrip())
    rng = random.Random(9)
    rewards = [[rng.choice((-0.01, 0.14, 0.19, 0.99)) for _ in range(rng.randint(1, 8))]
               for _ in range(64)]
    rewards[8:16] = [[-0.01, 0.99]] * 8  # nothing to learn
    attempts = []
    for r in rewards:
        written = [0] * 5
        for _ in r:
            written += [1] * rng.randint(1, 6) + [0] * rng.randint(1, 4)
        attempts.append(dict(msk=written))
    space = dict(d=dict(G=8, T=attempts, R=rewards, keep=None), np=np,
                 a=types.SimpleNamespace(one=1))
    exec(code, space)
    turns = credit.turn_advantages(rewards, 8)
    scale = credit.spread(turns)
    for x, values in zip(attempts, turns):
        assert np.allclose(x["adv"], credit.per_token(values, x["msk"], scale), atol=1e-9)


def test_loss():
    from arxives.rl.learner import policy_loss

    source = learner_source()
    begin = source.index("r = (lp - old_lp)")
    line = source[begin:source.index("loss.backward()", begin)]
    torch.manual_seed(1)
    logits, chosen = torch.randn(40, 30), torch.randint(0, 30, (40,))
    old_logprobs = logits.log_softmax(-1).gather(1, chosen[:, None])[:, 0] + torch.randn(40) / 3
    advantage = torch.randn(40)
    for keep in (None, True):
        lg = logits.float().log_softmax(-1)
        lp = lg.gather(1, chosen[:, None])[:, 0]
        space = dict(torch=torch, lp=lp, old_lp=old_logprobs, adv=advantage[None], N=77,
                     mk=torch.ones(1, 40).bool(), d=dict(keep=keep), ent=0.03,
                     H_=-(lg.exp() * lg).sum(-1), own=torch.ones(40).bool())
        exec(line, space)
        loss, stats = policy_loss(logits, chosen, old_logprobs, advantage, 77, 0.03, bool(keep))
        assert float(loss) == pytest.approx(float(space["loss"]), rel=1e-5)
        assert stats["kl"] == pytest.approx(float((old_logprobs - lp).sum()) / 77, abs=1e-6)


def test_entropy_control():
    from arxives.rl.credit import EntropyBonus

    bonus, space = EntropyBonus(0.01, "thermostat"), dict(a=types.SimpleNamespace(ent=0.01))
    source = learner_source()
    first = next(x for x in source.splitlines() if x.strip().startswith("ent = a.ent")).strip()
    second = next(x for x in source.splitlines()
                  if x.strip().startswith("last_nll = ")).strip()
    for surprise in (0.1, 0.5, 3.0, 0.05, 0.2, 0.15):
        exec(first, space)
        assert bonus.current() == pytest.approx(space["ent"])
        space.update(turn=0, st=dict(nll=surprise))
        exec(second, space)
        bonus.observe(surprise)


# ---- benchmark ---------------------------------------------------------------------------------
def test_single_questions(old, new):
    """The builder makes the practice and validation questions again, exactly."""
    from arxives.bench.build import SINGLE, single_questions

    for name, split in (("dev", "practice"), ("val", "val")):
        theirs = json.loads(Path(old.one.D, f"one/exam_{name}.json").read_text("utf-8"))
        mine = single_questions(new.collection, split, *SINGLE[split])
        keys = ("kind", "truth", "question")
        assert [(x["q"], x["src"], *(x[k] for k in keys)) for x in theirs] == [
            (x["photo"], x["source"], *(x[k] for k in keys)) for x in mine]


def test_step_questions(old, new):
    from arxives.bench.build import step_questions

    practice = json.loads(Path(old.one.D, "one/exam_dev.json").read_text("utf-8"))
    events = new.collection.events(x["q"] for x in practice)
    for split, n, seed in (("practice", 40, 1), ("val", 40, 2)):
        theirs = old.bench.chains(old.world, old.programs, split, n, seed)
        mine = step_questions(new.collection, new.programs, split, n, seed, events)
        assert len(theirs) == len(mine) > n
        for a, b in zip(theirs, mine):
            assert (a["q"], a["src"]) == (b["photo"], b["source"])
            assert all(a[k] == b[k] for k in ("start", "steps", "truth", "question", "depth"))


def test_scorer(old, new):
    from arxives.bench import score

    path = Path(old.bench.D, "one/bench/steps_practice.json")
    questions = [dict(x, photo=x["q"], source=x["src"])
                 for x in json.loads(path.read_text(encoding="utf-8"))]
    rng, given = random.Random(2), []
    for _ in range(2):
        given.append([dict(id=x["id"], answer=x["truth"][0] if rng.random() < 0.4 else
                           rng.choice(old.world.E)) for x in questions])
    results, theirs = [score.score(new.collection, questions, g) for g in given], []
    groups = [old.world.items[x["q"]]["ev"] for x in questions]
    for g, result in zip(given, results):
        right = np.array([old.bench.right(old.world, x, a["answer"])
                          for x, a in zip(questions, g)], float)
        theirs.append(right)
        assert np.array_equal(right, result["right"])
        assert np.allclose(old.bench.boot(right, groups), result["interval"])
    both = score.compare(*results)
    assert np.allclose(old.bench.boot(theirs[0] - theirs[1], groups), both["interval"])


def test_merge(tmp_path):
    import subprocess

    from safetensors.torch import load_file, save_file

    from arxives.tools.merge_lora import merge

    folders = []
    for i in range(3):
        torch.manual_seed(i)
        folder = tmp_path / str(i)
        folder.mkdir()
        (folder / "adapter_config.json").write_text("{}")
        save_file({"m.lora_A.weight": torch.randn(4, 12), "m.lora_B.weight": torch.randn(10, 4)},
                  folder / "adapter_model.safetensors")
        folders.append(str(folder))
    subprocess.run([sys.executable, str(Path(ORIGINAL, "merge_lora.py")),
                    str(tmp_path / "theirs"), *folders], check=True, capture_output=True)
    a = load_file(tmp_path / "theirs" / "adapter_model.safetensors")
    b, _ = merge([load_file(Path(f, "adapter_model.safetensors")) for f in folders])
    assert torch.allclose(a["m.lora_B.weight"] @ a["m.lora_A.weight"],
                          b["m.lora_B.weight"] @ b["m.lora_A.weight"], atol=1e-5)
