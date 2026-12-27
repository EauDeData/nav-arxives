# Results

On our private archive. Percent right; "–" means not measured. The test split has never been played.

## Single questions

| system | practice (780) | validation (2,262) |
|---|---|---|
| CLIP (DFN5B ViT-H/14) with votes | 26.4 | 30.3 |
| the same, fine-tuned on the archive | 27.6 | 33.5 |
| untrained Qwen3-VL-4B with the archive | 9.4 | – |
| main recipe, update 316 (not an ancestor) | 34.5 | 36.7 |
| stage 03, update 110 | 34.0 | – |
| **arxives-navigator-lora-4B** | 37.1 | **39.6** |

- **The navigator beats fine-tuned CLIP**: 39.6 against 33.5 on validation, +6.1 points, 95% interval 4.4
  to 7.7. It played this exam once (27 December 2026).
- **An earlier, separate training run won too**: the main recipe has 36.7, +3.2 points, 1.4 to 5.0. It is
  not an ancestor of the navigator. The two runs used different recipes, so this is no exact repeat.
- **The target was 45** and it was not reached.
- **How the navigator was chosen**: it is the best practice exam of its run (35.3, 35.1, 36.4, 36.2, **37.1**,
  35.3; repeats gave 36.4 and 37.2). Its practice score is therefore too kind. Validation played no part in the choice.

Validation by kind of question:

| | questions | fine-tuned CLIP | navigator |
|---|---|---|---|
| a person, archive photos | 500 | 28.6 | 32.2 |
| a person, film photos | 102 | 5.9 | 46.1 |
| the place | 500 | 42.8 | 49.8 |
| the year, archive photos | 500 | **55.6** | 53.2 |
| the year, film photos | 160 | 20.6 | 35.0 |
| the Wikipedia article | 500 | 16.8 | 23.2 |

Without the questions about film people the gain is +4.4 points (2.9 to 6.1). CLIP keeps a small lead on
the years of archive photos. The right answer comes up on the navigator's screen in 65% of the questions,
and it then picks it in 59% of the cases: choosing is its weak spot.

## Steps

Chains of two or three links that start at the photo.

| system | practice (145) | validation (438) |
|---|---|---|
| fine-tuned CLIP, direct | 0.7 | 0.0 |
| fine-tuned CLIP, told the true chain | 22.1 | 27.6 |
| untrained Qwen3-VL-4B with the archive | 4.8 | – |
| main recipe, update 316 | 4.1 | – |
| stage 03, update 110 | 19.3 | – |
| **arxives-navigator-lora-4B** | 31.7 | **39.5** (2 steps 44.2, 3 steps 30.7) |

On validation the navigator is 11.9 points above fine-tuned CLIP that is told the true chain (95% interval
7.5 to 16.2). The navigator is never told the chain.

The navigator was not chosen on this track, but it was trained on questions of the same form.

Another exam follows the training: 180 random puzzles, 34 of which cannot be solved over shown links.
The navigator has 30.0 there.

## What did not help

Attempts to improve the navigator, all on the practice exam (it has 37.2 there; noise is about one point):

| attempt | single, practice |
|---|---|
| vote over eight tries (earlier checkpoint) | 36.3 |
| average of three / five adapters | 36.0 / 35.3 |
| longer training, with corrected answers mixed in | 34.7 after 72 rounds |
| imitation of 14,000 good and corrected visits, two learning rates | 33.5 / 33.8, stopped half-way |
| 100 plain questions per round instead of 20 | 37.2 after 20 rounds; 34.6 after 29, with restarts that did harm |
| the same, and siblings seen earlier on the path also count as right | 36.3 after 20 rounds, 35.3 after 30 |

Even when any of eight tries may be right, an earlier checkpoint has only 40.8. More training of this kind is
unlikely to reach 45.

## Proposer

There is no benchmark for it. In its last updates 70 to 75% of its walks ended in a valid puzzle and
about 15% of the puzzles were solved about half the time. These are training figures.

## Limits

- "Right" means right according to the archive. Its records and links have mistakes and gaps.
- Questions come from templates. Free questions of people were not tested.
- Three-step questions about films are rare (six in validation, five in test).
- One archive, one base model, and one training run per recipe: the intervals do not cover the luck of training.
