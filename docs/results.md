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
| **arxives-navigator-lora-4B** | 37.1 | – |

- **The clean result** is that of the main recipe: 36.7 against 33.5, +3.2 points, 95% interval 1.4 to
  5.0. It is one training run, so the interval does not cover the luck of training.
- **Where it wins**: in naming people, above all people in film photos (47 against 6). Without the questions
  about film people the gain is +1.4 points, 95% interval -0.4 to 3.1, which is not a clear win. Places,
  years and Wikipedia articles are ties.
- **The navigator's 37.1 was picked**: it is the best practice exam of its run (35.3, 35.1, 36.4, 36.2,
  **37.1**, 35.3). Repeats of the exam gave 36.4 and
  37.2. It has not played validation, so no gain is claimed.

## Steps

| system | practice (145) |
|---|---|
| fine-tuned CLIP, direct | 0.7 |
| fine-tuned CLIP, told the true chain | 22.1 |
| untrained Qwen3-VL-4B with the archive | 4.8 |
| main recipe, update 316 | 4.1 |
| stage 03, update 110 | 19.3 |
| **arxives-navigator-lora-4B** | 31.7 (2 steps 39.0, 3 steps 15.6) |

With 145 questions the uncertainty is large: 24.1 to 39.3 for the navigator (95%). It was not chosen on
this track, but it was trained on questions of the same form.

Another exam follows the training: 180 random puzzles, 34 of which cannot be solved over shown links.
The navigator has 30.0 there.

## Proposer

There is no benchmark for it. In its last updates 70 to 75% of its walks ended in a valid puzzle and
about 15% of the puzzles were solved about half the time. These are training figures.

## Limits

- "Right" means right according to the archive. Its records and links have mistakes and gaps.
- Questions come from templates. Free questions of people were not tested.
- Three-step questions about films are rare (six in validation, five in test).
- One archive, one base model, one training run.
