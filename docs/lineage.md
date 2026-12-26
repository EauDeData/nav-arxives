# Lineage of the published models

Checked against launch scripts, logs, and the checksums of the adapter files.

```mermaid
flowchart LR
  Q[Qwen3-VL-4B-Instruct] --> S1["01 main recipe,<br/>warm-up<br/>solver 80"]
  S1 --> S2["02 three photo tools<br/>solver 85"]
  S2 --> S3["03 graph puzzles<br/>solver 110"]
  S3 --> S4["04 fine-tuned CLIP<br/>in the archive<br/>solver 375"]
  S4 --> S5["05 new proposer<br/>solver 100, averaged"]
  S5 --> N([arxives-navigator-lora-4B])
  Q --> P5["05 proposer from scratch<br/>update 139"] --> R([arxives-proposer-lora-4B])
```

| stage | file | starts from | used until | archive |
|---|---|---|---|---|
| 01 | `01_main_warmup.yaml` | untrained | solver 80 | plain CLIP |
| 02 | `02_main.yaml` | 01 at 80 | solver 85 | plain CLIP |
| 03 | `03a_`, `03b_puzzles.yaml` | 02 at 85, new proposer | solver 110 | plain CLIP |
| 04 | `04a_`, `04b_`, `04c_tuned_clip.yaml` | 03 at 110 | solver 375 | fine-tuned CLIP |
| 05 | `05a_`, `05b_final.yaml` | 04 at 375, new proposer | solver 100 (averaged), proposer 139 | fine-tuned CLIP |

Files with a letter are one run whose rules changed on the way. Start them one after the other:
`arxives-train` continues a run that exists.

Between 03 and 04 the archive changes its eyes:

```bash
arxives-clip-finetune --paths configs/paths.yaml --config configs/clip_finetune.yaml --out data/clip_weights.pt
# set clip_weights and a new vectors file in paths.yaml, then
arxives-embed --paths configs/paths.yaml        # and restart arxives-serve
```

## How sure each point is

- Checked by checksum: the navigator is the averaged file of stage 05 at update 100, the proposer the
  file at update 139; the end points of 03 and 04 also match the copies that the next stage used.
- From logs only: the switch from 02 to 03 at solver 85. That checkpoint was deleted later.
- Not certain: the round in stage 03 from which an unfinished walk cost 0.3 (about 102).

## Why a bit-for-bit copy is impossible

- The player and the learners run at the same time. How old the adapter of a round is depends on the
  timing of the machines.
- The original runs drew their random numbers from the clock. `seed` in the stage files fixes only
  the drawing here.
- Runs were stopped and restarted (disk, timers, changes). Each restart forgets the state of the
  optimiser and of the averaged weights.
- The code changed while stages 03 and 04 ran. The stage files have the settings, not every
  intermediate version. In particular stage 03 used other limits for repeated puzzles until round 40
  and other ways to end a walk until round 54.
- The archive is private, and the converters of its collections are not included.

Expect a model of about the same strength, not the same model.

## Known differences from the original scripts

- With several learners, only the first one knew that it started from an adapter, so its learning
  rate was a little higher in the first nine updates. Fixed here.
- The proposer of stage 02 went through 18 more updates in a short run that is left out. The solver
  did not.
- Convergence compares two windows of eight exams.
- The files that actor and learners exchange have other names and fields.
- Photos are read from files. The originals kept some as arrays, resized once more.

`tests/test_parity.py` runs the original functions next to the ones here on the real archive: names,
records, answers, programs, walks, prompts, action parser, whole visits, archive tools, rewards,
credit, loss, entropy control, CLIP baseline and loss, question builder, scorer, adapter merging. All
agree. The archive, encoder and detector ran on a CPU there. Not compared this way: vLLM sampling, and a
whole training, which was not repeated with this package. Changes to the original scripts that were made
after these models are not included, except the thermostat and the shorter turns.
