# Benchmark

## Tracks and splits

| | practice | validation | test |
|---|---|---|---|
| **single**: who, where, when, which article | 780 | 2,262 | 2,311 |
| **steps**: chains of two or three facts from the photo | 145 | 438 | 540 |

An event is in one split only. An answer appears at most three times (years twelve), so that famous
names do not decide. In *steps* no form of question is more than a few percent of a track, every step
has to make sense for the entry it leaves, and every link has to be shown on its page.

**The question files are not included**, because they point to private photos. The builder is:
`arxives-bench-build` makes a benchmark of the same shape from your archive. It keeps files that exist.
On our archive it gives back our *single* questions exactly. Our *steps* files were filtered once more
by hand-written checks after building, so a new build has other questions.

```json
{"id": "steps_val_0007", "photo": 123, "source": "main", "kind": "program", "question": "...",
 "truth": ["..."], "start": "person", "steps": ["cast of", "director"], "depth": 2}
```

`kind` is `person`, `place`, `year`, `article` or `program`; the last three fields are for steps.
Answers: `[{"id": "steps_val_0007", "answer": "..."}]`.

## Rules

1. The system gets the photo, the question and the archive. Not allowed: the photo's description, file
   name, collection, or true links; other sources; the hidden photos of its event and near-copies.
2. At most eight actions, the answer included; no sampling; one run; the last weights of a training,
   not the best ones on this split.
3. An answer is right if it names an accepted entry. Years may be off by one.
4. **Practice** may be used at will. **Validation** is played once per finished system. **Test** is
   sealed: once per frozen method, after a written decision. The code refuses it without
   `ARXIVES_OPEN_TEST=yes`.
5. Report the 95% interval. It draws whole events again. Compare systems pair by pair:
   `arxives-score ... MINE.json OTHER.json`.
6. A gain counts only over CLIP that was fine-tuned on the same archive.

## Baselines

- `arxives-clip-baseline --track single`: photo against names, plus the votes of the 50 most similar
  photos. It is told the kind of answer. Its two settings are chosen on practice.
- `--track steps` gives two: *direct* answers with the best name; *told* gets the true chain of steps
  and only has to recognise the start. *Told* is a generous reference, not a fair rival.
- `arxives-play` without `--adapter`: the untrained model. `--blind`: without the archive.
