# arxives-proposer-lora-4B

LoRA adapter (rank 128, language model only) for `Qwen/Qwen3-VL-4B-Instruct`. It invents research
puzzles: starting from what a photo shows it walks over the facts of an archive, and the path becomes a
question whose answer is known.

- **Origin:** stage 05 of [the lineage](../docs/lineage.md), proposer update 139, trained from scratch in
  that stage. From round 112 on, sampling was shorter and used `min_p` .02.
- **Trained with:** reinforcement learning. It is paid for valid, new puzzles that the navigator of that
  moment solved about half of the time and could not guess.
- **Use:** `arxives-record`, or as the start of a training. The walk is played with
  `arxives.programs.walker`.

**Figures from training, not from a benchmark:** 70 to 75% of the walks end in a valid puzzle; about 15%
of the puzzles are solved about half the time.

**Limits**
- What is a good puzzle depends on the navigator it was trained against.
- Puzzles are chains of facts in template language. They are right according to the archive, which has
  mistakes.
- It prefers some kinds of steps.

**Licence:** not decided for the weights, which are not published. Base model and training data have their own terms, see
[third_party](../docs/third_party.md).
