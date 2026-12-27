# arxives-navigator-lora-4B

LoRA adapter (rank 128, language model only) for `Qwen/Qwen3-VL-4B-Instruct`. It gets a photo and a
question, uses a photo archive in at most eight actions, and answers with a name, place or year.

- **Origin:** stage 05 of [the lineage](../docs/lineage.md), solver update 100, averaged weights (decay
  .95). Stages 01 to 04 come before it.
- **Trained with:** reinforcement learning on plain questions, puzzles from the archive's graph, and
  puzzles of the proposer, in an archive of about a million described photos.
- **Use:** with this repository's prompt, loop and archive. The adapter alone knows no archive.
  `scripts/serve_navigator.sh`, then `arxives-web` or `arxives-play`. vLLM needs `--max-lora-rank 128`.

**Results** (test, played once): 41.3% of 2,311 single questions right, against 33.7% for fine-tuned CLIP
(+7.6 points, 95% interval 6.1 to 9.2). On 540 questions of two and three steps: 38.1%, against 26.3% for
fine-tuned CLIP that is told the true chain. The checkpoint was picked on the practice exam, before validation
and test were played. See [results](../docs/results.md).

**Limits**
- About six of ten answers are wrong. Do not use them as facts, and never to identify unknown or private
  people: it names whom the archive makes likely.
- It learned template questions about one archive, in the languages of its records. Requests without a
  photo and free conversation are outside its training.
- It takes over mistakes and gaps of the archive.

**Licence:** not decided for the weights, which are not published. Base model and training data have their own terms, see
[third_party](../docs/third_party.md).
