# nav-arxives

A 4-billion-parameter vision-language model learns to **use a photo archive**: it gets a photo and a
question, searches, opens pages, follows facts, and answers. A second model **invents the puzzles**
it learns from.

| model | what it does | origin |
|---|---|---|
| `arxives-navigator-lora-4B` | uses the archive and answers | solver update 100 of the last stage, averaged weights |
| `arxives-proposer-lora-4B` | invents the puzzles | proposer update 139 of the last stage |

Both are LoRA adapters (rank 128) on `Qwen/Qwen3-VL-4B-Instruct`. This repository holds the code to
train them, the archive they work in, the benchmark, a website to use and watch them, and the tool
that films them. **Not included:** the weights, the training archive (its photos and descriptions
are not ours to give), and the benchmark's question files.

**[Project page](https://amolina.cat/nav-arxives/) with [sixteen films](docs/videos)** of real puzzles and attempts.

![The website: the archive on the right, the steps on the left](docs/images/website.png)
<sub>A real run of `arxives-navigator-lora-4B` on the mock archive, on a demo question made for it (not
a benchmark result). It takes a detour and gets there with its last action. Photos: Wikimedia Commons,
see [mock_archive/ATTRIBUTION.md](mock_archive/ATTRIBUTION.md).</sub>

```mermaid
flowchart LR
  subgraph play [Actor: one vLLM, two adapters]
    P["Proposer<br/>walks over the graph"] -- "puzzle = the path,<br/>answer = where it ends" --> N["Navigator<br/>8 attempts per question"]
  end
  N <-- "similar, part, like, search,<br/>open, find, compare, read_text" --> A[("Archive<br/>CLIP vectors, words, facts")]
  P <-- "take a step, undo, finish" --> A
  N -- "right? on the way?" --> LN[Navigator's learners]
  P -- "solved about half the time?" --> LP[Proposer's learner]
  LN -- "new adapter" --> N
  LP -- "new adapter" --> P
```

## Try it in five minutes (no GPU)

The [mock archive](mock_archive) is a small part of Wikidata: 85 entries, 72 photos and 8 demo
questions, all public.

```bash
pip install -e ".[archive,test]"
scripts/demo.sh              # http://127.0.0.1:8790; the first start downloads two models, about 1.2 GB
```

You can browse it by hand: photos like yours, photo plus words, a part of the photo, search, pages,
two entries together, candidates side by side. To let the model do it, on a machine with a GPU:

```bash
pip install vllm==0.35.0
scripts/serve_navigator.sh path/to/arxives-navigator-lora-4B    # an endpoint on port 8000
```

Type a request, choose a photo, press **Ask**, and watch. Any OpenAI-compatible endpoint works; see
[docs/website.md](docs/website.md).

> **The website and the archive server have no login.** They listen on your machine only. Do not
> open a private archive to a network with them. A remote model endpoint receives the photo and the
> texts of the pages: use a local one for a private archive.

## Recreate the models

You need your own archive in a [simple format](docs/data_format.md) and four or five GPUs (ours
had 46 to 96 GB of memory; one of them runs the archive).

```bash
pip install -r requirements/train.txt && pip install -e .
cp configs/paths.example.yaml configs/paths.yaml                      # and fill it in

arxives-build data/my_archive --out data/archive.pkl                  # 1  the collection
arxives-bench-build --paths configs/paths.yaml                        # 2  frozen questions
arxives-embed --paths configs/paths.yaml                              # 3  plain CLIP vectors
arxives-serve --paths configs/paths.yaml --port 8781 &                # 4  the archive
arxives-train --paths configs/paths.yaml --stage configs/stages/01_main_warmup.yaml
```

`configs/stages/` has the stages behind the published models, in order. Before stage 04 the archive
changes to a fine-tuned CLIP. [docs/lineage.md](docs/lineage.md) has the full recipe, what was
verified, and why an exact copy is impossible. To start today, use `configs/stages/improved.yaml`
instead: one stage with the settings we would choose now.

## Benchmark

Two tracks: **single** (who, where, when, which article) and **steps** (chains of two or three
facts). The baseline is not plain CLIP but CLIP **fine-tuned on the same archive**.

```bash
arxives-clip-baseline --paths configs/paths.yaml --split practice --out answers/clip.json
arxives-play  --paths configs/paths.yaml --track single --split practice --adapter ADAPTER --out answers/mine.json
arxives-score --paths configs/paths.yaml --track single --split practice answers/mine.json answers/clip.json
```

| % right, single questions | practice (780) | validation (2,262) | test (2,311) |
|---|---|---|---|
| CLIP | 26.4 | 30.3 | 31.0 |
| fine-tuned CLIP | 27.6 | 33.5 | 33.7 |
| untrained Qwen3-VL-4B with the archive | 9.4 | – | – |
| an older navigator (*main recipe*, update 316) | 34.5 | 36.7 | – |
| **`arxives-navigator-lora-4B`** | 37.1 | 39.6 | **41.3** |

On the test the navigator is 7.6 points above fine-tuned CLIP (95% interval 6.1 to 9.2). On the 540 test
questions of *steps* it has 38.1, against 26.3 for fine-tuned CLIP that is told the true chain. The test split was
opened once, for the frozen model. All tables and caveats: [docs/results.md](docs/results.md); rules:
[docs/benchmark.md](docs/benchmark.md).

## Where things are

```
src/arxives/
  data/       input format -> collection; photo reading
  archive/    the archive: vectors, words, parts, tools, HTTP server and client
  clip/       CLIP: embedding, fine-tuning, the baseline
  programs/   questions as walks over the graph; the proposer's game
  play/       prompts, actions, the loop, vLLM with token records
  rl/         rewards, credit, tasks, actor, learner, launcher
  bench/      question builder, sealed test, player, scorer
  web/        the website, and the model on it
  video/      recordings and films
  tools/      averaging adapters
configs/      paths, website, CLIP fine-tuning, training stages
mock_archive/ public demo data with sources
index.html    the project page, written by scripts/build_page.py; its films are in docs/videos/
scripts/      demo, vLLM endpoint, building the mock archive
docs/         method, data format, lineage, benchmark, results, website, videos, licences
```

## Tests

```bash
pip install -e ".[test,archive,train]" && pytest        # on a CPU, about two minutes
```

They run on an invented toy archive and on the mock archive, with stand-ins for the models. Browser
tests need `pip install -e ".[video]" && playwright install chromium`; without it they are skipped.
`tests/test_parity.py` compares the package with the original research scripts and is skipped
without them.

## Licence

[PolyForm Noncommercial 1.0.0](LICENSE): use, change and share the code and texts for any noncommercial
purpose. Whoever shares it, changed or not, must pass on the licence and the `Required Notice` line that names
the author. For commercial use, ask first.

Not covered: the archive photos seen in `docs/videos/`, which belong to their owners, and the files in
`mock_archive/`, which are public domain or CC0. Models and data from others have their own terms:
[docs/third_party.md](docs/third_party.md).
