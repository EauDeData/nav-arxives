# The website

New code, written for this repository. It is a page over the archive that people and a model use in
the same way.

```bash
scripts/demo.sh                                                    # mock archive, CPU
arxives-web --paths configs/paths.yaml --use-server \
            --model-config configs/web.yaml                        # your archive, server running
```

Without `--use-server` the site opens the archive in its own process.

## Connect a model

Any OpenAI-compatible endpoint, set in a file (`configs/web.example.yaml`), with `ARXIVES_MODEL_URL`,
`ARXIVES_MODEL_NAME` and `ARXIVES_MODEL_KEY`, or in the settings panel (until the site stops). **Test
connection** says what is wrong. For our navigator use `scripts/serve_navigator.sh ADAPTER`; the flags
that matter are `--enable-lora --max-lora-rank 128` (vLLM allows only 16 by default) and one image per
prompt.

## Watch it

Write a request, add a photo, press **Ask**. Every action of the model is carried out by the archive
and shown as if you had done it: the search text appears, pages open, dead ends say so. On the left are
the steps, with the raw action on demand, and at the end the answer with links to the pages it visited.
**Stop** ends the run. If you click something yourself, the page is yours; **Follow the model again** goes back to the
model.

Prompt, parser, page texts and loop are those of the training (`play/loop.py`).

- The navigator learned from **a photo and a question** of the kinds in the benchmark. Without a photo
  the site says that this is outside its training, and the photo tools are off. Other questions may
  work or not.
- An uploaded photo has no text recognition, and nothing is hidden from it: if a copy of it is in the
  archive, it will be found. For a fair test use a photo that the archive holds back.

## How our navigator behaves here

We tried it once on the eight demo questions (vLLM, greedy, one GPU). Six answers were right, after about
six seconds each. This is a small, easy archive and no benchmark. What we saw:

- It nearly always uses all eight actions, also when it has seen the answer long before.
- Both mistakes came after it had opened the page of the right answer: it named an earlier candidate.
- It sometimes opens entries that do not exist ("Gabriel Lippmann student") and reads the dead end.
- Without a photo it still found the founder of an award. Asked two things at once, it answered one.

## Safety

- **No login.** It listens on 127.0.0.1. With `--host` it warns, and the settings cannot be changed from
  the page.
- The key stays in the server process; the browser only learns whether there is one. The server calls
  only the configured endpoint and does not follow redirects. When the address is changed, the key is
  not sent to the new one.
- A **remote endpoint** receives the photo and the texts of the pages.
- Texts of the archive and of the model are data: the page inserts them as text, never as HTML. The
  model can only use the archive's tools, and these only read.
- Requests are limited in size, number and time. Uploaded photos are re-encoded without their metadata
  and kept in memory only. File names are never shown.
