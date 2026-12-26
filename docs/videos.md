# Films of a puzzle

Three steps: record, prepare, film. Each writes a file that the next one reads.

```bash
pip install -e ".[video]" && playwright install chromium

# 1  both models play (one GPU, archive server running)
arxives-record --paths configs/paths.yaml --proposer PROPOSER --navigator NAVIGATOR \
               --photos 40 --out recordings.json
# 2  one attempt of one recording
arxives-film-data --paths configs/paths.yaml --recordings recordings.json --pick 0:2 \
                  --title "A puzzle" --out film
# 3  the film, or some pictures of it
arxives-film film/film.json --out film.mp4
arxives-film film/film.json --out pictures --at 3,10,30
```

Step 2 plays the recorded actions again and compares every screen with the recorded text. If one
differs it stops: the film shows what the model saw. The film also shows how many of the attempts
solved the puzzle.

`mock_archive/sample_recording.json` is an example. It was **scripted by hand**
(`scripts/make_sample_recording.py`) and says so in the film. To film it:

```bash
arxives-serve --paths mock_archive/paths.yaml --port 8781 --device cpu --no-parts &
arxives-film-data --paths mock_archive/paths.yaml --recordings mock_archive/sample_recording.json \
                  --pick 0:0 --title "A puzzle on the mock archive" --out film
arxives-film film/film.json --out film.mp4
```

![A moment of the sample film](images/film.jpg)

Recordings and films contain photos and texts of the archive. Those of a private archive are private.

## The films in this repository

`docs/videos/` holds sixteen films of real puzzles and attempts, recorded during training on our archive
and picked by hand. They show some of its photos and texts as a demonstration, with permission. The raw
data is not shared: do not extract photos or texts from the films to build a data set.
