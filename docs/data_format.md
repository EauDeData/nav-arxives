# Bring your own archive

`arxives-build FOLDER --out archive.pkl` reads JSON-lines files. Only `photos.jsonl` is required.
`mock_archive/` is a complete small example, and `arxives-toy FOLDER` writes an invented one.

## photos.jsonl

| field | | meaning |
|---|---|---|
| `id` | required | a whole number, unique, 0 or more |
| `file` | | path below the `images` folder of `paths.yaml` |
| `description` | | text of the record (600 characters are kept) |
| `years` | | `[first, last]`; leave it out if unknown |
| `dates` | | exact dates in words, `[from, to]` |
| `people`, `places`, `themes`, `articles` | | lists of names; each name becomes an entry |
| `event` | | photos of one event share this value |
| `split` | | `train` (shown by the archive, the default), `val` or `test` |
| `source` | | collection of origin; for sampling and reports, never shown to a model |

**The event matters most.** Photos of the same event look alike and carry the same record. All must
be in one split (the builder checks this), and the archive hides the event of the photo that is asked
about. If your data has no events, group photos by date and place, or by near-duplicate images.

## entries.jsonl

Optional details: `name`, `kinds` (`person`, `place`, `theme`, `article`, `film`), `lat`, `lon`, and
`"is_person": false` for a name in a `people` field that is a company or an ensemble. One name is one
entry, whatever its kinds. A part after `(` or `#` is dropped and `_` is read as a space.

## facts.jsonl

`{"a": "Film", "relation": "director", "b": "Person", "inverse": "director of"}`, with optional
`a_kind` and `b_kind`. Without `inverse` the way back is called `"<relation> of"`; `false` means none.
Only the relations in `STEPS` of `src/arxives/programs/graph.py` become questions; others are shown
on pages. Add your own there, with a phrase.

## text.jsonl

Text read in the photos by an OCR program of your choice: `{"id": 7, "lines": [["CAFE", 93], ...]}`.
The number is its confidence; lines above 60 are shown.

## What the published models saw

About 1.02 million photos in view and 166,194 pages, from three collections in one archive: a
regional photo archive, photos of Wikipedia articles (facts from Wikidata), and stills and set
photos of a film archive. Training questions were drawn with shares of .60, .25 and .15
(`actor.source_shares` in a stage file). The converters for those collections are not included: they
are specific to private exports.
