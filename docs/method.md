# Method

## The archive

One index over all photos, one page per name. A model works in it with these tools:

| tool | gives |
|---|---|
| `similar` | photos like the pending one, and the people, places, articles and years that fit best |
| `part` | the same for a part of the photo that is named in words (found by OWLv2) |
| `like` | photos like the pending one that also match some words |
| `search` | the search bar: words (SQLite FTS5) and meaning (CLIP), with optional years |
| `open` | a page: facts, who, where and when it appears, nearby places, photos |
| `find` | photos where two entries are together, and the facts that join them |
| `compare` | candidates side by side against the photo |
| `read_text` | text in the photo |
| `answer` | the end |

What is hidden: photos of the event of the pending photo, near-copies (cosine above .93), its own
record, and everything in the validation and test splits. File names, collections and true links are
never shown.

## The loop

`play/loop.py` is the only loop: training, benchmark, recordings and website all use it. In every
turn the model writes one or two sentences and one action as JSON. It has eight actions, the answer
included. The order of the tools in the prompt is drawn at random, so that the first one is not
preferred.

## The proposer

A puzzle is a **program**: a start (the person, place or article of the photo) and one to four steps,
such as `cast of -> director -> born in`. The proposer sees a photo, its record, and the steps that
are possible. It takes steps, may undo them, and finishes. The archive carries out the walk, so every
answer is right by construction, and the question is written by a template.

Pay: `4 s (1 - s)`, with `s` the share of the navigator's eight attempts that are right. It is best at
one half. It is reduced when the answer can be guessed without the archive, when steps or answers
repeat earlier ones, and for a single step; copies of a puzzle share the pay. Unfinished: -0.3.

The very first proposer (stages 01 and 02) wrote questions in its own words, and nothing
ensured that their answers were right. It was replaced.

## The navigator's reward

1 for a right answer; 0.2 once when the answer first shows up on the screen; 0.15 for each page on the
way of a puzzle; small costs for every action, for repeating oneself, and for no answer. Near years
count a little.

## Learning

The credit of a turn is the reward that is still to come, minus what the other attempts at the same
question still had to come at that turn. All tokens of the turn share it. The loss is the clipped
policy gradient with an entropy bonus. Tasks: plain questions, puzzles built from the graph, the
proposer's puzzles, and half-solved questions that come back.

One GPU plays (vLLM with both adapters) and writes rounds of attempts; the others learn and write
adapters. They do not wait for each other for more than two rounds.

## What we learned on the way

- **Entropy.** A constant bonus lets the policy drift towards noise after some hundred updates. A
  brake (the published models) slows this down; a thermostat that turns the bonus negative above a
  target (the default now) is meant to stop it; no published model was trained with it.
- **min_p** while sampling did not help: the tokens it cuts are never sampled again, so the learner
  gets no signal about them. The proposer's last updates used it; the default does not.
- **Fair links.** Pages show at most 12 kinds of facts and 5 of each. Early puzzles needed links that
  no page showed.
