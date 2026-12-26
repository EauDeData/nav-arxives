"""Writes the project page, index.html:  python scripts/build_page.py"""

from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# file, title, question, chain from the photo to the wanted answer, answer given, solved of 8, remark
FILMS = [
    ("10_bardot_senso", "From Brigitte Bardot to Visconti",
     "Find a notable work of the director of a notable work of someone influenced by the subject of this photo.",
     "Brigitte Bardot|Alain Delon|Rocco and His Brothers|Luchino Visconti|Senso", "Senso", 8,
     "It opens the wrong film first, then recovers."),
    ("01_elvis_jackie", "From Elvis to Jackie Kennedy",
     "Find the place of death of the spouse of the founder of an award received by the subject of this photo.",
     "Elvis Presley|Presidential Medal of Freedom|John F. Kennedy|Jacqueline Kennedy Onassis|New York City",
     "New York City", 7, ""),
    ("09_pogba_isabey", "From a footballer to a painter",
     "Find the father of a person who died in the birthplace of the subject of this photo.",
     "Paul Pogba|Lagny-sur-Marne|Eugène Isabey|Jean-Baptiste Isabey", "Jean-Baptiste Isabey", 8, ""),
    ("15_mazzini_sampdoria", "A revolutionary and a football club",
     "Find an organisation with its headquarters in the headquarters of the place of study of the subject of this photo.",
     "Giuseppe Mazzini|University of Genoa|Genoa|UC Sampdoria", "UC Sampdoria", 8,
     "Only this attempt began by describing the handwritten name on the photo."),
    ("13_not_trotsky", "That is not Trotsky",
     "Find the place seen most often in the photos of the place of death of the spouse of the subject of this photo.",
     "Erich Mühsam|Zenzl Mühsam|Berlin|Berlín Est, Berlín", "Mexico City", 0,
     "All eight attempts took the German writer Erich Mühsam for Leon Trotsky."),
    ("14_wrong_inventor", "Right city, wrong inventor",
     "Find the headquarters of a group the subject of this photo belonged to.",
     "Leonardo Torres Quevedo|French Academy of Sciences|Paris", "Paris", 7,
     "Lucky: all eight attempts took him for Alberto Santos-Dumont, and seven still said Paris."),
    ("12_valli_horthy", "The admiral behind the film star",
     "Find the birthplace of a parent of a person born in the birthplace of the person in this photo.",
     "Alida Valli|Pula|Miklós Horthy Jr.|Miklós Horthy|Kenderes", "Kenderes", 7, ""),
    ("16_tango_film", "Three tango musicians at the movies",
     "Find the director of a film starring the person in this photo.",
     "Roberto Fugazot|Only the Valiant, film 1940|Adelqui Migliar", "Adelqui Migliar", 8, ""),
    ("11_grable_disney", "Betty Grable and the mouse house",
     "Find an organisation with its headquarters in the headquarters of the political party of the person in this photo.",
     "Betty Grable|California Republican Party|Burbank, California|Walt Disney Animation Studios",
     "Walt Disney Animation Studios", 5, "The three failures all said International Monetary Fund."),
    ("02_clara_schumann", "The teacher’s daughter",
     "Find the place of death of a child of a teacher of the subject of this photo.",
     "Robert Schumann|Friedrich Wieck|Clara Schumann|Frankfurt", "Frankfurt", 8, ""),
    ("03_lennon_shakira", "From John Lennon to Shakira",
     "Find the birthplace of someone influenced by the subject of this photo.",
     "John Lennon|Shakira|Barranquilla", "Liverpool", 0,
     "Not quite fair: Lennon’s page shows only part of his facts, and Shakira was left out."),
    ("05_renoir_pulitzer", "A Pulitzer for a painter",
     "Find an award received by the creator of someone who influenced a notable work of the subject of this photo.",
     "Pierre-Auguste Renoir|Bal du moulin de la Galette|The Embarkation for Cythera|Antoine Watteau|Prix de Rome",
     "Pulitzer Prize", 1, "The one success was luck: it also followed the wrong painters."),
    ("07_bette_davis", "From Bette Davis to Washington",
     "Find the headquarters of the political party of a person who died in the birthplace of the person in this photo.",
     "Bette Davis|Lowell, Massachusetts|Thomas Talbot|Republican Party|Washington, D.C.",
     "Washington, D.C.", 8, ""),
    ("06_film_poster_college", "From a film poster to a college",
     "Find an organisation with its headquarters in the place of death of the person in this photo.",
     "William Holden|Santa Monica, California|Santa Monica College", "Santa Monica College", 8, ""),
    ("04_gaudi_dragon", "The dragon in the park",
     "Find the place seen most often in the photos of a notable work of the person in this photo.",
     "Antoni Gaudí|Casa Batlló|Barcelona", "Barcelona", 8, ""),
    ("08_three_friends", "Three friends at the lake",
     "Find the spouse of a person born in the place seen most often in the photos of the person in this photo.",
     "Carme Quer Bruguet|Banyoles|Dolors Bramon|Ernest Lluch", "Ernest Lluch", 5, ""),
]

VALIDATION = [("CLIP", 30.3, ""), ("Fine-tuned CLIP", 33.5, ""), ("Navigator, earlier version", 36.7, "ours")]
STEPS = [("Fine-tuned CLIP", 0.7, ""), ("Fine-tuned CLIP, told the steps", 22.1, ""), ("Navigator", 31.7, "ours")]


def chain(entries: str) -> str:
    return "<ol class=chain>" + "".join(f"<li>{escape(e)}</li>" for e in entries.split("|")) + "</ol>"


def film(item: tuple, lead: bool = False) -> str:
    name, title, question, entries, answer, solved, remark = item
    right = answer == entries.split("|")[-1]
    given = "" if right else f" It said <b>{escape(answer)}</b>."
    level = "h2" if lead else "h3"
    return f"""<article class="film{' lead' if lead else ''}">
<video controls muted playsinline preload="none" width="1920" height="1080" poster="docs/videos/posters/{name}.jpg" aria-label="{escape(title)}"><source src="docs/videos/{name}.mp4" type="video/mp4"></video>
<div><{level}>{escape(title)}</{level}>
<p class=question>{escape(question)}</p>
{chain(entries)}
<p class=result><b class="{'ok' if right else 'no'}">{'Right' if right else 'Wrong'}.</b>{given} Solved in {solved} of 8 attempts. {escape(remark)}</p></div>
</article>"""


def bars(rows: list) -> str:
    return "<dl class=bars>" + "".join(
        f'<div class="{kind}"><dt>{escape(label)}</dt><dd><i style="width:{value * 2}%"></i><span>{value}%</span></dd></div>'
        for label, value, kind in rows) + "</dl>"


PAGE = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>nav-arxives: a small model that finds its way through a photo archive</title>
<meta name="description" content="A 4-billion-parameter vision-language model that answers questions about a photo by using a photo archive.">
<link rel="stylesheet" href="docs/page.css">
</head>
<body>
<header>
<nav><b>nav-arxives</b><a href="#films">Films</a><a href="#how">How it works</a><a href="#results">Results</a><a href="#try">Try it</a><a href="https://github.com/EauDeData/nav-arxives">Code</a></nav>
<h1>A small model that finds its way through a photo archive</h1>
<p class=intro>It gets a photo and a question. It looks for similar photos, opens pages, follows the links between people, places and films, and answers. A second model invents the puzzles it learns from.</p>
</header>
<main>
<section>{film(FILMS[0], True)}</section>

<section id="how"><h2>How it works</h2>
<div class=how>
<div class=maker><h3>The proposer invents a puzzle</h3><p>It starts at a photo and walks from entry to entry in the archive’s graph. The place where it stops is the answer. It earns most when about half of the attempts solve its puzzle.</p></div>
<div class=bot><h3>The navigator tries eight times</h3><p>It sees only the photo and the question. In at most eight actions it can look for similar photos, search, open pages, find two entries together, compare candidates, read the text in the photo, and answer.</p></div>
<div class=learn><h3>The better attempts teach</h3><p>Reinforcement learning (GRPO) strengthens what the better attempts did. Both models are LoRA adapters on Qwen3-VL-4B. The archive searches its photos with CLIP.</p></div>
</div></section>

<section id="results"><h2>Results</h2>
<div class=results>
<figure><figcaption><h3>What does this photo show?</h3><p>Who, where, when, or which article. 2,262 validation questions.</p></figcaption>{bars(VALIDATION)}
<p class=note>+3.2 points over fine-tuned CLIP, 95% interval 1.4 to 5.0. One training run. The current navigator has not played this exam.</p></figure>
<figure><figcaption><h3>Follow two or three links</h3><p>Puzzles like those in the films. 145 practice questions.</p></figcaption>{bars(STEPS)}
<p class=note>The exam is small: 24 to 39% for the navigator (95%). It gets 39% with two steps and 16% with three.</p></figure>
</div>
<p>The test questions are sealed: no system has played them. <a href="https://github.com/EauDeData/nav-arxives/blob/main/docs/results.md">All results and their limits</a></p></section>

<section id="films"><h2>Sixteen films</h2>
<p class=lede>Each film shows a puzzle being made and then one real attempt to solve it. They were recorded during training and picked by hand for variety, failures included, so they are not a measure of how often it is right.</p>
<div class=grid>{"".join(film(f) for f in FILMS[1:])}</div></section>

<section id="try"><h2>Try it</h2>
<p>The repository has a small public archive: 85 Wikidata entries, 72 photos and 8 questions. You can browse it by hand without a GPU.</p>
<pre><code>pip install -e ".[archive,test]"
scripts/demo.sh            # http://127.0.0.1:8790</code></pre>
<p>To watch a model use it, connect any OpenAI-compatible endpoint. Type a request, choose a photo, press <b>Ask</b>.</p>
<pre><code>scripts/serve_navigator.sh path/to/arxives-navigator-lora-4B</code></pre>
<img src="docs/images/website.png" loading="lazy" alt="The website: the steps of the navigator on the left, the archive on the right">
<p class=note>A real run of the navigator on the small archive. Photos: Wikimedia Commons, see <a href="https://github.com/EauDeData/nav-arxives/blob/main/mock_archive/ATTRIBUTION.md">sources</a>.</p></section>
</main>
<footer><p>Photos in the films belong to their archives and authors and appear here as part of the demonstration. The raw archive data and the model weights are not in the repository.</p></footer>
<script>
document.querySelectorAll('video').forEach(function (v) {{ v.addEventListener('play', function () {{
  document.querySelectorAll('video').forEach(function (o) {{ if (o !== v) o.pause(); }}); }}); }});
</script>
</body>
</html>
"""

if __name__ == "__main__":
    (ROOT / "index.html").write_text(PAGE, encoding="utf-8")
    print("index.html,", len(FILMS), "films")
