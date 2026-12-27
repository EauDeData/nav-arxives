"""Writes the project page, index.html:  python scripts/build_page.py

The look follows amolina.cat; the styles are in docs/page.css.
"""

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

VALIDATION = [("CLIP", 30.3, ""), ("Fine-tuned CLIP", 33.5, ""), ("Navigator, earlier run", 36.7, ""), ("Navigator", 39.6, "ours")]
STEPS = [("Fine-tuned CLIP", 0.0, ""), ("Fine-tuned CLIP, told the steps", 27.6, ""), ("Navigator", 39.5, "ours")]


GITHUB = "https://github.com/EauDeData/nav-arxives"


def chain(entries: str) -> str:
    return '<ol class="chain">' + "".join(f"<li>{escape(e)}</li>" for e in entries.split("|")) + "</ol>"


def video(name: str, title: str) -> str:
    return (f'<video controls muted playsinline preload="none" width="1920" height="1080" '
            f'poster="docs/videos/posters/{name}.jpg" aria-label="{escape(title)}">'
            f'<source src="docs/videos/{name}.mp4" type="video/mp4"></video>')


def film(number: int, item: tuple) -> str:
    name, title, question, entries, answer, solved, remark = item
    right = answer == entries.split("|")[-1]
    said = "" if right else f"It said <b>{escape(answer)}</b>. "
    return f"""<article class="film" data-right="{'yes' if right else 'no'}">
{video(name, title)}
<div class="m mono"><span>{number:02d} · <b class="{'' if right else 'red'}">{'Right' if right else 'Wrong'}</b></span><span>Solved {solved} / 8</span></div>
<h3>{escape(title)}</h3>
<p>{escape(question)}</p>
{chain(entries)}
{f'<p class="remark">{said}{escape(remark)}</p>' if said or remark else ''}
</article>"""


def bars(rows: list) -> str:
    return '<dl class="bars">' + "".join(
        f'<div class="{kind}"><dt>{escape(label)}</dt><dd><i style="width:{value * 2}%"></i><b>{value}</b></dd></div>'
        for label, value, kind in rows) + "</dl>"


def section(number: int, anchor: str, title: str, aside: str, content: str) -> str:
    return f"""<section id="{anchor}">
<div class="sh"><span class="n mono">§{number:02d}</span><h2>{title}</h2><span class="aside mono">{aside}</span></div>
{content}
</section>"""


LEAD = FILMS[0]
WRONG = sum(f[4] != f[3].split("|")[-1] for f in FILMS)

def architecture() -> str:
    """Fig. 2: the usual kind of diagram.  Red = trained, grey = frozen, dashed = updates."""
    def box(x, y, w, h, kind, *lines):
        top = y + h / 2 - 9 * (len(lines) - 1) + 5
        words = "".join(f'<text class="{"t" if i == 0 else "s"}" x="{x + w / 2}" y="{top + 18 * i}">{line}</text>'
                        for i, line in enumerate(lines))
        return f'<g class="{kind}"><rect x="{x}" y="{y}" width="{w}" height="{h}"/>{words}</g>'

    def path(d, kind="flow"):
        return f'<path class="{kind}" d="{d}" marker-end="url(#{"tip-red" if kind == "update" else "tip"})"/>'

    def note(x, y, text, anchor="middle", kind="s"):
        return f'<text class="{kind}" x="{x}" y="{y}" style="text-anchor:{anchor}">{text}</text>'

    def model(y, name, lora):
        return (f'<rect class="group" x="230" y="{y}" width="300" height="150"/>' + note(358, y + 30, name, "start", "h")
                + box(246, y + 46, 98, 86, "trained", "LoRA", lora, "rank 128")
                + box(358, y + 46, 156, 86, "frozen", "Qwen3-VL-4B", "frozen, shared"))

    tips = "".join(f'<marker id="{name}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="8" markerHeight="8" orient="auto-start-reverse"><path class="{name}" d="M0 0 10 5 0 10z"/></marker>'
                   for name in ("tip", "tip-red"))
    parts = [
        # inputs
        box(10, 90, 150, 90, "data", "Photo", "+ its record"), path("M160 135H228"),
        box(10, 390, 150, 90, "data", "Photo", "+ question"), path("M160 435H228"),
        note(10, 502, "in training also plain", "start"), note(10, 518, "questions and puzzles", "start"),
        note(10, 534, "built from the graph", "start"),
        # models
        model(60, "Proposer", "φ"), model(360, "Navigator", "θ"),
        path("M300 210V270H85V388"), note(192, 262, "question = the path in words"),
        # archive
        '<rect class="group" x="690" y="60" width="230" height="450"/>', note(706, 86, "Archive", "start", "h"),
        note(706, 104, "1.0M photos, 166k entries", "start"),
        box(706, 118, 198, 74, "frozen", "Knowledge graph", "entries, facts, links"),
        box(706, 318, 198, 46, "frozen", "Fine-tuned CLIP", "photo search"),
        box(706, 374, 198, 34, "frozen", "Word search"), box(706, 418, 198, 34, "frozen", "Part detector (OWLv2)"),
        box(706, 462, 198, 34, "frozen", "Text reader (OCR)"), path("M805 194V316", "link"),
        note(816, 246, "pages", "start"), note(816, 262, "photo links", "start"),
        # turns
        path("M530 120H704"), note(610, 111, "follow a link"), path("M704 160H532"), note(610, 178, "possible links"),
        path("M530 410H688"), note(609, 401, "action"), path("M688 460H532"), note(609, 478, "page or results"),
        note(609, 440, "at most 8 times"),
        # verdict
        box(1000, 240, 180, 90, "data", "Verdict", "s = share of the 8", "attempts solved"),
        path("M904 155H1090V238"), note(998, 146, "true answer"),
        path("M470 510V560H1090V332"), note(780, 551, "8 answers"),
        # updates
        path("M1180 270H1215V20H295V104", "update"), note(740, 13, "GRPO update of φ: pay 4s(1 − s), more for new puzzles that need the archive"),
        path("M1180 300H1215V612H295V494", "update"), note(740, 632, "GRPO update of θ: each attempt against the average of its eight"),
    ]
    return f"""<figure class="arch"><div class="scroll" tabindex="0" role="group" aria-label="Architecture diagram"><svg viewBox="0 0 1230 645" role="img" aria-label="The proposer walks over the knowledge graph and makes a question. The navigator answers it with up to eight archive actions, eight times. The share of right answers gives the reward that updates the LoRA weights of both models."><defs>{tips}</defs>{"".join(parts)}</svg></div>
<p class="key mono"><i class="end"></i>trained <i class="off"></i>frozen <i class="dash"></i>update after every round</p></figure>
<div class="hero-cap mono"><span><b>Fig. 2</b> — Architecture. One frozen vision-language model, two LoRA adapters that train each other.</span></div>"""


def figure() -> str:
    """The loop between the two models, as a game: docs/game.js fills it from docs/game-data.js."""
    share = [i / 40 for i in range(41)]
    curve = " ".join(f"{10 + 280 * s:.1f},{96 - 80 * 4 * s * (1 - s):.1f}" for s in share)
    return f"""<p class="duel-title">A rival that earns most when you beat it half the time.</p>
<p class="lede">Play the proposer: pick a photo, follow links, ask. The answers are not staged. <em>The real navigator played all <span id="total">these</span> puzzles</em> beforehand, eight times each, in a small public archive. Can you find one that it solves exactly half the time?</p>
<div class="photos" id="photos" role="group" aria-label="Pick a photo"></div>
<figure class="duel">
<div class="box a"><h3>Proposer</h3><p>That is you. Your walk is the puzzle, and its end is the answer.</p>
<div class="stage"><img id="photo" src="mock_archive/images/003.jpg" alt=""><ol class="walk" id="walk"></ol></div>
<p class="mono" id="menu-title">Follow a link</p><div class="menu" id="menu"></div>
<div class="go"><button type="button" class="ask mono" id="ask">Ask the navigator →</button><button type="button" class="chip mono" id="undo">Step back</button></div></div>
<div class="pass b"><span class="mono">The puzzle</span><p id="question"></p><i class="arrow"></i><span class="mono">Photo and question only</span></div>
<div class="box c"><h3>Navigator</h3><p>Eight attempts, at most eight actions each. Open one to see what it did.</p><ol class="tries" id="tries"></ol>
<p class="key mono"><i class="on"></i>page on your route <i class="off"></i>other action <i class="end"></i>answer</p></div>
<div class="box d" id="lesson"><h3>Its lesson</h3><svg viewBox="0 0 300 110" aria-hidden="true"><line x1="0" x2="300" y1="55" y2="55"/><g id="bars"></g></svg><p id="lesson-text"></p></div>
<div class="pass back e" aria-live="polite"><span class="mono">Solved</span><strong id="score">– / 8</strong><i class="arrow"></i><span class="mono">The verdict</span></div>
<div class="box f" id="pay"><h3>Your pay <b id="pay-value">–</b></h3><svg viewBox="0 0 300 118" aria-hidden="true"><line x1="10" x2="290" y1="96" y2="96"/><polyline points="{curve}"/><line class="drop" id="drop" y2="96"/><circle id="dot" r="5"/><text x="10" y="113">0 / 8</text><text x="150" y="113" text-anchor="middle">4 / 8</text><text x="290" y="113" text-anchor="end">8 / 8</text></svg><p id="pay-text"></p><p class="mono best">Your best so far <b id="best">0.00</b> of 1</p></div>
</figure>
<div class="hero-cap mono"><span><b>Fig. 3</b> — The training loop. In training a puzzle must also be new and need the archive. <a href="{GITHUB}/blob/main/mock_archive/ATTRIBUTION.md">Photo sources ↗</a></span><span class="red">Both models learn, round after round</span></div>"""


HOW = architecture() + figure()

FILM_LIST = f"""<p class="lede">Each film shows a puzzle being made and then <em>one real attempt</em> to solve it. They were recorded during training and picked by hand for variety, failures included, so they do not measure how often the model is right.</p>
<div class="filters"><button class="chip mono" data-show="all" aria-pressed="true">All</button><button class="chip mono" data-show="yes" aria-pressed="false">Right</button><button class="chip mono" data-show="no" aria-pressed="false">Wrong</button><span class="count mono" aria-live="polite"><b id="shown">{len(FILMS)}</b> / {len(FILMS)} retrieved</span></div>
<div class="grid">{"".join(film(i, f) for i, f in enumerate(FILMS, 1))}</div>"""

RESULTS = f"""<div class="results">
<div class="res"><div class="big">+6.1</div><div><h3>What does this photo show?</h3>
<p>Who, where, when, or which article. Percent right on 2,262 validation questions.</p>{bars(VALIDATION)}
<p class="remark">Points over fine-tuned CLIP, 95% interval 4.4 to 7.7. Without the people in film photos, where CLIP is weakest, it is +4.4. An earlier, separate training run won as well. CLIP stays slightly ahead on the years of archive photos.</p></div></div>
<div class="res"><div class="big">+11.9</div><div><h3>Follow two or three links from the photo.</h3>
<p>Puzzles like those in the films. Percent right on 438 validation questions.</p>{bars(STEPS)}
<p class="remark">Points over fine-tuned CLIP that is told which links to follow, 95% interval 7.5 to 16.2. The navigator has to find them. It gets 44 with two steps and 31 with three.</p></div></div>
</div>
<p class="lede after">The test questions are sealed: no system has played them. <a href="{GITHUB}/blob/main/docs/results.md">All results and their limits</a></p>"""

TRY = f"""<div class="try"><div>
<h3>A small public archive, on your own machine.</h3>
<p>85 Wikidata entries, 72 photos and 8 questions. Browse it by hand without a GPU:</p>
<pre><code>pip install -e ".[archive,test]"
scripts/demo.sh    # http://127.0.0.1:8790</code></pre>
<p>Or connect any OpenAI-compatible endpoint, type a request, choose a photo, and watch the model work:</p>
<pre><code>scripts/serve_navigator.sh \\
    path/to/arxives-navigator-lora-4B</code></pre>
<p class="remark">The model weights are not in the repository.</p>
</div><figure><img src="docs/images/website.png" width="1440" height="900" loading="lazy" alt="The website: the steps of the navigator on the left, the archive on the right">
<figcaption class="mono">A real run on the small archive. <a href="{GITHUB}/blob/main/mock_archive/ATTRIBUTION.md">Photo sources ↗</a></figcaption></figure></div>"""

PAGE = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<title>nav-arxives: a small model that finds its way through a photo archive</title>
<meta name="description" content="A 4-billion-parameter vision-language model that answers questions about a photo by navigating a photo archive.">
<meta name="theme-color" content="#0a0a0a">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Archivo:ital,wdth,wght@0,62..125,100..900;1,62..125,100..900&amp;family=Martian+Mono:wdth,wght@75..112.5,300..600&amp;display=swap">
<link rel="stylesheet" href="docs/page.css">
</head>
<body>
<nav class="nav mono"><a href="#top">nav-arxives</a><ul><li><a href="#how">How</a></li><li><a href="#films">Films</a></li><li><a href="#results">Results</a></li><li><a href="#try">Try it</a></li></ul></nav>
<main>
<section class="hero" id="top">
<h1 aria-label="nav-arxives"><span class="ln"><span>Nav</span></span><span class="ln"><span>Arxives</span></span></h1>
<div class="hero-row"><p>A small vision-language model gets a photo and a question. It <b>searches the archive, opens pages and follows the links</b> until it can answer.</p>
<div class="hero-links mono"><a href="{GITHUB}">Code <span>↗</span></a><a href="{GITHUB}/blob/main/docs/method.md">Method <span>↗</span></a><a href="{GITHUB}/blob/main/docs/benchmark.md">Benchmark <span>↗</span></a></div></div>
<figure class="fig1">{video(LEAD[0], LEAD[1])}
<figcaption><p class="q">{escape(LEAD[2])}</p>{chain(LEAD[3])}</figcaption></figure>
<div class="hero-cap mono"><span><b>Fig. 1</b> — {escape(LEAD[1])}. {escape(LEAD[6])}</span><span class="red">A real run · press play</span></div>
</section>
{section(1, "how", "How it works", "Two models, one archive", HOW)}
{section(2, "films", "Films", f"{len(FILMS)} puzzles, {WRONG} failures", FILM_LIST)}
{section(3, "results", "Results", "Against fine-tuned CLIP", RESULTS)}
{section(4, "try", "Try it", "No GPU needed to browse", TRY)}
</main>
<footer><div class="mark" aria-hidden="true"><span class="mk">Nav<span class="red">.</span>Arxives</span></div>
<div class="foot mono"><span>Photos in the films belong to their archives and authors, shown as part of the demonstration.</span><a href="{GITHUB}">GitHub @EauDeData ↗</a></div></footer>
<script src="docs/game-data.js"></script>
<script src="docs/game.js"></script>
<script>
const videos = [...document.querySelectorAll('video')], chips = [...document.querySelectorAll('.chip')];
videos.forEach(v => v.addEventListener('play', () => videos.forEach(o => o !== v && o.pause())));
chips.forEach(chip => chip.addEventListener('click', () => {{
  let shown = 0;
  chips.forEach(c => c.setAttribute('aria-pressed', c === chip));
  document.querySelectorAll('.film').forEach(f => {{
    f.hidden = chip.dataset.show !== 'all' && f.dataset.right !== chip.dataset.show;
    if (f.hidden) f.querySelector('video').pause(); else shown++;
  }});
  document.getElementById('shown').textContent = shown;
}}));
</script>
</body>
</html>
"""

if __name__ == "__main__":
    (ROOT / "index.html").write_text(PAGE, encoding="utf-8")
    print("index.html,", len(FILMS), "films")
