"""The website and the films in a real (headless) browser.  Skipped without playwright."""

import json
import threading

import pytest
from fake_model import SLOW, FakeModel, act

from arxives.toy import open_toy, write_toy
from arxives.web.app import Site, make_site_server
from arxives.web.endpoint import Endpoint

sync_api = pytest.importorskip("playwright.sync_api")
HOSTILE = '<img src=x onerror="window.broken=1"><script>window.broken=1</script> Vantor'


@pytest.fixture(scope="module")
def browser():
    with sync_api.sync_playwright() as p:
        try:
            chromium = p.chromium.launch()
        except sync_api.Error as error:
            pytest.skip(f"no browser: {str(error)[:80]}")
        yield chromium
        chromium.close()


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    """An archive in which one description is hostile."""
    folder = write_toy(tmp_path_factory.mktemp("web"))
    rows = [json.loads(line) for line in (folder / "photos.jsonl").read_text().splitlines()]
    for row in rows[:3]:
        row["description"] = HOSTILE
    (folder / "photos.jsonl").write_text("\n".join(map(json.dumps, rows)))
    toy, model = open_toy(folder), FakeModel()
    held_out = next(q for q, p in toy.collection.photos.items() if p.split == "val")
    site = Site(toy.collection, toy.reader, toy.archive.step, toy.archive.add_visitor,
                Endpoint(model.url, "navigator", "k", timeout=10),
                [dict(photo=held_out, question="Who is a person in this photo?")])
    server = make_site_server(site, 0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield site, model, f"http://127.0.0.1:{server.server_port}/"
    server.shutdown()
    model.close()


@pytest.fixture
def page(browser, world):
    page, page.troubles = browser.new_page(), []
    page.on("pageerror", lambda e: page.troubles.append(str(e)))
    page.set_default_timeout(8000)
    page.goto(world[2])
    page.wait_for_selector(".welcome")
    yield page
    assert not page.troubles and page.evaluate("window.broken") is None
    page.close()


def test_by_hand(page):
    page.fill("#query", "Vantor onerror")
    page.press("#query", "Enter")
    page.wait_for_selector("h1:has-text('Results for')")
    assert "<img src=x" in page.inner_text("#page")
    page.click(".card a.entry >> nth=0")
    page.wait_for_selector(".facts")
    page.click("text=Use this photo >> nth=0")
    page.click("#similar")
    page.wait_for_selector("text=What fits best")
    page.fill("#query", "ghost")
    page.click("#part")
    page.wait_for_selector("text=no 'ghost' found")
    assert ".png" not in page.content()


def test_watching_the_model(page, world):
    world[1].replies = [act("similar"), "rm -rf <b>", act("open", entry="Tolvic"),
                        act("open", entry="Tolvick"), act("answer", entry="Tolvic")]
    page.click(".demo >> nth=0")
    page.click("#go")
    page.wait_for_selector("#answer strong")
    assert page.locator("#steps > li").count() == 5
    assert page.inner_text("#answer strong") == "Tolvic"
    assert "Dead end" in page.inner_text("#page")
    page.click("#steps button >> nth=2")
    page.wait_for_selector("h1:has-text('Tolvic')")
    page.click("#steps summary >> nth=1")
    assert "rm -rf <b>" in page.inner_text("#steps")


def test_stop_and_take_over(page, world):
    world[1].replies = [act("open", entry="Tolvic"), SLOW]
    page.click(".demo >> nth=0")
    page.click("#go")
    page.wait_for_selector("h1:has-text('Tolvic')")
    page.fill("#query", "boat")
    page.press("#query", "Enter")
    page.wait_for_selector("h1:has-text('boat')")
    assert page.is_visible("#follow")
    page.click("#stop")
    page.wait_for_selector("text=Ended: stopped")
    assert page.is_visible("#go") and not page.is_visible("#stop")


def test_without_a_photo(page):
    assert page.is_visible("#untrained") and page.is_disabled("#similar")
    page.click(".demo >> nth=0")
    assert not page.is_visible("#untrained") and page.is_enabled("#similar")


def test_settings(page, world):
    page.click("#gear")
    page.click("#test")
    page.wait_for_selector("text='navigator' is ready")
    page.fill("#model", "other")
    page.click("#test")
    page.wait_for_selector("text=There are: navigator")
    page.fill("#model", "navigator")
    page.click("#save")
    page.wait_for_selector("text=Saved until")


def test_a_film(browser, toy, tmp_path):
    import random
    import subprocess
    import sys

    from helpers import RandomEngine

    from arxives.play.loop import Player
    from arxives.programs.graph import Programs
    from arxives.video.prepare import FilmData
    from arxives.video.record import record

    engine, programs = RandomEngine(3), Programs(toy.collection)
    photos = [q for q, p in toy.collection.photos.items() if p.people and p.split == "train"][:3]
    found = record(Player(toy.archive.step, toy.reader), programs, engine.sampler(),
                   engine.sampler(), photos, random.Random(0), "Played by chance")
    data = FilmData(toy.archive.step, programs, toy.reader, tmp_path).make(found[0], 0, "Test")
    (tmp_path / "film.json").write_text(json.dumps(data))
    # in a process of its own: playwright allows one instance per thread
    done = subprocess.run([sys.executable, "-m", "arxives.video.film", tmp_path / "film.json",
                           "--out", tmp_path / "frames", "--at", "1,6,20"],
                          capture_output=True, text=True, timeout=100)
    assert done.returncode == 0, done.stderr
    assert len(list((tmp_path / "frames").glob("*.jpg"))) == 3
