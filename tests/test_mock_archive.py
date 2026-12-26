"""The mock archive: public photos and facts only, with their sources, and a fair demo."""

import json
import re
import sys
from pathlib import Path

import pytest
from PIL import Image

from arxives.archive.vectors import Vectors
from arxives.programs.graph import Programs

ROOT = Path(__file__).resolve().parent.parent
MOCK = ROOT / "mock_archive"
FREE = re.compile(r"public domain|cc0|cc[ -]by(-sa)?\b", re.I)
sys.path.insert(0, str(ROOT / "scripts"))


def rows(name):
    return [json.loads(line) for line in (MOCK / name).read_text(encoding="utf-8").splitlines()]


@pytest.fixture(scope="module")
def mock(tmp_path_factory):
    import make_sample_recording

    return make_sample_recording.open_mock(MOCK, tmp_path_factory.mktemp("mock"))


def test_only_chosen_items():
    """Every entry and photo comes from the public selection: Wikidata ids, Commons titles."""
    chosen = json.loads((MOCK / "selection.json").read_text(encoding="utf-8"))
    names = {e["name"] for e in chosen["entries"]}
    assert all(re.fullmatch(r"Q\d+", e["wikidata"]) for e in chosen["entries"])
    assert {e["name"] for e in rows("entries.jsonl")} == names
    for photo in rows("photos.jsonl"):
        assert photo["source"] == "commons"
        assert set(photo["people"] + photo["places"] + photo["articles"]) <= names


def test_every_photo_has_a_free_licence():
    lines = (MOCK / "ATTRIBUTION.md").read_text(encoding="utf-8").splitlines()
    stated = {m[1]: line for line in lines if (m := re.match(r"\| (\d+\.jpg) \|", line))}
    files = {p.name for p in (MOCK / "images").iterdir()}
    assert files == set(stated) == {p["file"] for p in rows("photos.jsonl")}
    for name, line in stated.items():
        assert FREE.search(line.split("|")[-2]), name
        assert "https://commons.wikimedia.org/wiki/File:" in line, name
        assert max(Image.open(MOCK / "images" / name).size) <= 640


def test_the_demo_is_fair(mock):
    """The demo photos are not in view, and the answers can be reached over shown links."""
    archive, programs, _ = mock
    photos, demo = archive.photos, json.loads((MOCK / "demo.json").read_text())
    assert {d["photo"] for d in demo} == {q for q, p in photos.items() if p.split != "train"}
    in_view = {p.event for p in photos.values() if p.split == "train"}
    answers = {a["photo"]: a for a in rows("demo_answers.jsonl")}
    for question in demo:
        q, answer = question["photo"], answers[question["photo"]]
        assert photos[q].event not in in_view and set(question) == {"photo", "question"}
        if answer.get("steps"):
            end, _ = programs.run(q, answer["start"], answer["steps"])
            assert programs.collection.names(end) == answer["truth"]
            assert programs.fair(q, answer["start"], answer["steps"])


def test_vectors_belong_to_the_archive(mock):
    stored = Vectors.load(MOCK / "vectors.pt")
    assert set(stored.ids.tolist()) == set(mock[0].photos)
    assert len(stored.names) == len(mock[0].entries)


def test_sample_recording(mock, tmp_path):
    """It says that it is scripted, and playing the script again gives the same screens."""
    import make_sample_recording

    from arxives.video.prepare import FilmData

    archive, programs, reader = mock
    stored = json.loads((MOCK / "sample_recording.json").read_text(encoding="utf-8"))
    assert all("Scripted demo" in r["made_by"] for r in stored)
    assert make_sample_recording.make(archive, programs, reader) == stored
    data = FilmData(archive.step, programs, reader, tmp_path).make(stored[0], 0, "Demo")
    assert data["route"][-1] in data["truth"] and "Scripted demo" in json.dumps(data)


def test_the_website_on_the_mock_archive(mock):
    """In a real browser, with a scripted model; tools that need no CLIP model."""
    import threading

    sync_api = pytest.importorskip("playwright.sync_api")
    from fake_model import FakeModel, act

    from arxives.web.app import Site, make_site_server
    from arxives.web.endpoint import Endpoint

    archive, programs, reader = mock
    demo, model = json.loads((MOCK / "demo.json").read_text()), FakeModel()
    site = Site(programs.collection, reader, archive.step, archive.add_visitor,
                Endpoint(model.url, "navigator", None, timeout=10), demo)
    server = make_site_server(site, 0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    model.replies = [act("similar"), act("open", entry="Elvis Presley"),
                     act("open", entry="Presidential Medal of Freedom"),
                     act("open", entry="John F. Kennedy"),
                     act("answer", entry="Jacqueline Kennedy Onassis")]
    try:
        with sync_api.sync_playwright() as p:
            try:
                browser = p.chromium.launch()
            except sync_api.Error as error:
                pytest.skip(f"no browser: {str(error)[:80]}")
            page, troubles = browser.new_page(), []
            page.on("pageerror", lambda e: troubles.append(str(e)))
            page.set_default_timeout(8000)
            page.goto(f"http://127.0.0.1:{server.server_port}/")
            page.click(".demo >> nth=0")
            page.click("#go")
            page.wait_for_selector("#answer strong")
            assert page.inner_text("#answer strong") == "Jacqueline Kennedy Onassis"
            assert page.locator("#steps > li").count() == 5
            assert "File:" not in page.content() and ".jpg" not in page.content()
            assert not troubles
            browser.close()
    finally:
        server.shutdown()
        model.close()
