import json

import pytest

from arxives.data.build import build
from arxives.data.collection import Collection
from arxives.textnorm import display_name, normalise, short_name


def write(folder, **files):
    for name, rows in files.items():
        (folder / f"{name}.jsonl").write_text("\n".join(map(json.dumps, rows)))
    return folder


def test_names():
    assert normalise("  Café, ÀURIA_(2) ") == "cafe auria 2"
    assert display_name("Vell_de_Brum_(town)") == "Vell de Brum"
    assert short_name("Anna Puig i Serra") == "Anna Puig"
    assert short_name("Anna Puig") == "Anna Puig"


def test_one_name_is_one_entry(tmp_path):
    photos = [dict(id=1, people=["Ana Bru"], places=["Tolvic"]),
              dict(id=2, people=["ANA  BRU", "Brass Band Ltd"], articles=["Tolvic (town)"])]
    c = build(write(tmp_path, photos=photos,
                    entries=[dict(name="Brass Band Ltd", is_person=False)],
                    facts=[dict(a="Ana Bru", relation="born in", b="Tolvic")]))
    assert sorted(c.entries) == ["Ana Bru", "Brass Band Ltd", "Tolvic"]
    ana, tolvic = c.exact("ana bru"), c.exact("Tolvic")
    assert c.kinds[tolvic] == ["article", "place"]
    assert c.facts[ana] == [("born in", tolvic)] and c.facts[tolvic] == [("born in of", ana)]
    assert c.is_person(ana) and not c.is_person(c.exact("Brass Band Ltd"))
    assert c.photos[1].years == (0, 0)


def test_second_surnames(tmp_path):
    photos = [dict(id=1, articles=["Anna Puig"]), dict(id=2, people=["Anna Puig i Serra"])]
    write(tmp_path, photos=photos)
    assert len(build(tmp_path).entries) == 2
    assert build(tmp_path, merge_second_surnames=True).entries == ["Anna Puig"]


def test_bad_input_is_refused(tmp_path):
    with pytest.raises(ValueError, match="two splits"):
        build(write(tmp_path, photos=[dict(id=1, event="a"), dict(id=2, event="a", split="val")]))
    with pytest.raises(ValueError, match="twice"):
        build(write(tmp_path, photos=[dict(id=1), dict(id=1)]))
    with pytest.raises(ValueError, match="unknown fields"):
        build(write(tmp_path, photos=[dict(id=1, poeple=["x"])]))


def test_save_and_load(toy, tmp_path):
    toy.collection.save(tmp_path / "c.pkl")
    again = Collection.load(tmp_path / "c.pkl")
    assert again.photos == toy.collection.photos and again.facts == toy.collection.facts


def test_right_answers(toy):
    right = toy.collection.is_right
    assert right("year", "1950", "about 1951") and not right("year", "1950", "1952")
    assert right("year", ["1950-1952"], "1953") and not right("year", "1950", "long ago")
    assert right("place", ["Tolvic"], "TOLVIC") and not right("place", ["Tolvic"], None)
    assert right("place", "Tolvic", "x", toy.collection.exact("Tolvic"))
