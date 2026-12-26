import json
import threading

from arxives.archive.client import ArchiveClient
from arxives.archive.server import make_server


def test_nothing_hidden_is_shown(toy):
    """No tool may return the pending photo, its event, or a photo outside training."""
    photos, requests = toy.collection.photos, []
    for q in list(photos)[::9]:
        photo = photos[q]
        name = toy.collection.entries[photo.entries[0]]
        requests += [
            dict(photo=q, action="similar"), dict(photo=q, action="similar", part="boat"),
            dict(photo=q, action="search", query=photo.text or name),
            dict(photo=q, action="open", entry=name),
            dict(photo=q, action="find", entry=name,
                 other=toy.collection.entries[photo.entries[-1]]),
        ]
    results = toy.archive.step(requests)
    shown = 0
    for request, result in zip(requests, results):
        for card in result.get("photos", ()):
            shown += 1
            assert photos[card["photo"]].event != photos[request["photo"]].event
            assert photos[card["photo"]].split == "train"
    assert shown > 1000


def test_odd_requests_get_an_answer(toy):
    odd = [{}, dict(entry="", other="", query="", part="", entries=[]),
           {"entry": "!!", "other": "!!", "query": "\"'*", "part": "!!", "entries": ["!!"],
            "from": "x", "to": []},
           {"entry": "Tolvic", "other": "Tolvic", "query": "x" * 900, "part": "x" * 900,
            "entries": ["Tolvic"] * 9, "from": 1950, "to": "1960"}]
    for action in ("open", "answer", "search", "similar", "find", "compare", "read_text", "zz"):
        for arguments in odd:
            result = toy.archive.step([dict(arguments, photo=0, action=action)])[0]
            assert isinstance(result, dict)
            json.dumps(result)


def test_one_bad_request_does_not_spoil_the_others(toy):
    good = dict(photo=0, action="open", entry="Tolvic")
    results = toy.archive.step([good, dict(photo=-5, action="similar"), good])
    assert results[0] == results[2] and results[0]["entry"] == "Tolvic"
    assert "error" in results[1]


def test_pages_and_links(toy):
    page, both, text, part = toy.archive.step([
        dict(photo=0, action="open", entry="tolvic"),
        dict(photo=0, action="find", entry="Salt", other="Tolvic"),
        dict(photo=0, action="read_text"), dict(photo=0, action="similar", part="ghost")])
    assert page["facts"]["is in"] == ["Lower Zembla"] and page["nearby"]
    assert "Facts: " in both["say"]
    assert text["say"].endswith("GRAND FAIR")  # the unsure line is left out
    assert "no 'ghost' found" in part["error"]


def test_years_limit_the_search(toy):
    result = toy.archive.step([{"photo": 0, "action": "search", "query": "bridges",
                                "from": 1930, "to": 1935}])[0]
    assert result["photos"]
    for card in result["photos"]:
        first, last = toy.collection.photos[card["photo"]].years
        assert first <= 1935 and last >= 1930


def test_server_and_client(toy):
    servers = [make_server(toy.archive, 0) for _ in range(2)]
    for server in servers:
        threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        client = ArchiveClient([f"http://127.0.0.1:{s.server_port}" for s in servers])
        requests = [dict(photo=q, action="similar") for q in range(11)]
        assert client(requests) == json.loads(json.dumps(toy.archive.step(requests)))
        assert client([]) == []
    finally:
        for server in servers:
            server.shutdown()
            server.server_close()
