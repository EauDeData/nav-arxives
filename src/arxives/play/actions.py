"""From the model's words to an action, and from the archive's result to words."""

from __future__ import annotations

import json
import re

#: the arguments that each tool understands
ARGUMENTS = {
    "search": ("query", "from", "to"),
    "similar": (),
    "part": ("name",),
    "like": ("query",),
    "open": ("entry",),
    "find": ("entry", "other"),
    "compare": ("entries",),
    "read_text": (),
    "answer": ("entry",),
    "propose": ("question",),
    "take": ("step",),
    "undo": (),
    "finish": (),
}
WITHOUT_ARGUMENTS = ("similar", "read_text", "undo", "finish")
COMBINED = {**ARGUMENTS, "similar": ("part", "query")}


def parse_action(text: str, combined_similar: bool = False) -> dict | None:
    """The last action in a turn, or ``None``.

    Broken JSON is repaired where the meaning is clear: ``"search","query":"..."`` or a missing
    bracket are understood.  Unknown arguments and empty ones are dropped.
    """
    known = COMBINED if combined_similar else ARGUMENTS
    found = (re.findall(r"<action>(.*?)(?:</action>|$)", text, re.S)
             or re.findall(r'\{[^{}]*"tool"[^{}]*\}', text))
    if not found:
        return None
    raw = found[-1].strip()
    try:
        action = json.loads(raw)
    except (ValueError, RecursionError):
        action = None
    if not isinstance(action, dict) or not isinstance(action.get("tool"), str):
        action = _repair(raw, known)
        if action is None:
            return None
    tool = action["tool"]
    if tool not in known:
        return None
    arguments = {
        k: [str(z)[:200] for z in v[:6]] if isinstance(v, list) else str(v)[:400]
        for k, v in action.items()
        if k in known[tool] and v not in ("", None, "...", [])
    }
    if not arguments and tool not in WITHOUT_ARGUMENTS:
        return None
    return dict(arguments, action=tool)


def _repair(raw: str, known: dict) -> dict | None:
    word = re.search(r"\w+", re.sub(r"^\W*tool\W+", "", raw))
    tool = word.group(0) if word else ""
    if tool not in known:
        return None
    action = dict(re.findall(r'"(\w+)"\s*:\s*"((?:[^"\\\\]|\\\\.)*)"', raw))
    action.update(re.findall(r'"(\w+)"\s*:\s*(\d+)', raw))
    for key, items in re.findall(r'"(\w+)"\s*:\s*\[(.*?)\]', raw):
        action[key] = re.findall(r'"([^"]+)"', items)
    action["tool"] = tool
    expected = known[tool]
    if expected and not any(k in action for k in expected):
        words = [w for w in re.findall(r'"([^"]*)"', raw) if w not in ("tool", tool, *expected)]
        if words:
            action[expected[0]] = words[0]
    return action


def to_request(action: dict, photo_id: int) -> dict:
    """The request for the archive: ``part`` and ``like`` are forms of ``similar``."""
    if action["action"] == "part":
        return dict(photo=photo_id, action="similar", part=action["name"])
    if action["action"] == "like":
        return dict(photo=photo_id, action="similar", query=action["query"])
    return dict(action, photo=photo_id)


def describe(result: dict) -> str:
    """A result in words.  Photo ids, file names and collections are never shown."""
    if "error" in result:
        return "Error: " + result["error"]
    photos = "\n".join(
        f"- {card['when'] or 'no date'} [{'; '.join(card['who'])}] {card['text']}"
        for card in result.get("photos", [])
    )
    if "facts" in result:
        lines = [*result["facts"].items(), *result["seen"].items()]
        page = "".join(f"{name}: {', '.join(values)}\n" for name, values in lines)
        nearby = f"nearby: {', '.join(result['nearby'])}\n" if result.get("nearby") else ""
        return (f"Page: {result['entry']}\n{page}{nearby}"
                f"Photos ({result['n_photos']}):\n{photos}")
    text = result.get("say", "") + "\n" if result.get("say") else ""
    if "box" in result:
        text += f"Part found at {result['box']}.\n"
    if photos:
        text += f"Photos:\n{photos}"
    if result.get("entries"):
        text += f"\nEntries with a similar name: {', '.join(result['entries'])}"
    if result.get("fit"):
        text += "\nWhat fits best, best first:"
        text += "".join(f"\n{kind}: {', '.join(v)}" for kind, v in result["fit"].items() if v)
    return text
