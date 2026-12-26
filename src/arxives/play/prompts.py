"""The words that the models read.  Changing them changes the models: they were trained on these."""

from __future__ import annotations

#: the tools of the archive.  Their order is shuffled in every conversation.
TOOLS = {
    "search": (
        '{"tool":"search","query":"...","from":1930,"to":1939}  search bar over all '
        "descriptions, any language; the years are optional"
    ),
    "similar": (
        '{"tool":"similar"}  photos that look like this photo, and the people, places, '
        "articles and years that fit it best"
    ),
    "part": (
        '{"tool":"part","name":"..."}  the same, for one part of this photo that you name'
    ),
    "like": (
        '{"tool":"like","query":"..."}  photos that look like this photo and also match '
        "the words"
    ),
    "open": (
        '{"tool":"open","entry":"..."}  page of a person, place, theme, film or article: '
        "facts, who, where and when it appears, nearby places, photos"
    ),
    "find": (
        '{"tool":"find","entry":"...","other":"..."}  photos where two entries appear '
        "together, and how they are related"
    ),
    "compare": (
        '{"tool":"compare","entries":["...","..."]}  candidates side by side against this '
        "photo"
    ),
    "read_text": (
        '{"tool":"read_text"}  text written in this photo'
    ),
}
#: the first version of the navigator had one tool for similar, part and like
COMBINED_SIMILAR = (
    '{"tool":"similar","part":"...","query":"..."}  photos that look like this photo; '
    "optionally like one part of it that you name, optionally also matching some words"
)

OPERATE = (
    "You can operate an archive with a million described photos and with pages of people, "
    "places, themes, films and articles. The description of this photo is not in it. Each "
    "turn, think in one or two short sentences, then give exactly one action as JSON "
    "inside <action></action>. The tools, in no particular order:\n"
)
NAVIGATOR = (
    "You receive a photo and a question about it. "
) + OPERATE
NAVIGATOR_END = (
    "\n"
    '{"tool":"answer","entry":"..."}  finish: only the name, place, year or word asked for'
)
#: the first proposer, which wrote questions in its own words
WRITER = (
    "You write tasks for an archivist in training. You receive a photo, its record, and "
    "the ANSWER your task must have. The archivist will see only the photo and your "
    "question, never the record. A good task cannot be answered by looking at the photo "
    "alone, but can be worked out with several steps in the archive; it must have only one "
    "right answer and must not contain the answer or a hint that gives it away. "
) + OPERATE
WRITER_END = (
    "\n"
    '{"tool":"propose","question":"..."}  finish: the question, in one sentence'
)
#: the proposer that walks over the graph
PROPOSER = (
    "You invent research puzzles for an archivist in training. You walk through an "
    "archive, starting at something a photo shows. Your path is the puzzle, and the place "
    "where you stop is its answer. The archivist sees only the photo and the path in words "
    "(for example: the birthplace of the director of a film starring the person in this "
    "photo), and has to find the start and walk every step. A good puzzle has two to four "
    "steps, is surprising, and is solved about half the time. It is worthless when the "
    "answer is easy to guess, like a big country or a capital, or when you always walk the "
    "same way. After every step you see where you are and which steps are possible. In "
    "each turn, think in one short sentence, then give exactly one action as JSON inside "
    "<action></action>. The tools:\n"
    '{"tool":"take","step":"..."}  take one of the possible steps\n'
    '{"tool":"undo"}  go one step back\n'
    '{"tool":"finish"}  stop here: this is the answer. Only when you are at one, two or '
    "three entries"
)

#: what a player gets after a turn without a usable action
INVALID = (
    "Error: no valid action. Write it like this: "
    '<action>{"tool":"search","query":"some words"}</action>'
)
REPEATED = "You already did exactly this. Try something else, or finish."
#: added to a question to see what a model knows without the archive
WITHOUT_ARCHIVE = (
    '\nYou cannot use the archive this time: answer now with the tool "answer".'
)

#: roles
SOLVE, WRITE, WALK = "solve", "write", "walk"
#: the last action of each role
FINAL_ACTION = {SOLVE: "answer", WRITE: "propose", WALK: "finish"}


def tools(combined_similar: bool = False) -> dict[str, str]:
    """The tools as the player reads them."""
    if not combined_similar:
        return TOOLS
    kept = {k: v for k, v in TOOLS.items() if k not in ("part", "like")}
    return {**kept, "similar": COMBINED_SIMILAR}


def system_prompt(role: str, rng, combined_similar: bool = False) -> str:
    """The system message.  ``rng`` shuffles the tools, so that their order carries no hint."""
    if role == WALK:
        return PROPOSER
    listed = tools(combined_similar)
    names = list(listed)
    rng.shuffle(names)
    head, end = (NAVIGATOR, NAVIGATOR_END) if role == SOLVE else (WRITER, WRITER_END)
    return head + "\n".join(listed[name] for name in names) + end
