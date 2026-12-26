"""Which programs make a sensible question."""

from __future__ import annotations

from arxives.programs.graph import Programs

#: steps with several readings, or whose answers can be guessed
VAGUE = {
    "is in", "succeded or preceded by", "position held", "conflict", "conflict of", "religion",
    "party", "party of",
}
#: steps that are said of people only
OF_PEOPLE = {
    "award", "member of", "notable work", "influenced by", "influenced by of", "employer",
    "creator of", "founded by of",
}


def makes_sense(programs: Programs, photo_id: int, program: dict) -> bool:
    """Every step must fit the entries it leaves and reaches, and the program must be fair."""
    steps, start = program["steps"], program["start"]
    if "belonged to belonged" in program["question"] or len(set(steps)) < len(steps):
        return False
    result = programs.run(photo_id, start, steps)
    if not result or not programs.fair(photo_id, start, steps):
        return False
    person = programs.collection.is_person

    def place(entry):
        return "place" in programs.collection.kinds.get(entry, ()) and not person(entry)

    trail = result[1]
    for step, before, after in zip(steps, trail, trail[1:]):
        if step in OF_PEOPLE and not all(person(e) for e in before):
            return False
        if step in ("born in of", "died in of", "headquarters of"):
            if not all(place(e) for e in before):
                return False
        if step in ("born in", "died in") and not all(place(e) for e in after):
            return False
        if step in ("participant", "participant of"):
            return False
        if step == "most seen in" and not all(person(e) or place(e) for e in before):
            return False
    return True
