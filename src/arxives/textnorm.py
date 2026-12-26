"""Comparing names: accents, case, punctuation and qualifiers are ignored."""

import re
import unicodedata


def normalise(text: str) -> str:
    """Lower case, without accents or punctuation: ``"Café  Àuria."`` -> ``"cafe auria"``."""
    decomposed = unicodedata.normalize("NFKD", text.lower())
    plain = "".join(c for c in decomposed if not unicodedata.combining(c))
    return re.sub(r"[\W_]+", " ", plain).strip()


def display_name(text: str) -> str:
    """The name without a qualifier: ``"Paris_(Texas)"`` -> ``"Paris"``."""
    return re.split(r"[#(]", text.replace("_", " "))[0].strip() or text


def short_name(name: str) -> str:
    """Drops a Catalan second surname: ``"Anna Puig i Serra"`` -> ``"Anna Puig"``."""
    return " ".join(re.sub(r"^(\S+(?: \S+)?) (\S+) i \S+.*$", r"\1 \2", name).split())


def entry_key(name: str) -> str:
    """The key under which an entry of the archive is stored."""
    return normalise(display_name(name))
