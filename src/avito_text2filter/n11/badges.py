"""Decode model series only for anchored badges with a unique catalog match."""

import re

from .pool import blocked

BMW = re.compile(r"(?<!\w)[mм]?([1-8])\d{2}\s*(?:i|d|li|ld|xi|xd|dxi)\b", re.I)
MB = re.compile(
    r"(?<!\w)(gl[aeks]|[abcegsавсе])(?:[ -]?(?:\d{3}[dеe]?|класс|class))\b|\b(gl[aeks])\b", re.I
)
SKIP = re.compile(r"\b(gt|amg|купе|coupe|tourer|или|кроме)\b", re.I)


def badge(q, make, by_name):
    if make not in ("BMW", "Mercedes-Benz") or SKIP.search(q):
        return None
    ms = list((BMW if make == "BMW" else MB).finditer(q))
    if len(ms) != 1 or blocked(q, ms[0].start()):
        return None
    m = ms[0]
    name = (
        m[1] + " серия"
        if make == "BMW"
        else (m[1] or m[2]).upper().translate(str.maketrans("АВСЕ", "ABCE")) + "-класс"
    )
    cards = by_name.get(name, [])
    if len(cards) == 1:
        return cards[0].grounded(q, *m.span())
    return None
