"""Extend one model by one directly adjacent catalogue qualifier."""

import re
from collections import defaultdict
from functools import lru_cache

from n18_model import ARCHIVE, MODEL, catalog_values, sp

SUFFIXES = {
    "прайм": "prime",
    "макс": "max",
    "мах": "max",
    "спорт": "sport",
    "плюс": "plus",
    "куб": "kub",
    "профи": "profi",
    "про": "pro",
    "легенд": "legend",
    "люкс": "lux",
    "лонг": "long",
    "спейс": "space",
    "сити": "city",
    "тревел": "travel",
    "кросс": "cross",
    "крос": "cross",
    "айс": "ice",
    "комби": "combi",
    "драйв": "drive",
    "блек": "black",
    "мини": "mini",
}


@lru_cache(maxsize=1)
def model_index():
    names = defaultdict(dict)
    for row in catalog_values(ARCHIVE):
        if row["attribute_id"] == MODEL and row["value_id"]:
            name = row["value_name"]
            names[sp(name)][row["value_id"]] = name
    return names


def refine(query, fields):
    models = [f for f in fields if f["attr_id"] == MODEL]
    if len(models) != 1:
        return fields
    model = models[0]
    match = re.match(r"^[ -]+([а-яёa-z0-9]+)\b", query[model["end"] :].lower())
    if not match:
        return fields
    term = SUFFIXES.get(match[1], match[1])
    if len(term) < 2 or term.isdecimal() or term == "кузов":
        return fields
    options = model_index().get(sp(model["value_name"] + term), {})
    if len(options) != 1:
        return fields
    vid, name = next(iter(options.items()))
    end = model["end"] + match.end()
    replacement = dict(
        model,
        value_id=vid,
        value_name=name,
        end=end,
        evidence=query[model["start"] : end],
    )
    return [replacement if f == model else f for f in fields]
