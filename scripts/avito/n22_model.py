"""Resolve collisions between model names and engine sizes or family nicknames."""

import re
from collections import defaultdict
from functools import lru_cache

from n18_model import ARCHIVE, MAKE, MODEL, OLD, Catalog, _key, catalog_values, read
from run_text2filter_n17 import make_index

VOLUME = "110012"
DECIMAL = re.compile(r"(?<!\d)(\d{1,2})[.,]\d(?!\d)")


@lru_cache(maxsize=1)
def model_index():
    rows = catalog_values(ARCHIVE)
    catalog = Catalog(rows)
    owners = make_index(read(OLD / "history.jsonl"))
    index = defaultdict(dict)
    for row in rows:
        vid = row["value_id"]
        if row["attribute_id"] != MODEL or not vid:
            continue
        name = row["value_name"]
        owner = catalog._v4_model_makes.get(_key(name))
        makes = {owners.get(vid), getattr(owner, "value_id", None)} - {None}
        index[name.casefold()][vid] = (name, makes)
    return index


def _prefix(q, fields, model, end):
    text = q[model["start"] : end].rstrip()
    matches = model_index().get(text.casefold(), {})
    if len(matches) != 1 or len(text) < 2:
        return None
    vid, (name, known) = next(iter(matches.items()))
    makes = {f["value_id"] for f in fields if f["attr_id"] == MAKE}
    if known and (len(known) != 1 or makes != known):
        return None
    if not known and (len(text) < 4 or not text.isalpha()):
        return None
    return dict(
        model,
        value_id=vid,
        value_name=name,
        evidence=text,
        end=model["start"] + len(text),
    )


def refine(q, fields):
    models = [f for f in fields if f["attr_id"] == MODEL]
    if len(models) != 1:
        return fields
    model = models[0]
    if (
        model["value_name"] == "ГАЗель 33023"
        and model["evidence"].casefold() == "газель фермер"
        and "33023" not in q
    ):
        return [f for f in fields if f != model]

    volumes = [f for f in fields if f["attr_id"] == VOLUME]
    if len(volumes) != 1:
        return fields
    volume = volumes[0]
    for match in DECIMAL.finditer(q):
        if not (
            volume["start"] <= match.start()
            and volume["end"] >= match.end()
            and volume.get("min") == float(match[0].replace(",", ".")) == volume.get("max")
        ):
            continue
        if (
            model["end"] == match.end(1)
            and match.start() > model["start"]
            and q[match.start() - 1].isspace()
        ):
            fixed = _prefix(q, fields, model, match.start())
            if fixed:
                return [fixed if f == model else f for f in fields]
            return [f for f in fields if f != model]
        # A decimal-valued model is different from a hyphenated badge such as 9-5.
        if (
            (model["start"], model["end"]) == match.span()
            and model["value_name"].replace(",", ".") == match[0].replace(",", ".")
        ):
            return [f for f in fields if f != model]
    return fields
