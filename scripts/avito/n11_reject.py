"""Fit an independent quality gate for existing base fields; no model answers as targets."""

import os
import re
from collections import Counter
from difflib import SequenceMatcher

import numpy as np
from run_text2filter_n10 import (
    catalog_values,
    filter_key,
    read,
    read_rows,
    train_rows,
    values,
)
from run_text2filter_n11 import ARCHIVE, RUN, atomic_rows

from avito_text2filter import Catalog
from avito_text2filter.n6 import spelling_key
from avito_text2filter.n8 import close_families
from avito_text2filter.n9 import _parts
from avito_text2filter.n11.extended import Extended
from avito_text2filter.n11.pool import FAMILIES, MAKE, MODEL


def vector(q, b, f, pool):
    a = f["attr_id"]
    e = spelling_key(f["evidence"])
    name = spelling_key(pool.names.get((a, f.get("value_id")), ""))
    before, after = q[: f["start"]].lower(), q[f["end"] :].lower()
    owner = pool.owner(f) if a == MODEL else None
    ids = {v["attr_id"]: v.get("value_id") for v in b}
    return [int(a == k) for k in (*FAMILIES, "110010", "110005")] + [
        len(b) / 4,
        MAKE in ids,
        MODEL in ids,
        len(q) / 40,
        len(q.split()) / 6,
        len(e) / 12,
        e == name,
        SequenceMatcher(None, e, name).ratio(),
        e.isdecimal(),
        e.isalpha(),
        len(e) <= 3,
        len(e) == 1,
        not before,
        not after,
        len(e) / max(1, len(spelling_key(q))),
        _parts(q),
        bool(
            re.search(
                r"запчаст|коврик|разбор|мотор|двс|коробк|кузов|колес|диски|фара|бампер|руль|чехол", q, re.I
            )
        ),
        bool(re.search(r"салон|дилер|автоцентр|моторс|motors|фото|отзыв|обзор|аренд|прокат", q, re.I)),
        bool(re.search(r"кроме|исключая|\bне\b|\bили\b|\bбез\b", before)),
        bool(re.search(r"пробег|автомобил|куплю|купить|машин|год|бу\b|б/у|\bавто\b", q, re.I)),
        bool(re.search(r"\b(19|20)\d\d\b", q)),
        bool(re.search(r"\d[.,]\d", q)),
        bool(re.search(r"\d", e)),
        bool(owner),
        bool(owner and owner.value_id == ids.get(MAKE)),
        bool(owner and MAKE in ids and owner.value_id != ids[MAKE]),
        bool(re.search(r"салон|интерьер", after)),
        bool(re.search(r"\bводител|\bпассажир", after)),
        a == "110012" and (f.get("min") or f.get("max") or 0) > 12,
        bool(re.search(r"\b(газ|газель|газел)\b", q, re.I)),
        bool(re.search(r"\b(ваз|лада|гaз|газ|уаз)\b", q, re.I)),
        bool(re.search(r"\b(комплектац|версия|пакет)", q, re.I)),
        len(pool.idx.exact.get(e, ())) / 5,
        float(e in pool.idx.exact),
        sum(bool(v["start"] < f["end"] and v["end"] > f["start"]) for v in b) / 3,
    ]


def suppress(f, score, threshold, mode):
    a = f["attr_id"]
    if mode == "none":
        return False
    if mode in ("conservative", "all") and (
        a == "110010" or (a == "110012" and (f.get("min") or f.get("max") or 0) > 12)
    ):
        return True
    return mode in ("neural", "all") and score < threshold


def build():
    dest = RUN / "v3"
    dest.mkdir(exist_ok=True, mode=0o700)
    prior = RUN.parent / "text2filter_n10"
    hist = train_rows(prior)
    src = catalog_values(ARCHIVE)
    pool = Extended(Catalog(src), src, [])
    base = {r["query"]: r["current"] for r in read(prior / "base.jsonl")}
    groups = [
        hist + read_rows(prior / "test_labels.jsonl") + read_rows(prior / "dev_labels.jsonl"),
        read_rows(RUN / "dev_manifest.jsonl"),
        read_rows(RUN / "test_manifest.jsonl"),
    ]
    families = close_families(set(base))
    ids = {k: i for i, k in enumerate(sorted(set(families.values())))}
    assert not {families[r["query"]] for r in groups[0]} & {
        families[r["query"]] for r in groups[1] + groups[2]
    }
    x = []
    y = []
    s = []
    family = []
    offsets = []
    for j, group in enumerate(groups):
        offsets = []
        for r in group:
            q = r["query"]
            fields = base[q]
            offsets.append(dict(id=r["id"], start=len(x), size=len(fields)))
            for f in fields:
                x.append(vector(q, fields, f, pool))
                y.append(int(filter_key(f) in values(r)) if j == 0 else -1)
                s.append(j)
                family.append(ids[families[q]])
        if j > 0:
            atomic_rows(dest / ("dev.jsonl" if j == 1 else "test.jsonl"), offsets)
    print(Counter(y))
    np.savez(
        dest / "features.npz",
        x=np.array(x, np.float32),
        y=np.array(y),
        split=np.array(s),
        family=np.array(family),
    )


if __name__ == "__main__":
    os.umask(0o077)
    build()
