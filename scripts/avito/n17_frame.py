"""Remaining families; reuse fixed predictions, recompute rule hits in batches."""

from collections import defaultdict
from bisect import bisect_right
import os, random
import numpy as np
from prepare_n16 import (
    D as OLD,
    P,
    R,
    ARCHIVE,
    train_rows,
    read,
    read_frequencies,
    close_families,
    atomic_rows,
    OLD_SEED,
)
from run_text2filter_n12 import cascade
from run_text2filter_n16 import catalog, Engine, norm, filter_key, matches

D = R / "text2filter_n17"
SEED = 26121617
ARMS = ["expanded", "relaxed", "astra"]


def remaining():
    counts = read_frequencies(ARCHIVE)
    families = close_families(set(counts))
    blocked = {families[r["query"]] for r in train_rows(P)}
    for folder in (P, R / "text2filter_n11"):
        for p in folder.glob("*_manifest.jsonl"):
            blocked.update(families[r["query"]] for r in read(p))
    available = []
    for q in sorted(counts, key=lambda q: (-counts[q], q)):
        if families[q] not in blocked:
            available.append(q)
            blocked.add(families[q])
    weak = random.Random(OLD_SEED).sample(available, 14000)
    hist = {r["query"] for r in read(OLD / "history.jsonl")}
    fam = close_families(set(counts) | hist)
    skip = {fam[q] for q in list(hist) + weak}
    for i in range(12, 17):
        skip.update(
            fam[r["query"]] for r in read(R / f"text2filter_n{i}/test_manifest.jsonl")
        )
    prior = R / "text2filter_n12"
    scores = []
    for v in ["v2", "v6"]:
        mask = np.load(prior / v / "features.npz")["split"] == 3
        scores.append(np.load(prior / v / "scores.npz")["deep"][mask])
    panel = []
    for r in read(prior / "panel.jsonl"):
        if fam[r["query"]] in skip:
            continue
        # N13 and N14 enumerated every change. All such rows are excluded above.
        r["base"] += r.pop("unlock") + cascade(r.pop("opts"), scores)
        panel.append(r)
    if len(panel) != 36975 or len({fam[r["query"]] for r in panel}) != len(panel):
        raise ValueError("frame")
    return panel


def batch_hits(engine, rows):
    starts = []
    parts = []
    n = 0
    for r in rows:
        starts.append(n)
        t = norm(r["query"]) + "\n"
        parts.append(t)
        n += len(t)
    text = "".join(parts)
    by_row = defaultdict(lambda: defaultdict(dict))
    for rule in engine.rules:
        for i in {bisect_right(starts, m.start()) - 1 for m in rule[1].finditer(text)}:
            for f in matches(rule, rows[i]["query"]):
                by_row[i][f["attr_id"]][filter_key(f)] = f
    return [
        [next(iter(v.values())) for v in by_row[i].values() if len(v) == 1]
        for i in range(len(rows))
    ]


def build():
    if (D / "frame.jsonl").exists():
        raise ValueError("already built")
    D.mkdir(mode=0o700, exist_ok=True)
    rows = remaining()
    cat = catalog()
    for arm in ARMS:
        engine = Engine(list(read(OLD / f"{arm}_accepted.jsonl")), cat)
        hits = batch_hits(engine, rows)
        for i in random.Random(SEED).sample(range(len(rows)), 100):
            assert hits[i] == engine(rows[i]["query"])["filters"]
        for r, v in zip(rows, hits):
            r[arm] = v
        print(arm, sum(bool(v) for v in hits), flush=True)
    atomic_rows(D / "frame.jsonl", rows)


if __name__ == "__main__":
    os.umask(0o077)
    build()
