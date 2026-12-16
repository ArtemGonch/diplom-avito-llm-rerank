"""Fresh differential audit of two fixed N11 extensions."""

import os, random, sys
from argparse import Namespace
from collections import Counter
from pathlib import Path
import numpy as np
from run_text2filter_n11 import (
    RUN,
    ARCHIVE,
    SEED,
    exclusions,
    make_panel,
    read_frequencies,
    atomic_rows,
    fingerprint,
    work_packet,
    write_json,
)
from run_text2filter_n10 import read, train_rows, catalog_values
from avito_text2filter import Catalog
from avito_text2filter.n11.extended import Extended, MAKE, MODEL, spelling_key

D = RUN.parent / "text2filter_n12"


def allow(fields):
    return any(
        f["attr_id"] == "price"
        or (
            f["attr_id"] in (MAKE, MODEL)
            and len(spelling_key(f["evidence"])) >= 4
            and spelling_key(f["evidence"]) != spelling_key(f["value_name"])
        )
        for f in fields
    )


def build():
    if (D / "panel.jsonl").exists():
        raise ValueError("exists")
    D.mkdir(mode=0o700, exist_ok=True)
    prior = RUN.parent / "text2filter_n10"
    blocked = exclusions(Namespace(run=RUN.parent / "text2filter_n9"), test=True)
    for folder in ("text2filter_n9", "text2filter_iterations", "text2filter_n10"):
        for p in (RUN.parent / folder).rglob("*manifest.jsonl"):
            blocked.update(r["query"] for r in read(p) if r.get("query"))
    seen = {
        r["id"]
        for p in [*RUN.glob("*manifest.jsonl"), RUN / "risk_blind.jsonl"]
        for r in read(p)
    }
    panel = [
        r
        for r in make_panel(read_frequencies(ARCHIVE), blocked, seed=SEED)
        if r["id"] not in seen
    ]
    assert len(panel) == 51783, len(panel)
    src = catalog_values(ARCHIVE)
    pool = Extended(Catalog(src), src, train_rows(prior))
    pred = {r["query"]: r for r in read(RUN / "predictions.jsonl")}
    rules = {r["query"]: r["combined"]["filters"] for r in read(prior / "cpu.jsonl")}
    x = []
    for r in panel:
        q = r["query"]
        p = pred[q]
        old = p["filters"] if p["current"] else []
        r["base"] = old
        r["unlock"] = p["filters"] if not p["current"] and allow(p["filters"]) else []
        r["opts"] = []
        makes = {v["value_id"] for v in old if v["attr_id"] == MAKE}
        if len(makes) != 1 or any(v["attr_id"] == MODEL for v in old):
            continue
        for o in pool.options(q, p["current"], rules[q]):
            f = o["field"]
            if f["attr_id"] != MODEL:
                continue
            owner = pool.owner(f)
            if owner and owner.value_id in makes:
                r["opts"].append([len(x), f])
                x.append(o["x"])
    print(len(panel), len(x), sum(bool(r["unlock"]) for r in panel))
    for v in ["v2", "v6"]:
        (D / v).mkdir(mode=0o700, exist_ok=True)
        a = dict(np.load(RUN / v / "features.npz"))
        for k, t in dict(
            x=x, y=[-1] * len(x), family=np.arange(len(x)), split=[3] * len(x)
        ).items():
            a[k] = np.concatenate([a[k], np.asarray(t, dtype=a[k].dtype)])
        np.savez(D / v / "features.npz", **a)
    atomic_rows(D / "panel.jsonl", panel)


def cascade(opts, scores):
    picks = []
    for head in scores:
        best = sorted([(float(head[i]), i, f) for i, f in opts], reverse=True)
        if (
            best
            and best[0][0] >= 0.70
            and (len(best) == 1 or best[0][0] - best[1][0] >= 0.05)
        ):
            picks.append(best[0][2])
    return picks[:1] if len({v["value_id"] for v in picks}) == 1 else []


def draw():
    if (D / "design.json").exists():
        raise ValueError("frozen")
    scores = []
    for v in ["v2", "v6"]:
        mask = np.load(D / v / "features.npz")["split"] == 3
        scores.append(np.load(D / v / "scores.npz")["deep"][mask])
    groups = {"unlock": [], "model": [], "same": []}
    for r in read(D / "panel.jsonl"):
        r["model"] = cascade(r.pop("opts"), scores)
        key = "unlock" if r["unlock"] else "model" if r["model"] else "same"
        r["group"] = key
        groups[key].append(r)
    rng = random.Random(26121612)
    packets = [[], []]
    manifest = []
    design = {}
    for k, n in [("unlock", 320), ("model", 180), ("same", 500)]:
        group = groups[k]
        batch = rng.sample(group, min(n, len(group)))
        design[k] = [len(group), len(batch)]
        for i, r in enumerate(batch):
            manifest.append(r)
            packets[i % 2].append(r)
            if i % 5 == 0:
                packets[1 - i % 2].append(r)
    print(design)
    atomic_rows(D / "test_manifest.jsonl", manifest)
    for k, rows in zip("ab", packets):
        rng.shuffle(rows)
        atomic_rows(D / f"test_{k}_blind.jsonl", work_packet(rows))
    write_json(
        D / "design.json",
        dict(
            groups=design,
            criteria="combined vs locked: paired 95% recall lower > 0, precision and exact lower >= -1pp, new false upper <= 1pp, CPU p95 <=40ms",
            hashes={
                str(p.relative_to(D)): fingerprint(p)
                for p in [*D.glob("*.jsonl"), *D.glob("v*/*.npz")]
            },
            code=fingerprint(Path(__file__)),
        ),
    )


if __name__ == "__main__":
    os.umask(0o077)
    {"build": build, "draw": draw}[sys.argv[1]]()
