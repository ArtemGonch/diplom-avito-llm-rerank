"""Re-run identity-dependent numeric extraction after entity resolution."""

import os, random, sys
from pathlib import Path
import numpy as np
from run_text2filter_n13 import OUT, D
from run_text2filter_n12 import (
    read,
    cascade,
    atomic_rows,
    work_packet,
    fingerprint,
    write_json,
    MAKE,
    MODEL,
)
from run_text2filter_n10 import filter_key, index, read_json
from avito_text2filter.n11.pool import numeric
from avito_text2filter.n9 import _parts
from avito_text2filter.iterations import add_displacement
from evaluate_text2filter_n13 import compare

DEST = D.parent / "text2filter_n14"


def post(q, b):
    if not any(f["attr_id"] in (MAKE, MODEL) for f in b) or _parts(q):
        return []
    opts = []
    if not any(f["attr_id"] == "164669" for f in b):
        opts.extend(
            f
            for f in numeric(q, True)
            if f["attr_id"] == "164669"
            and not any(g["start"] < f["end"] and g["end"] > f["start"] for g in b)
        )
    try:
        extra = add_displacement(dict(query=q, filters=b, unresolved=[]))["filters"]
    except ValueError as exc:
        if "Several proposed filters" not in str(exc):
            raise
    else:
        opts.extend(f for f in extra if filter_key(f) not in set(map(filter_key, b)))
    return opts


def build():
    if (DEST / "design.json").exists():
        raise ValueError("sealed")
    DEST.mkdir(mode=0o700, exist_ok=True)
    skip = set(index(D / "test_manifest.jsonl")) | set(
        index(OUT / "test_manifest.jsonl")
    )
    scores = []
    for v in ["v2", "v6"]:
        mask = np.load(D / v / "features.npz")["split"] == 3
        scores.append(np.load(D / v / "scores.npz")["deep"][mask])
    rows = []
    total = 0
    for r in read(D / "panel.jsonl"):
        if r["id"] in skip:
            continue
        total += 1
        b = r["base"] + r["unlock"] + cascade(r["opts"], scores)
        opts = post(r["query"], b)
        if opts:
            rows.append(
                dict(
                    query=r["query"],
                    id=r["id"],
                    arms=dict(combined=dict(old=b, new=b + opts, kinds=["repeat"])),
                )
            )
    random.Random(26121614).shuffle(rows)
    print(total, len(rows))
    atomic_rows(DEST / "test_manifest.jsonl", rows)
    for k in "ab":
        atomic_rows(DEST / f"test_{k}_blind.jsonl", work_packet(rows))
    write_json(
        DEST / "design.json",
        dict(
            total=total,
            criteria="net TP > 0, paired sign p<.05 for reduction in symmetric errors, no new activations",
            code=fingerprint(Path(__file__)),
            manifest=fingerprint(DEST / "test_manifest.jsonl"),
        ),
    )


def evaluate():
    design = read_json(DEST / "design.json")
    if design["code"] != fingerprint(Path(__file__)) or design[
        "manifest"
    ] != fingerprint(DEST / "test_manifest.jsonl"):
        raise ValueError("seal")
    m = index(DEST / "test_manifest.jsonl")
    labels = index(DEST / "test_labels.jsonl")
    if m.keys() != labels.keys() or any(
        labels[i][k] != v for i, r in m.items() for k, v in r.items()
    ):
        raise ValueError("manifest")
    result = compare(labels.values(), "combined", "repeat")
    result["passes"] = result["gained"] > result["lost"] and result["p"] < 0.05
    print(result)
    write_json(
        DEST / "aggregate.json",
        dict(
            frame=design["total"],
            agreement=read_json(DEST / "test_agreement.json"),
            results=result,
        ),
    )


if __name__ == "__main__":
    os.umask(0o077)
    {"build": build, "evaluate": evaluate}[sys.argv[1]]()
