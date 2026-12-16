"""Common reporting panel. This is post-selection analysis, not a new held-out test."""

import os
import numpy as np
from evaluate_n20 import evaluate, Selected, quality, key, nested
from n22_model import refine as collision
from n23_model import refine as suffix
from seal_n19 import restrict
from seal_n23 import D, write_json
from n17_frame import atomic_rows


def common():
    last, rows = evaluate(23, True)
    model = Selected(23)
    groups = last["groups"]
    examples = []
    for r in rows.values():
        q = r["query"]
        p = model.predict(q)
        f = p["combined"]
        a = nested(f, model.repair, model.owners)
        b = model.rec.extra(q, a)
        c = collision(q, b)
        d = suffix(q, c)
        if key(d) != key(r["restricted"]) or key(p["base"]) != key(r["base"]):
            raise ValueError("replay")
        if r["intent"] == "parts":
            continue
        examples.append(
            dict(
                query=q,
                ref=r["filters"],
                group=r["group"],
                N14=r["base"],
                N17=p["rules"],
                N18=f,
                N19=restrict(r["base"], f),
                N20=a,
                N21=b,
                N22=c,
                N23=d,
            )
        )
    w = np.array([groups[r["group"]][0] / groups[r["group"]][1] for r in examples])
    y = [key(r["ref"]) for r in examples]
    metrics = {
        k: quality(y, [key(r[k]) for r in examples], w)
        for k in examples[0]
        if k.startswith("N")
    }
    if metrics["N23"] != last["clean"]["restricted"]:
        raise ValueError("alignment")
    atomic_rows(D / "examples.jsonl", examples)
    write_json(D / "common.json", metrics)
    print(len(rows), len(examples), {k: v["f1"] for k, v in metrics.items()})


if __name__ == "__main__":
    os.umask(0o077)
    common()
