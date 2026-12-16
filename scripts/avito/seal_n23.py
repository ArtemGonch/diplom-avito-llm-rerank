"""Audit adjacent qualifiers. N22 and N23 must affect disjoint families."""

import os
from seal_n22 import (
    D as LAST,
    PREV,
    index,
    read,
    read_json,
    OLD,
    apply,
    make_index,
    atomic_rows,
    write_json,
    fingerprint,
    work_packet,
    Repair,
    nested,
    Recovery,
    explicit,
    key,
)
from evaluate_n20 import evaluate
from n23_model import refine
from n22_model import refine as collision

D = LAST.parent / "text2filter_n23"


def seal():
    D.mkdir(exist_ok=True)
    if (D / "design.json").exists():
        raise ValueError("sealed")
    _, seen = evaluate(21, True)
    seen.update(index(LAST / "test_manifest.jsonl"))
    cfg = read_json(PREV / "design.json")["config"]
    own = make_index(read(OLD / "history.jsonl"))
    repair = Repair()
    rec = Recovery(repair, own)
    rows = []
    for r in read(PREV / "frame.jsonl"):
        b = r["base"]
        p = apply(r, cfg, own)
        q = r["query"]
        f = rec.extra(q, nested(repair.stages(q, b, p, own)[-1], repair, own))
        g = refine(q, f)
        h = collision(q, f)
        if key(f) != key(h) and (key(h) != key(refine(q, h)) or key(f) != key(g)):
            raise ValueError("overlap")
        if key(g) == key(f):
            continue
        group = (
            "same"
            if key(p) == key(b) == key(explicit(b)) == key(explicit(p))
            else "implicit"
            if p == b
            else "add"
        )
        rows.append(
            dict(id=r["id"], query=q, base=b, combined=f, restricted=g, previous=group)
        )
    new = [r for r in rows if r["id"] not in seen]
    atomic_rows(D / "audit.jsonl", rows)
    atomic_rows(D / "test_manifest.jsonl", new)
    for k in "ab":
        atomic_rows(D / f"test_{k}_blind.jsonl", work_packet(new))
    write_json(
        D / "design.json",
        dict(
            criteria="Secondary census. Each blind packet and arbitration must improve on fresh non-parts, one-sided sign p<.05 on new non-parts. F1 increase and no exact loss on updated finite frame. No empty activations. Latency p95 <=40ms. Limited to observed catalog.",
            hashes={p.name: fingerprint(p) for p in D.glob("*.jsonl")},
        ),
    )
    print(len(rows), len(new))


if __name__ == "__main__":
    os.umask(0o077)
    seal()
