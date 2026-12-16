"""Final secondary audit. Test all remaining corrections together."""

import os
from seal_n21 import (
    D as PREVIOUS,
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
from n22_model import refine

D = PREVIOUS.parent / "text2filter_n22"


def seal():
    D.mkdir(exist_ok=True)
    if (D / "design.json").exists():
        raise ValueError("sealed")
    _, seen = evaluate(20, True)
    seen.update(index(PREVIOUS / "test_manifest.jsonl"))
    disjoint = set(index(PREVIOUS / "audit.jsonl"))
    control = "N21"
    cfg = read_json(PREV / "design.json")["config"]
    own = make_index(read(OLD / "history.jsonl"))
    repair = Repair()
    rec = Recovery(repair, own)
    rows = []
    for r in read(PREV / "frame.jsonl"):
        b = r["base"]
        p = apply(r, cfg, own)
        f = nested(repair.stages(r["query"], b, p, own)[-1], repair, own)
        if control == "N21":
            f = rec.extra(r["query"], f)
        g = refine(r["query"], f)
        if key(g) == key(f):
            continue
        if r["id"] in disjoint:
            raise ValueError("overlap")
        if not f:
            raise ValueError("activation")
        group = (
            "same"
            if key(p) == key(b) == key(explicit(b)) == key(explicit(p))
            else "implicit"
            if p == b
            else "add"
        )
        rows.append(
            dict(
                id=r["id"],
                query=r["query"],
                base=b,
                combined=f,
                restricted=g,
                previous=group,
            )
        )
    new = [r for r in rows if r["id"] not in seen]
    atomic_rows(D / "audit.jsonl", rows)
    atomic_rows(D / "test_manifest.jsonl", new)
    for k in "ab":
        atomic_rows(D / f"test_{k}_blind.jsonl", work_packet(new))
    write_json(
        D / "design.json",
        dict(
            control=control,
            criteria="Secondary census. Independently for each of volume and farmer. Each blind packet and arbitration must improve on fresh non-parts, one-sided sign p<.05 on new non-parts. F1 increase and no exact loss on updated finite frame. No empty activations. Latency p95 <=40ms.",
            hashes={p.name: fingerprint(p) for p in D.glob("*.jsonl")},
        ),
    )
    print(len(rows), len(new))


if __name__ == "__main__":
    os.umask(0o077)
    seal()
