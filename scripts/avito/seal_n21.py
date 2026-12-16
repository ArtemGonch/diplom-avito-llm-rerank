"""Last extension of the audit panel, including all changes after N20."""

from seal_n20 import (
    D as LAST,
    P,
    PRIOR,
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
)
from n21_model import Recovery
from run_text2filter_n17 import explicit
from seal_n17 import key
from collections import Counter
import os

D = P.parent / "text2filter_n21"


def seal():
    D.mkdir(exist_ok=True)
    if (D / "design.json").exists():
        raise ValueError("sealed")
    seen = (
        index(PRIOR / "panel.jsonl")
        | index(P / "test_manifest.jsonl")
        | index(LAST / "test_manifest.jsonl")
    )
    cfg = read_json(PREV / "design.json")["config"]
    own = make_index(read(OLD / "history.jsonl"))
    repair = Repair()
    rec = Recovery(repair, own)
    control = read_json(LAST / "aggregate.json")["choice"]
    rows = []
    for r in read(PREV / "frame.jsonl"):
        b = r["base"]
        p = apply(r, cfg, own)
        if not any(x["attr_id"] == "110000" for x in p):
            continue
        f = repair.stages(r["query"], b, p, own)[-1]
        if control == "N20":
            f = nested(f, repair, own)
        g = rec.extra(r["query"], f)
        if key(g) == key(f):
            continue
        if not f or len(g) != len(f) + 1:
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
            criteria="Secondary census. Each blind packet and arbitration must improve on fresh non-parts, one-sided sign p<.05 on new non-parts. F1 increase and no exact loss on updated finite frame. No empty activations. Latency p95 <=40ms.",
            hashes={p.name: fingerprint(p) for p in D.glob("*.jsonl")},
        ),
    )
    print(len(rows), len(new), Counter(r["previous"] for r in new))


if __name__ == "__main__":
    os.umask(0o077)
    seal()
