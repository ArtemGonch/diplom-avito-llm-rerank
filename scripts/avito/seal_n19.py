"""Exploratory audit after N17. Remove rule-only generation fields on confirmation."""

from seal_n18 import (
    D as PRIOR,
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
)
from n18_model import Repair
import os

D = PRIOR.parent / "text2filter_n19"


def restrict(base, fields):
    return [v for v in fields if v["attr_id"] != "110005" or v in base]


def seal():
    D.mkdir(exist_ok=True)
    if (D / "design.json").exists():
        raise ValueError("sealed")
    seen = index(PRIOR / "panel.jsonl")
    cfg = read_json(PREV / "design.json")["config"]
    own = make_index(read(OLD / "history.jsonl"))
    repair = Repair()
    rows = []
    for r in read(PREV / "frame.jsonl"):
        p = apply(r, cfg, own)
        if restrict(r["base"], p) == p:
            continue
        f = repair.stages(r["query"], r["base"], p, own)[-1]
        rows.append(
            dict(
                id=r["id"],
                query=r["query"],
                base=r["base"],
                combined=f,
                restricted=restrict(r["base"], f),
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
            criteria="Post hoc N17. Require N18 accepted, one-sided exact sign p<0.05 on new non-parts, all-frame net F1 positive and no exact loss. Limited to archive.",
            hashes={p.name: fingerprint(p) for p in D.glob("*.jsonl")},
        ),
    )
    print(len(rows), len(new))


if __name__ == "__main__":
    os.umask(0o077)
    seal()
