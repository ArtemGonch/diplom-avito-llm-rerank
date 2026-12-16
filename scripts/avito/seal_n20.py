"""Secondary census of a literal make nested inside another producer's model."""

from seal_n19 import (
    D as P,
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
)
from n18_model import MAKE, MODEL, _key
from run_text2filter_n17 import explicit
from collections import Counter
import os

D = P.parent / "text2filter_n20"


def nested(fields, repair, owners):
    ms = [x for x in fields if x["attr_id"] == MAKE]
    vs = [x for x in fields if x["attr_id"] == MODEL]
    if len(ms) != 1 or len(vs) != 1:
        return fields
    m, v = ms[0], vs[0]
    if not v["start"] < m["start"] < m["end"] <= v["end"]:
        return fields
    by_name = repair.catalog._v4_model_makes.get(_key(v["value_name"]))
    known = {getattr(by_name, "value_id", None), owners.get(v["value_id"])} - {None}
    if len(known) == 1 and m["value_id"] not in known:
        return [x for x in fields if x != m]
    return fields


def seal():
    D.mkdir(exist_ok=True)
    if (D / "design.json").exists():
        raise ValueError("sealed")
    seen = index(PRIOR / "panel.jsonl") | index(P / "test_manifest.jsonl")
    cfg = read_json(PREV / "design.json")["config"]
    own = make_index(read(OLD / "history.jsonl"))
    repair = Repair()
    rows = []
    for r in read(PREV / "frame.jsonl"):
        b = r["base"]
        p = apply(r, cfg, own)
        if not any(x["attr_id"] == MAKE and x["start"] > 0 for x in p):
            continue
        f = repair.stages(r["query"], b, p, own)[-1]
        g = nested(f, repair, own)
        if g == f:
            continue
        group = "same" if p == b == explicit(b) else "implicit" if p == b else "add"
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
            criteria="Post hoc after N18. Both independent annotations must each reduce errors, blind adjudication wins > losses in fresh non-parts, all-frame net F1 positive and no exact loss. Specific to affected models on fixed archive. No independent model-level generalization.",
            hashes={p.name: fingerprint(p) for p in D.glob("*.jsonl")},
        ),
    )
    print(len(rows), len(new), Counter(r["previous"] for r in new))


if __name__ == "__main__":
    os.umask(0o077)
    seal()
