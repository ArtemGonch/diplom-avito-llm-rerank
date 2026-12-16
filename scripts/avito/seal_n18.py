"""Stratify N17 further by N18 changes. Census of changes, original sample elsewhere."""

import os, random
from collections import Counter
from n17_frame import D as PREV, OLD, read, atomic_rows
from run_text2filter_n17 import make_index, explicit, apply
from prepare_n16 import work_packet, fingerprint, write_json
from run_text2filter_n10 import index, read_json
from n18_model import Repair
from seal_n17 import key

D = PREV.parent / "text2filter_n18"
SEED = 26121618


def seal():
    D.mkdir(exist_ok=True)
    if (D / "design.json").exists():
        raise ValueError("sealed")
    repair = Repair()
    cfg = read_json(PREV / "design.json")["config"]
    own = make_index(read(OLD / "history.jsonl"))
    first = index(PREV / "test_manifest.jsonl")
    full = Counter()
    sample = Counter()
    rows = []
    new = []
    for r in read(PREV / "frame.jsonl"):
        q = r["query"]
        b = r["base"]
        p = apply(r, cfg, own)
        u = explicit(p)
        a, e, f = repair.stages(q, b, p, own)
        if not b and f and not u:
            raise ValueError("new activation")
        original = (
            "same"
            if key(u) == key(b) == key(explicit(b)) == key(p)
            else "unlock"
            if not b
            else "both"
            if p != b and (u != p or explicit(b) != b)
            else "add"
            if p != b
            else "implicit"
        )
        k = (
            "unlock"
            if original == "unlock" and f
            else "changed"
            if u != f or a != u or e != u
            else original
        )
        if original == "unlock" and not f:
            k = "changed"
        full[k] += 1
        if r["id"] in first:
            if original != first[r["id"]]["group"]:
                raise ValueError("stratum")
        elif k != "changed":
            continue
        row = dict(
            id=r["id"],
            query=q,
            study=r["study"],
            base=b,
            rules=u,
            explicit=e,
            combined=f,
            restored=a,
            group=k,
        )
        sample[k] += 1
        rows.append(row)
        if r["id"] not in first:
            new.append(row)
    sizes = {k: [n, sample[k]] for k, n in full.items()}
    if (
        not all(sample.values())
        or sample["changed"] != full["changed"]
        or sample["unlock"] != full["unlock"]
    ):
        raise ValueError("incomplete")
    atomic_rows(D / "panel.jsonl", rows)
    atomic_rows(D / "test_manifest.jsonl", new)
    rng = random.Random(SEED)
    rng.shuffle(new)
    for i, k in enumerate("ab"):
        batch = [r for j, r in enumerate(new) if j % 2 == i or j % 5 == 0]
        rng.shuffle(batch)
        atomic_rows(D / f"test_{k}_blind.jsonl", work_packet(batch))
    print(sizes, len(new))
    write_json(
        D / "design.json",
        dict(
            groups=sizes,
            seed=SEED,
            hashes={p.name: fingerprint(p) for p in D.glob("*.jsonl")},
            criteria="N17 thresholds vs N14 plus paired positive F1 lower vs N17, precision recall exact lower >= -1pp. No additional activations. Primary candidate N18, N17 fallback.",
        ),
    )


if __name__ == "__main__":
    os.umask(0o077)
    seal()
