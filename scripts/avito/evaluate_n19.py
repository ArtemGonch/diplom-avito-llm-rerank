"""Small secondary test. Conditional on the fixed frame, enumerate all affected filters."""

from math import comb
from collections import Counter
import os
import numpy as np
from seal_n19 import D, PRIOR, PREV, read_json, index, fingerprint, write_json, restrict
from evaluate_n18 import load, key, quality


def sign(w, l):
    n = w + l
    return sum(comb(n, k) for k in range(w, n + 1)) / 2**n


def evaluate():
    design = read_json(D / "design.json")
    if any(fingerprint(D / k) != v for k, v in design["hashes"].items()):
        raise ValueError("seal")
    config, rows = load()
    first = index(PREV / "test_manifest.jsonl")
    old = {r["id"]: r for r in rows}
    audit = index(D / "audit.jsonl")
    new = index(D / "test_labels.jsonl")
    if set(audit) - set(old) != set(new):
        raise ValueError("bad audit")
    groups = {k: list(v) for k, v in config["groups"].items()}
    counts = {k: Counter() for k in ("n17", "n18", "fresh", "all")}
    changed = []
    for i, r in audit.items():
        x = new[i] if i in new else old[i]
        if (
            x["query"] != r["query"]
            or key(x["combined"]) != key(r["combined"])
            or restrict(x["base"], x["combined"]) != r["restricted"]
        ):
            raise ValueError("prediction")
        group = "fresh" if i in new else "n17" if i in first else "n18"
        if i in new:
            # Previously unobserved, nonempty N17 additions with no N18 changes.
            if not r["base"] or r["combined"] == r["base"]:
                raise ValueError("not add")
            groups["add"][0] -= 1
        else:
            g = x["group"]
            groups[g][0] -= 1
            groups[g][1] -= 1
        x["group"] = "audit"
        f = key(x["filters"])
        before = len(key(r["combined"]) ^ f)
        after = len(key(r["restricted"]) ^ f)
        outcome = (
            "parts"
            if x["intent"] == "parts"
            else "wins"
            if before > after
            else "losses"
            if before < after
            else "ties"
        )
        for g in [group, "all"]:
            counts[g][outcome] += 1
        changed.append(dict(**r, filters=x["filters"], outcome=outcome, source=group))
    groups["audit"] = [len(audit)] * 2
    clean = [r for r in rows + list(new.values()) if r["intent"] != "parts"]
    w = np.array([groups[r["group"]][0] / groups[r["group"]][1] for r in clean])
    y = [key(r["filters"]) for r in clean]
    scores = {
        k: quality(
            y,
            [
                key(r[k] if k != "restricted" else restrict(r["base"], r["combined"]))
                for r in clean
            ],
            w,
        )
        for k in ("base", "combined", "restricted")
    }
    a, b = scores["combined"], scores["restricted"]
    h = counts["fresh"]
    p = sign(h["wins"], h["losses"])
    prev = read_json(PRIOR / "aggregate.json")["choice"]
    passed = (
        prev == "N18" and p < 0.05 and b["f1"] > a["f1"] and b["exact"] >= a["exact"]
    )
    result = dict(
        clean=scores,
        counts=counts,
        sign_p=p,
        groups=groups,
        choice="N19" if passed else prev,
        agreement=read_json(D / "test_agreement.json"),
    )
    write_json(D / "aggregate.json", result)
    print(result)
    return result, changed


if __name__ == "__main__":
    os.umask(0o077)
    evaluate()
