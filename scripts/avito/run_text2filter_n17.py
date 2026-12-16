"""Constrained additions from three sets of Astra rules, selected on N16 only."""

from collections import defaultdict, Counter
import os, re
import numpy as np
from n17_frame import D, OLD, read, filter_key, ARMS
from run_text2filter_n10 import index, quality, weights, write_json
from avito_text2filter.n6 import spelling_key
from avito_text2filter.n9 import _parts

MAKE, MODEL = "110000", "110001"


def make_index(rows):
    observed = defaultdict(lambda: defaultdict(set))
    for r in rows:
        fs = r["filters"]
        makes = {f["value_id"] for f in fs if f["attr_id"] == MAKE}
        if len(makes) == 1:
            for f in fs:
                if f["attr_id"] == MODEL:
                    observed[f["value_id"]][next(iter(makes))].add(r["family"])
    return {
        k: next(iter(v))
        for k, v in observed.items()
        if len(v) == 1 and len(next(iter(v.values()))) >= 2
    }


def refine(q, base, lists, owners, *, guard=True, unlock=False, votes=1):
    if (not base and not unlock) or _parts(q):
        return base
    by = {v["attr_id"]: v for v in base}
    options = defaultdict(dict)
    seen = Counter()
    for fs in lists:
        for f in fs:
            a = f["attr_id"]
            if a in by:
                continue
            k = filter_key(f)
            options[a].setdefault(k, f)
            seen[k] += 1
    extra = []
    for a, items in options.items():
        if len(items) != 1:
            continue
        k, f = next(iter(items.items()))
        count = seen[k]
        if count < votes:
            continue
        if not base:
            if count < 2 or a not in (MAKE, MODEL, "price", "110012"):
                continue
            if a in (MAKE, MODEL) and (
                len(spelling_key(f["evidence"])) < 4 or f["evidence"].isdigit()
            ):
                continue
        if guard:
            if a == "164669" and len(re.findall(r"(?<!\d)(?:19|20)\d\d(?!\d)", q)) != 1:
                continue
            if (
                a == MODEL
                and MAKE in by
                and owners.get(f["value_id"], by[MAKE]["value_id"])
                != by[MAKE]["value_id"]
            ):
                continue
            if a == MAKE and MODEL in by:
                if owners.get(by[MODEL]["value_id"], f["value_id"]) != f["value_id"]:
                    continue
                if spelling_key(f["evidence"]) == spelling_key(by[MODEL]["evidence"]):
                    continue
            if a == "110012" and (f.get("min") or f.get("max") or 0) > 12:
                continue
            if a == "110010":
                continue
        extra.append(f)
    return base + extra


def configs():
    for keys in [ARMS[:1], ARMS[1:2], ARMS[2:], ARMS[:2], ARMS]:
        for guard in (False, True):
            for unlock in (False, True):
                for v in [1, 2] if len(keys) > 1 else [1]:
                    if unlock and len(keys) < 2:
                        continue
                    yield dict(keys=keys, guard=guard, unlock=unlock, votes=v)


def apply(r, c, owners):
    return refine(
        r["query"],
        r["base"],
        [r[k] for k in c["keys"]],
        owners,
        **{k: c[k] for k in ["guard", "unlock", "votes"]},
    )


def dev():
    labels = [r for r in read(OLD / "test_labels.jsonl") if r["intent"] != "parts"]
    data = {a: index(OLD / f"{a}_pred.jsonl") for a in ["qwen"] + ARMS}
    rows = [
        dict(
            query=r["query"],
            base=data["qwen"][r["id"]]["pred"]["cascade"],
            **{a: data[a][r["id"]]["pred"]["both"] for a in ARMS},
        )
        for r in labels
    ]
    owners = make_index(read(OLD / "history.jsonl"))
    y = [set(map(filter_key, r["filters"])) for r in labels]
    w = np.array(weights(labels))

    def score(p):
        return quality(y, [set(map(filter_key, v)) for v in p], w)

    baseline = score([r["base"] for r in rows])
    results = []
    for c in configs():
        out = [apply(r, c, owners) for r in rows]
        m = score(out)
        results.append(
            dict(
                config=c,
                metrics=m,
                eligible=m["precision"] >= baseline["precision"] - 0.01
                and m["exact"] >= baseline["exact"]
                and m["false_apply"] <= baseline["false_apply"] + 0.005,
            )
        )
    ranked = sorted(
        [r for r in results if r["eligible"]], key=lambda r: -r["metrics"]["f1"]
    )
    for r in ranked[:8]:
        print(
            r["config"],
            *[
                round(r["metrics"][k] * 100, 3)
                for k in ("precision", "recall", "f1", "exact", "false_apply")
            ],
        )
    return dict(baseline=baseline, experiments=results, selected=ranked[0]["config"])


if __name__ == "__main__":
    os.umask(0o077)
    write_json(D / "dev.json", dev())


def explicit(fields):
    def implied(f):
        return (
            f["attr_id"] == MAKE
            and f["start"] == 0
            and f["evidence"].lower() != f.get("value_name", "").lower()
            and any(
                g["attr_id"] == MODEL and g["start"] == 0 and g["end"] >= f["end"]
                for g in fields
            )
        )

    return [f for f in fields if not implied(f)]
