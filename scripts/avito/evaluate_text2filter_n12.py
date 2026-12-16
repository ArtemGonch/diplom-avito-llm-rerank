"""Estimate paired changes over the N12 frame, correcting for enriched sampling."""

import os
from collections import Counter
import numpy as np
from run_text2filter_n12 import D, write_json, fingerprint
from run_text2filter_n10 import read_json, filter_key, index
from avito_text2filter.n10.metrics import counts, quality, ratios, NAMES
from avito_text2filter.n9_eval import exact_count_interval
import run_text2filter_n12


def assess(rows, groups, draws=10000):
    if Counter(r["group"] for r in rows) != {k: n for k, (_, n) in groups.items()}:
        raise ValueError("frame")

    def fields(r, *keys):
        return {filter_key(f) for k in keys for f in r[k]}

    target = [fields(r, "filters") for r in rows]
    predictions = {
        k: [fields(r, "base", *add) for r in rows]
        for k, add in [
            ("locked", ()),
            ("model", ("model",)),
            ("unlock", ("unlock",)),
            ("combined", ("model", "unlock")),
        ]
    }
    w = np.array([groups[r["group"]][0] / groups[r["group"]][1] for r in rows])
    clean = np.array([r["intent"] != "parts" for r in rows])

    def stats(mask, weight):
        def sub(seq):
            return [seq[i] for i in np.flatnonzero(mask)]

        return {
            k: quality(sub(target), sub(v), weight[mask])
            for k, v in predictions.items()
        }

    out = dict(
        clean=stats(clean, w),
        raw=stats(np.ones(len(rows), bool), w),
        groups=groups,
        sample={},
        draws=draws,
    )
    pair = (
        np.column_stack(
            [counts(target, predictions[k]) for k in ["locked", "combined"]]
        )
        * (w * clean)[:, None]
    )
    rng = np.random.default_rng(26121612)
    total = np.zeros((draws, 20))
    for k, (population, n) in groups.items():
        mask = np.array([r["group"] == k for r in rows])
        out["sample"][k] = stats(mask & clean, np.ones(len(rows)))
        total += rng.multinomial(n, [1 / n] * n, size=draws) @ pair[mask]
    with np.errstate(invalid="ignore"):
        delta = ratios(total[:, 10:]) - ratios(total[:, :10])
    out["paired"] = {}
    for i, k in enumerate(NAMES):
        a, b = [out["clean"][v][k] for v in ["locked", "combined"]]
        if a is not None and b is not None and np.isfinite(delta[:, i]).mean() >= 0.99:
            out["paired"][k] = dict(
                delta=b - a, ci=np.nanquantile(delta[:, i], [0.025, 0.975]).tolist()
            )
    for r in rows:
        if (
            bool(r["unlock"]) != (r["group"] == "unlock")
            or bool(r["model"]) != (r["group"] == "model")
            or (r["unlock"] and r["base"])
            or (r["model"] and not r["base"])
        ):
            raise ValueError("unsafe partition")

    def bound(group, side):
        return exact_count_interval(
            *groups[group], out["sample"][group]["combined"]["empty"], tail=0.025
        )[side]

    num, den = bound("unlock", 1), bound("same", 0)
    out.update(
        risk_upper=num / den if den else None, upper_new_false=num, lower_empty_same=den
    )
    return out


def evaluate():
    design = read_json(D / "design.json")
    if any(fingerprint(D / k) != v for k, v in design["hashes"].items()) or design[
        "code"
    ] != fingerprint(run_text2filter_n12.Path(run_text2filter_n12.__file__)):
        raise ValueError("seal")
    m = index(D / "test_manifest.jsonl")
    labels = index(D / "test_labels.jsonl")
    if m.keys() != labels.keys() or any(
        labels[i][k] != v for i, r in m.items() for k, v in r.items()
    ):
        raise ValueError("manifest")
    result = assess(list(labels.values()), design["groups"])
    result["agreement"] = read_json(D / "test_agreement.json")
    result["timing"] = read_json(D / "latency.json")
    result["passes"] = bool(
        result["paired"]["recall"]["ci"][0] > 0
        and min(result["paired"][k]["ci"][0] for k in ["precision", "exact"]) >= -0.01
        and result["risk_upper"] is not None
        and result["risk_upper"] <= 0.01
        and result["timing"]["combined"]["p95"] <= 40
        and not result["timing"]["mismatches"]
    )
    print(result["clean"], result["paired"], result["risk_upper"], result["passes"])
    write_json(D / "aggregate.json", result)


if __name__ == "__main__":
    os.umask(0o077)
    evaluate()
