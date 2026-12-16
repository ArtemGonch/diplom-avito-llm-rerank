"""Finite-frame estimates over a differential sample, weighted by inverse sampling rates."""

import os
from collections import Counter
from pathlib import Path
import numpy as np
from n17_frame import D, SEED, filter_key
from prepare_n16 import fingerprint, write_json
from run_text2filter_n10 import index, read_json
from avito_text2filter.n10.metrics import quality, counts, ratios, NAMES
from avito_text2filter.n9_eval import exact_count_interval

ARMS = ["base", "rules", "explicit", "combined"]


def verify():
    protocol = read_json(D / "design.json")
    for folder, files in [
        (D, protocol["hashes"]),
        (Path(__file__).parent, protocol["code"]),
    ]:
        if any(fingerprint(folder / name) != digest for name, digest in files.items()):
            raise ValueError("seal")
    m = index(D / "test_manifest.jsonl")
    labels = index(D / "test_labels.jsonl")
    if m.keys() != labels.keys() or any(
        labels[i][k] != v for i, r in m.items() for k, v in r.items()
    ):
        raise ValueError("manifest")
    return protocol, list(labels.values())


def scores(rows, groups, draws=10000):
    if Counter(r["group"] for r in rows) != {k: n for k, (_, n) in groups.items()}:
        raise ValueError("size")
    if groups["unlock"][0] != groups["unlock"][1]:
        raise ValueError("activation census")
    w = np.array([groups[r["group"]][0] / groups[r["group"]][1] for r in rows])
    clean = np.array([r["intent"] != "parts" for r in rows])
    ref = [set(map(filter_key, r["filters"])) for r in rows]
    predictions = {k: [set(map(filter_key, r[k])) for r in rows] for k in ARMS}
    for r in rows:
        if bool(not r["base"] and r["combined"]) != (r["group"] == "unlock"):
            raise ValueError("activation")

    def stats(mask, weights):
        def subset(x):
            return [x[i] for i in np.flatnonzero(mask)]

        return {
            k: quality(subset(ref), subset(v), weights[mask])
            for k, v in predictions.items()
        }

    result = dict(
        clean=stats(clean, w),
        all=stats(np.ones(len(rows), bool), w),
        traffic=stats(clean, w * np.array([r["study"]["family_count"] for r in rows])),
        groups=groups,
        by_group={},
        draws=draws,
    )
    rng = np.random.default_rng(SEED)
    values = (
        np.column_stack([counts(ref, predictions[k]) for k in ARMS])
        * (clean * w)[:, None]
    )
    total = np.zeros((draws, values.shape[1]))
    for k, (population, n) in groups.items():
        mask = np.array([r["group"] == k for r in rows])
        result["by_group"][k] = stats(mask & clean, np.ones(len(rows)))
        if population == n:
            total += values[mask].sum(axis=0)
        else:
            total += rng.multinomial(n, [1 / n] * n, size=draws) @ values[mask]
    effects = {}
    for i, k in enumerate(ARMS[1:], 1):
        boot = ratios(total[:, i * 10 : (i + 1) * 10]) - ratios(total[:, :10])
        diff = [
            len(t ^ a) - len(t ^ b)
            for t, a, b, keep in zip(ref, predictions["base"], predictions[k], clean)
            if keep
        ]
        effects[k] = dict(
            wins=sum(x > 0 for x in diff),
            losses=sum(x < 0 for x in diff),
            metrics={
                j: dict(
                    delta=result["clean"][k][j] - result["clean"]["base"][j],
                    ci=np.quantile(boot[:, idx], [0.025, 0.975]).tolist(),
                )
                for idx, j in enumerate(NAMES)
            },
        )
    num = result["by_group"]["unlock"]["combined"]["empty"]
    den = exact_count_interval(
        *groups["same"], result["by_group"]["same"]["base"]["empty"], tail=0.05
    )[0]
    return dict(
        result,
        effects=effects,
        new_false=num,
        lower_empty=den,
        risk_upper=num / den if den else None,
    )


def decision(stats, latency):
    ci = stats["effects"]["combined"]["metrics"]
    return bool(
        ci["f1"]["ci"][0] > 0
        and min(ci[k]["ci"][0] for k in ("precision", "recall", "exact")) >= -0.01
        and stats["risk_upper"] is not None
        and stats["risk_upper"] <= 0.01
        and latency <= 40
    )


def evaluate():
    design, rows = verify()
    result = scores(rows, design["groups"])
    result["latency"] = read_json(D / "latency.json")
    result["agreement"] = read_json(D / "test_agreement.json")
    result["selected"] = design["config"]
    result["passes"] = decision(result, result["latency"]["timing"]["combined"]["p95"])
    print(
        result["clean"],
        result["effects"]["combined"],
        result["new_false"],
        result["risk_upper"],
        result["passes"],
    )
    write_json(D / "aggregate.json", result)


if __name__ == "__main__":
    os.umask(0o077)
    evaluate()
