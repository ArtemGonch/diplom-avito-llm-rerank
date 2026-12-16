"""One fixed comparison; no model selection on the new test."""

import math
import os
from collections import Counter
from run_text2filter_n11 import (
    RUN,
    ROOT,
    ARCHIVE,
    fingerprint,
    write_json,
    read_frequencies,
)
from run_text2filter_n10 import (
    read_json,
    weights,
    quality,
    values,
    paired,
    index,
    keyed,
)
from avito_text2filter.n9_eval import exact_count_interval


def risk_upper(population, sampled, observed, empty, max_pi):
    if not empty:
        return None
    h = exact_count_interval(population, sampled, observed, tail=0.045)[1]
    lo, hi = 0.0, float(empty)
    for _ in range(60):
        mean = (lo + hi) / 2
        if empty * math.log(empty / mean) - empty + mean > -math.log(0.005):
            lo = mean
        else:
            hi = mean
    return h * max_pi / lo


def risk_sample():
    blind = index(RUN / "risk_blind.jsonl")

    def load(name, ids):
        r = index(RUN / f"risk_{name}.jsonl")
        if r.keys() != ids or any(
            v["query"] != blind[k]["query"]
            or v["label"] not in ("parts", "empty", "applicable")
            for k, v in r.items()
        ):
            raise ValueError("risk packet mismatch")
        return r

    a, b = [load(k, blind.keys()) for k in ("a", "b")]
    disputes = {k for k in a if a[k]["label"] != b[k]["label"]}
    if disputes and not (RUN / "risk_judge.jsonl").exists():
        from text2filter_n6_reference import atomic_rows

        atomic_rows(RUN / "risk_review.jsonl", [blind[k] for k in sorted(disputes)])
        raise ValueError(f"Adjudicate {len(disputes)} cases")
    gold = a | (load("judge", disputes) if disputes else {})
    return dict(
        n=len(gold),
        disputes=len(disputes),
        counts=Counter(r["label"] for r in gold.values()),
    )


def evaluate():
    seal = read_json(RUN / "seal.json")
    for p, sha in seal["hashes"].items():
        if fingerprint(ROOT / p) != sha:
            raise ValueError(f"Frozen input changed: {p}")
    design = read_json(RUN / "design.json")
    if design["archive"] != fingerprint(ARCHIVE):
        raise ValueError("archive")
    risk = risk_sample()
    counts = read_frequencies(ARCHIVE)
    outputs = keyed(RUN / "predictions.jsonl", counts)
    labels = index(RUN / "test_labels.jsonl")
    manifest = index(RUN / "test_manifest.jsonl")
    if (
        labels.keys() != manifest.keys()
        or labels.keys() & index(RUN / "dev_manifest.jsonl").keys()
    ):
        raise ValueError("overlap or incomplete")
    pi = {
        k: s["test"] / (s["families"] - design["dev"][k]["test"])
        for k, s in design["test"].items()
    }
    for uid, r in labels.items():
        if any(r[k] != v for k, v in manifest[uid].items()):
            raise ValueError("manifest mismatch")
        r["study"]["probability"] = pi[r["study"]["stratum"]]
    raw = list(labels.values())
    clean = [r for r in raw if r["intent"] != "parts"]
    metrics = {}
    for s, rows in [
        ("raw", raw),
        ("clean", clean),
        (
            "supported",
            [
                r
                for r in clean
                if r["intent"] == "car"
                and r["filters"]
                and not r["unresolved"]
                and not r["extra"]
            ],
        ),
    ]:
        target = list(map(values, rows))
        left = [values(dict(filters=outputs[r["query"]]["current"])) for r in rows]
        right = [values(outputs[r["query"]]) for r in rows]
        metrics[s] = {}
        for mode in ("families", "events"):
            w = weights(rows, mode == "events")
            metrics[s][mode] = dict(
                current=quality(target, left, w), new=quality(target, right, w)
            )
        if s == "clean":
            contrast = paired(
                target,
                left,
                right,
                weights(rows),
                [r["study"]["stratum"] for r in rows],
            )
            risk["upper"] = risk_upper(
                seal["risk_population"],
                risk["n"],
                risk["counts"]["empty"],
                sum(not g for g in target),
                max(pi.values()),
            )
            risk["population"] = seal["risk_population"]
            risk["observed_new_false"] = sum(
                not a and bool(b) and not g for a, b, g in zip(left, right, target)
            )
            risk["observed_fixed_false"] = sum(
                bool(a) and not b and not g for a, b, g in zip(left, right, target)
            )
    latency = read_json(RUN / "latency.json")
    passes = (
        all(contrast[k]["reliable"] for k in ("precision", "recall", "exact"))
        and contrast["recall"]["ci"][0] > 0
        and min(contrast[k]["ci"][0] for k in ("precision", "exact")) >= -0.01
        and risk["upper"] is not None
        and risk["upper"] <= 0.01
        and latency["p95"] <= 40
    )
    result = dict(
        metrics=metrics,
        paired=contrast,
        risk=risk,
        latency=latency,
        accepted=passes,
        dev=read_json(RUN / "runtime_dev.json"),
        agreement=read_json(RUN / "test_agreement.json"),
        coverage={
            k: dict(
                texts=sum(bool(r[k]) for r in outputs.values()),
                events=sum(counts[q] for q, r in outputs.items() if r[k]),
            )
            for k in ("current", "filters")
        },
    )
    write_json(RUN / "metrics.json", result)
    print(metrics["clean"]["families"], risk, passes)
    print({k: (v["delta"], v["ci"]) for k, v in contrast.items()})


if __name__ == "__main__":
    os.umask(0o077)
    evaluate()
