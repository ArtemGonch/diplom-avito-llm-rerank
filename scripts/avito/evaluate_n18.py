"""Reweight unchanged N17 substrata and add independent labels for every new difference."""

import os
import numpy as np
from seal_n18 import D, PREV, index, read_json, write_json, fingerprint, key
from evaluate_n17 import verify, scores, decision
from avito_text2filter.n10.metrics import paired, quality


def load():
    protocol = read_json(D / "design.json")
    if any(fingerprint(D / k) != v for k, v in protocol["hashes"].items()):
        raise ValueError("seal")
    _, first = verify()
    old = {r["id"]: r for r in first}
    new = index(D / "test_labels.jsonl")
    manifest = index(D / "test_manifest.jsonl")
    panel = index(D / "panel.jsonl")
    if (
        old.keys() & new.keys()
        or old.keys() | new.keys() != panel.keys()
        or new.keys() != manifest.keys()
    ):
        raise ValueError("overlap or missing labels")
    for i, r in (old | new).items():
        p = panel[i]
        if (
            p["query"] != r["query"]
            or p["base"] != r["base"]
            or (i in old and key(r["combined"]) != key(p["rules"]))
        ):
            raise ValueError("mismatch")
        if i in new and any(r[k] != v for k, v in p.items()):
            raise ValueError("manifest")
        for k in ("filters", "intent"):
            p[k] = r[k]
    return protocol, list(panel.values())


def evaluate():
    protocol, rows = load()
    groups = protocol["groups"]
    stats = scores(rows, groups)
    clean = [r for r in rows if r["intent"] != "parts"]
    w = np.array([groups[r["group"]][0] / groups[r["group"]][1] for r in clean])

    def values(k):
        return [key(r[k]) for r in clean]

    stats["clean"]["restored"] = quality(values("filters"), values("restored"), w)
    # Secondary safeguard: also resample fully enumerated differences for this contrast.
    ci = paired(
        values("filters"),
        values("rules"),
        values("combined"),
        w,
        [r["group"] for r in clean],
        draws=10000,
    )
    stats["vs17"] = ci
    stats["agreement"] = read_json(D / "test_agreement.json")
    stats["latency"] = read_json(D / "latency.json")
    stats["passes14"] = decision(stats, stats["latency"]["timing"]["combined"]["p95"])
    stats["passes"] = bool(
        stats["passes14"]
        and ci["f1"]["ci"][0] > 0
        and min(ci[k]["ci"][0] for k in ("recall", "precision", "exact")) >= -0.01
    )
    stats["choice"] = (
        "N18"
        if stats["passes"]
        else "N17"
        if read_json(PREV / "aggregate.json")["passes"]
        else "N14"
    )
    write_json(D / "aggregate.json", stats)
    print(
        stats["clean"],
        stats["effects"]["combined"],
        ci["f1"],
        stats["risk_upper"],
        stats["choice"],
    )


if __name__ == "__main__":
    os.umask(0o077)
    evaluate()
