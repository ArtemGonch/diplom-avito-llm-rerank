"""Exploratory alternative rule support threshold. Never used to select production."""

import os, sys
from collections import Counter
import numpy as np
from run_text2filter_n16 import (
    D,
    main_fields,
    read_json,
    write_json,
    fingerprint,
    predict,
    filter_key,
)
from run_text2filter_n10 import index, quality, weights
from evaluate_n16 import METHODS, load


def run():
    path = D / "relaxed_accepted.jsonl"
    rules = main_fields(path)
    if any(v["support"] < 3 for v in rules):
        raise ValueError("invalid support")
    write_json(
        D / "relaxed_seal.json",
        dict(
            rows=8160,
            accepted=fingerprint(path),
            design=fingerprint(D / "design.json"),
            counts=Counter(v["kind"] for v in rules),
        ),
    )
    predict("relaxed")


def score():
    _, labels, _, _ = load()
    preds = index(D / "relaxed_pred.jsonl")
    if (
        preds.keys() != labels.keys()
        or fingerprint(D / "relaxed_pred.jsonl")
        != read_json(D / "relaxed_fixed.json")["pred"]
    ):
        raise ValueError("alignment")
    rows = [r for r in labels.values() if r["intent"] != "parts"]
    w = np.array(weights(rows))
    y = [set(map(filter_key, r["filters"])) for r in rows]
    metrics = {
        k: quality(
            y, [set(map(filter_key, preds[r["id"]]["pred"][k])) for r in rows], w
        )
        for k in METHODS
    }
    print({k: v["f1"] for k, v in metrics.items()})
    write_json(
        D / "diagnostic.json",
        dict(
            clean=metrics,
            counts=read_json(D / "relaxed_seal.json")["counts"],
            timing=read_json(D / "relaxed_fixed.json")["timing"],
        ),
    )


if __name__ == "__main__":
    os.umask(0o077)
    {"run": run, "score": score}[sys.argv[1]]()
