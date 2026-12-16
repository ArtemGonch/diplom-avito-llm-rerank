"""One primary N14 replacement decision, other comparisons are diagnostic."""

from pathlib import Path
import os
import numpy as np
from run_text2filter_n16 import D, fingerprint, read_json, filter_key, write_json
from run_text2filter_n10 import index, quality, paired, cohort, weights
import run_text2filter_n16 as run

ARMS = ["qwen", "astra", "expanded"]
METHODS = [
    "alias",
    "pattern",
    "both",
    "v3_alias",
    "v3_pattern",
    "v3_both",
    "current_alias",
    "current_pattern",
    "current_both",
    "cascade",
]


def decision(delta, ms):
    return bool(
        all(delta[k]["reliable"] for k in ("precision", "f1", "exact", "false_apply"))
        and delta["f1"]["ci"][0] > 0
        and min(delta[k]["ci"][0] for k in ["precision", "exact"]) >= -0.01
        and delta["false_apply"]["ci"][1] <= 0.01
        and ms <= 40
    )


def load():
    design = read_json(D / "design.json")
    if any(fingerprint(D / k) != v for k, v in design["hashes"].items()):
        raise ValueError("design")
    manifest = index(D / "test_manifest.jsonl")
    preds = {}
    training = {}
    for arm in ARMS:
        lock = read_json(D / f"{arm}_fixed.json")
        seal = read_json(D / f"{arm}_seal.json")
        p = D / f"{arm}_pred.jsonl"
        if (
            lock["code"] != fingerprint(Path(run.__file__))
            or lock["pred"] != fingerprint(p)
            or lock["seal"] != fingerprint(D / f"{arm}_seal.json")
            or seal["design"] != fingerprint(D / "design.json")
            or seal["accepted"] != fingerprint(D / f"{arm}_accepted.jsonl")
        ):
            raise ValueError("fixed")
        rows = index(p)
        if rows.keys() != manifest.keys() or any(
            r["query"] != manifest[i]["query"] for i, r in rows.items()
        ):
            raise ValueError("alignment")
        preds[arm] = rows
        training[arm] = {k: seal[k] for k in ("rows", "counts", "stats")} | dict(
            timing=lock["timing"]
        )
    labels = index(D / "test_labels.jsonl")
    if labels.keys() != manifest.keys() or any(
        labels[i][k] != v for i, r in manifest.items() for k, v in r.items()
    ):
        raise ValueError("labels")
    return design, labels, preds, training


def evaluate():
    design, labels, preds, training = load()
    result = dict(
        design={k: v for k, v in design.items() if k != "hashes"},
        agreement=read_json(D / "test_agreement.json"),
        training=training,
    )

    def keys(fields):
        return set(map(filter_key, fields))

    for mode in ("all", "supported", "clean", "traffic"):
        selected = [
            r
            for r in labels.values()
            if mode == "all"
            or (
                r["intent"] != "parts"
                and (mode != "supported" or cohort(r) == "supported")
            )
        ]
        y = [keys(r["filters"]) for r in selected]
        w = np.asarray(weights(selected, mode == "traffic"))
        s = [r["study"]["stratum"] for r in selected]
        answers = {}
        for arm in ARMS:
            for k in ["v3", "current"] + METHODS:
                name = k if k in ("v3", "current") else arm + "_" + k
                col = [keys(preds[arm][r["id"]]["pred"][k]) for r in selected]
                if name in answers and answers[name] != col:
                    raise ValueError("baseline")
                answers[name] = col
        result[mode] = {k: quality(y, v, w) for k, v in answers.items()}
        if mode != "clean":
            continue
        effects = {}
        for left, right in [
            ("qwen_cascade", "expanded_cascade"),
            ("qwen_both", "astra_both"),
            ("qwen_both", "expanded_both"),
            ("qwen_v3_both", "astra_v3_both"),
            ("qwen_v3_both", "expanded_v3_both"),
            ("v3", "expanded_v3_both"),
            ("qwen_cascade", "astra_cascade"),
        ]:
            a, b = answers[left], answers[right]
            delta = paired(y, a, b, w, s)
            diff = [len(t ^ l) - len(t ^ h) for t, l, h in zip(y, a, b)]
            effects[left + "__" + right] = dict(
                delta=delta,
                changed=sum(l != h for l, h in zip(a, b)),
                wins=sum(v > 0 for v in diff),
                losses=sum(v < 0 for v in diff),
            )
        result["effects"] = effects
        result["replace"] = decision(
            effects["qwen_cascade__expanded_cascade"]["delta"],
            training["expanded"]["timing"]["cascade"]["p95"],
        )
    write_json(D / "aggregate.json", result)
    for k, v in result["clean"].items():
        print(
            k,
            *[
                round(v[j] * 100, 3)
                for j in ("precision", "recall", "f1", "exact", "false_apply")
            ],
        )
    print("replace", result["replace"])


if __name__ == "__main__":
    os.umask(0o077)
    evaluate()
