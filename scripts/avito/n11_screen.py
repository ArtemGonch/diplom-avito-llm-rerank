"""Combine frozen additions and independent deletion decisions on development data."""

import numpy as np
from n11_eval import (
    RUN,
    data,
    filter_key,
    predict,
    quality,
    read_rows,
    values,
    weights,
    write_json,
)
from n11_reject import suppress

V1 = dict(model="mlp", locked=False, sources=["qwen_rule", "number", "category"], threshold=0.7)


def load_screen(split):
    root = RUN / "v3"
    scores = dict(np.load(root / "scores.npz"))
    offsets = {r["id"]: r for r in read_rows(root / f"{split}.jsonl")}
    return scores, offsets


def apply(row, fields, screen, cfg):
    scores, offsets = screen
    item = offsets[row["id"]]
    if item["size"] != len(row["base"]):
        raise ValueError("inconsistent predictions")
    return [
        f
        for i, f in enumerate(fields)
        if i >= item["size"]
        or not suppress(f, scores[cfg["model"]][item["start"] + i], cfg["threshold"], cfg["mode"])
    ]


def screens():
    yield dict(model="linear", threshold=0.0, mode="none")
    yield dict(model="linear", threshold=0.0, mode="conservative")
    for mode in ("neural", "all"):
        for model in ("linear", "mlp", "deep"):
            for t in (0.05, 0.10, 0.15, 0.25, 0.35, 0.5):
                yield dict(model=model, threshold=t, mode=mode)


def screen_dev():
    gold, rows, scores = data("dev", "v1")
    ref = list(map(values, gold))
    w = weights(gold)
    screen = load_screen("dev")
    pred = [predict(r, scores, V1) for r in rows]
    results = []
    for config in screens():
        p = [set(map(filter_key, apply(r, fields, screen, config))) for r, fields in zip(rows, pred)]
        results.append(dict(config=config, metrics=quality(ref, p, w)))
    write_json(RUN / "v3/dev_results.json", results)
    for mode in ("none", "conservative", "neural", "all"):
        best = max((r for r in results if r["config"]["mode"] == mode), key=lambda r: r["metrics"]["f1"])
        print(
            best["config"],
            *[
                round(best["metrics"][k] * 100, 2)
                for k in ("precision", "recall", "f1", "exact", "false_apply")
            ],
        )


if __name__ == "__main__":
    screen_dev()
