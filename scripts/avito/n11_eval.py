"""Measure complementary filter recovery and freeze one test comparison."""

import argparse
import os
from pathlib import Path

import numpy as np
from run_text2filter_n10 import filter_key, quality, read_json, values, weights
from run_text2filter_n11 import RUN, fingerprint, read_rows, write_json

from avito_text2filter.n11.pool import choose


def data(split, version):
    folder = RUN / version
    env = read_json(folder / "cuda.json")
    if env["input_sha"] != fingerprint(folder / "features.npz") or env["code_sha"] != fingerprint(
        Path(__file__).with_name("n11_cuda.py")
    ):
        raise ValueError("GPU run mismatch")
    scores = dict(np.load(folder / "scores.npz"))
    source = RUN if version in ("v1", "v4", "v5") else RUN / "v2"
    rows = read_rows(source / f"{split}_options.jsonl")
    if split == "train":
        old = RUN.parent / "text2filter_n10"
        labels = read_rows(old / "test_labels.jsonl") + read_rows(old / "dev_labels.jsonl")
    else:
        labels = read_rows(RUN / f"{split}_labels.jsonl")
    by_id = {r["id"]: r for r in labels}
    if set(by_id) != {r["id"] for r in rows} or len(labels) != len(rows) or len(by_id) != len(labels):
        raise ValueError("unaligned")
    pairs = [(by_id[r["id"]], r) for r in rows if by_id[r["id"]]["intent"] != "parts"]
    return [p[0] for p in pairs], [p[1] for p in pairs], scores


def predict(r, scores, config):
    opts = r["opts"]
    if (config["locked"] and not r["base"]) or config["model"] == "base":
        return r["base"]

    def confidence(o):
        if o["source"] in config["sources"]:
            return 2.0
        if config["model"] == "static":
            return 0.0
        return float(scores[config["model"]][o["i"]])

    return r["base"] + choose(opts, [confidence(o) for o in opts], config["threshold"])


def report(labels, rows, scores, cfg):
    ref = [values(r) for r in labels]
    pred = [set(map(filter_key, predict(r, scores, cfg))) for r in rows]
    return quality(ref, pred, weights(labels)), pred


def candidate_configs():
    for locked in (True, False):
        for sources in (["qwen_rule"], ["qwen_rule", "number"], ["qwen_rule", "number", "category"]):
            yield dict(model="static", locked=locked, sources=sources, threshold=1.0)
        for sources in ([], ["qwen_rule", "number", "category"]):
            for model in ("linear", "mlp", "deep"):
                for threshold in (0.7, 0.8, 0.85, 0.9, 0.925, 0.95, 0.975, 0.99):
                    yield dict(model=model, locked=locked, sources=sources, threshold=threshold)


BASE = dict(model="base", threshold=1.0, locked=True, sources=[])


def develop(version, split):
    labels, rows, scores = data(split, version)
    baseline, old = report(labels, rows, scores, BASE)
    print(split, baseline)
    options = []
    for cfg in candidate_configs():
        metrics, pred = report(labels, rows, scores, cfg)
        options.append(dict(config=cfg, metrics=metrics))
    for lock in (True, False):
        for model in ("static", "linear", "mlp", "deep"):
            group = [a for a in options if a["config"]["locked"] == lock and a["config"]["model"] == model]
            eligible = [
                a
                for a in group
                if a["metrics"]["precision"] >= baseline["precision"] - 0.005
                and a["metrics"]["false_apply"] <= baseline["false_apply"] + 0.005
            ]
            winner = max(eligible or group, key=lambda a: a["metrics"]["f1"])
            print(
                lock,
                model,
                "ok" if eligible else "rejected",
                winner["config"]["threshold"],
                winner["config"]["sources"],
                *[
                    round(winner["metrics"][k] * 100, 2)
                    for k in ("precision", "recall", "f1", "exact", "false_apply")
                ],
            )
    write_json(RUN / version / f"{split}_results.json", dict(baseline=baseline, experiments=options))


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser()
    cli.add_argument("version")
    cli.add_argument("split", choices=["train", "dev"])
    args = cli.parse_args()
    develop(args.version, args.split)
