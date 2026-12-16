"""Portable CPU deployment of the H100-trained filter verification heads."""

import os
import re
import sys
from argparse import Namespace
from collections import defaultdict

import numpy as np
from n11_reject import vector
from run_text2filter_n10 import (
    catalog_values,
    filter_key,
    quality,
    read,
    read_rows,
    train_rows,
    values,
    weights,
)
from run_text2filter_n11 import (
    ARCHIVE,
    RUN,
    read_frequencies,
    write_json,
)

from avito_text2filter import Catalog
from avito_text2filter.n6 import spelling_key
from avito_text2filter.n9 import _parts
from avito_text2filter.n10.baseline import benchmark
from avito_text2filter.n10.rules import Engine, norm
from avito_text2filter.n11.badges import badge
from avito_text2filter.n11.lexicon import Evidence
from avito_text2filter.n11.pool import MAKE, MODEL, Pool, choose


def load_head(version, name):
    return [dict(np.load(RUN / version / f"{name}_{seed}.npz")) for seed in [11, 23, 37]]


def forward(head, x):
    if not len(x):
        return []
    x = np.asarray(x, np.float32)
    result = []
    for params in head:
        hidden = x @ params["0.weight"].T + params["0.bias"]
        if "3.weight" in params:
            hidden = hidden / (1 + np.exp(-np.clip(hidden, -70, 70)))
            hidden = hidden @ params["3.weight"].T + params["3.bias"]
        result.append(1 / (1 + np.exp(-np.clip(hidden.reshape(-1), -70, 70))))
    return np.mean(result, axis=0)


class Runtime:
    def __init__(self):
        prior = RUN.parent / "text2filter_n10"
        source = catalog_values(ARCHIVE)
        self.cat = Catalog(source)
        self.pool = Pool(self.cat, source, train_rows(prior))
        self.lexicon = Evidence(
            train_rows(prior)
            + read_rows(prior / "dev_labels.jsonl")
            + read_rows(prior / "test_labels.jsonl"),
            self.pool,
        )
        self.quality = Pool(self.cat, source, [])
        self.by_name = defaultdict(list)
        for card in self.pool.idx.cards.values():
            if card.attr_id == MODEL:
                self.by_name[card.value_name].append(card)
        catalog = defaultdict(set)
        for r in source:
            catalog[r["attribute_id"], norm(r["value_name"])].add(r["value_id"])
        self.rules = Engine(
            [
                v
                for v in read(prior / "accepted.jsonl")
                if v["attr_id"].isdigit() or v["attr_id"] == "price"
            ],
            catalog,
        )
        self.add = load_head("v1", "mlp")
        self.reject = load_head("v3", "deep")

    def infer(self, q, b, *, badges=True, locked=False, guard=False, lex=0):
        if _parts(q):
            return b
        if not b and locked:
            return []
        opts = self.pool.options(q, b, self.rules(q)["filters"])
        probs = forward(self.add, [o["x"] for o in opts])
        scores = [
            2.0 if o["source"] in ("number", "category", "qwen_rule") else s for o, s in zip(opts, probs)
        ]
        additions = choose(opts, scores, 0.70)
        confidence = forward(self.reject, [vector(q, b, f, self.quality) for f in b])
        trim = bool(re.search(r"комплектац|версия|edition", q, re.I))
        kept = []
        for f, s in zip(b, confidence):
            a = f["attr_id"]
            if a == "110010" and not trim:
                continue
            if a == "110012" and (f.get("min") or f.get("max") or 0) > 12:
                continue
            if (
                guard
                and a == MODEL
                and len(spelling_key(f["evidence"])) <= 2
                and not any(g["attr_id"] == MAKE for g in b)
            ):
                continue
            if s >= 0.05:
                kept.append(f)
        result = kept + additions
        make = next((v for v in kept if v["attr_id"] == MAKE), None)
        if badges and make and not any(f["attr_id"] == MODEL for f in result):
            extra = badge(q, self.pool.names.get((MAKE, make["value_id"])), self.by_name)
            if extra:
                result.append(extra)
        if lex:
            result += self.lexicon.additions(q, result + b, lex)
        return result


def dev():
    rt = Runtime()
    gold = [r for r in read_rows(RUN / "dev_labels.jsonl") if r["intent"] != "parts"]
    base = {r["query"]: r["current"] for r in read(RUN.parent / "text2filter_n10/base.jsonl")}
    metrics = {}
    for lock in (True, False):
        for badges, guard, lex in [
            (False, False, 0),
            (True, False, 0),
            (True, True, 0),
            (True, True, 1.0),
            (True, True, 0.85),
        ]:
            config = dict(locked=lock, badges=badges, guard=guard, lex=lex)
            pred = [rt.infer(r["query"], base[r["query"]], **config) for r in gold]
            stats = quality(list(map(values, gold)), [set(map(filter_key, p)) for p in pred], weights(gold))
            metrics[str(config)] = stats
            print(
                config,
                *[round(stats[k] * 100, 2) for k in ("precision", "recall", "f1", "exact", "false_apply")],
            )
    write_json(RUN / "runtime_dev.json", metrics)


def latency():
    from run_text2filter_iterations import V3_THRESHOLD, base_runner, setup
    from run_text2filter_n10 import read_json

    from avito_text2filter.iterations import add_aliases, add_displacement

    rt = Runtime()
    old = RUN.parent / "text2filter_iterations"
    cat, idx, _ = setup(Namespace(run=old, archive=ARCHIVE))
    fn = base_runner(cat)
    aliases = {k: idx.cards[tuple(v)] for k, v in read_json(old / "candidate.json")["aliases"].items()}

    def predict(q):
        current = add_aliases(add_displacement(dict(fn(q, at=V3_THRESHOLD), query=q)), cat, idx, aliases)
        return rt.infer(q, current["filters"], **read_config)

    read_config = read_json(RUN / "config.json")
    stats = benchmark(predict, read_frequencies(ARCHIVE))
    print(stats)
    write_json(RUN / "latency.json", stats)


if __name__ == "__main__":
    os.umask(0o077)
    {"dev": dev, "latency": latency}[sys.argv[1]]()
