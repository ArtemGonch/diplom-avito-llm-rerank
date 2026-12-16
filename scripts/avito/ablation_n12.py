"""Exploratory leave-one-component-out and standalone Qwen rules on fixed N12."""

import os
from collections import Counter
import numpy as np
from run_text2filter_n12 import RUN, D, read, write_json
from benchmark_n12 import Candidate
from run_text2filter_n10 import read_json, filter_key, quality, cohort
from avito_text2filter.n10.rules import Engine
from avito_text2filter.n11 import pool
from avito_text2filter.n10.rules import norm
from run_text2filter_n11 import ARCHIVE
from run_text2filter_n10 import catalog_values
from collections import defaultdict


def run():
    prev = RUN.parent / "text2filter_n10"
    rows = [r for r in read(D / "test_labels.jsonl") if r["intent"] != "parts"]
    qs = {r["query"] for r in rows}
    previous = {
        k: {r["query"]: r for r in read(prev / f"{k}.jsonl") if r["query"] in qs}
        for k in ["cpu", "base", "qwen"]
    }
    rules = [
        v
        for v in read(prev / "accepted.jsonl")
        if v["attr_id"].isdigit() or v["attr_id"] == "price"
    ]
    catalog = defaultdict(set)
    for r in catalog_values(ARCHIVE):
        catalog[r["attribute_id"], norm(r["value_name"])].add(r["value_id"])
    candidate = Candidate()
    rt = candidate.rt
    patterns = rt.pool.patterns
    numeric = pool.numeric
    scores = {}

    def keys(fs):
        return set(map(filter_key, fs))

    def standalone(r):
        q = r["query"]
        out = {
            k: previous["cpu"][q][k]["filters"]
            for k in ["dictionary", "patterns", "combined"]
        }
        out.update(
            qwen=previous["qwen"][q]["filters"],
            current=previous["base"][q]["current"],
            v3=previous["base"][q]["v3"],
        )
        return out

    plain = [standalone(r) for r in rows]
    for k in plain[0]:
        scores[k] = [keys(v[k]) for v in plain]
    for source in ("v3", "current"):
        for rule in ("dictionary", "patterns", "combined"):
            scores[source + "_" + rule] = [
                keys(
                    v[source]
                    + [
                        f
                        for f in v[rule]
                        if not any(f["attr_id"] == b["attr_id"] for b in v[source])
                    ]
                )
                for v in plain
            ]
    for name in [
        "full",
        "no_qwen_dict",
        "no_qwen_patterns",
        "no_qwen_rules",
        "no_numbers",
        "no_categories",
        "no_lexicon",
        "no_badges",
        "no_base_alias_displacement",
    ]:
        omit = {
            "no_qwen_dict": ["alias"],
            "no_qwen_patterns": ["pattern"],
            "no_qwen_rules": ["alias", "pattern"],
        }.get(name, [])
        rt.rules = Engine([v for v in rules if v["kind"] not in omit], catalog)
        rt.pool.patterns = [] if name == "no_categories" else patterns
        pool.numeric = (lambda *_: []) if name == "no_numbers" else numeric
        candidate.cfg = read_json(RUN / "config.json")
        if name == "no_lexicon":
            candidate.cfg["lex"] = 0
        if name == "no_badges":
            candidate.cfg["badges"] = False
        source = "v3" if name == "no_base_alias_displacement" else "current"
        scores[name] = [
            keys(candidate.infer(r["query"], v[source])) for r, v in zip(rows, plain)
        ]
        if name == "full":
            assert scores[name] == [
                keys(r["base"] + r["model"] + r["unlock"]) for r in rows
            ]
        print(name, flush=True)
    pool.numeric = numeric
    groups = read_json(D / "design.json")["groups"]
    out = {"rules": Counter(r["kind"] for r in rules)}
    for subset in ["clean", "supported"]:
        ix = [
            i
            for i, r in enumerate(rows)
            if subset == "clean" or cohort(r) == "supported"
        ]
        w = np.array(
            [groups[rows[i]["group"]][0] / groups[rows[i]["group"]][1] for i in ix]
        )
        y = [keys(rows[i]["filters"]) for i in ix]
        out[subset] = {}
        for k, values in scores.items():
            p = [values[i] for i in ix]
            out[subset][k] = dict(
                quality(y, p, w),
                changed=sum(values[i] != scores["full"][i] for i in ix),
            )
            print(
                subset,
                k,
                len(ix),
                round(out[subset][k]["f1"] * 100, 3),
                out[subset][k]["changed"],
            )
    write_json(D / "ablation.json", out)


if __name__ == "__main__":
    os.umask(0o077)
    run()
