"""Use the sealed December 9 model and the two accepted additions."""

import json
import random
from argparse import Namespace
from time import perf_counter

from run_text2filter_iterations import V3_THRESHOLD, base_runner, seal, setup
from run_text2filter_n7 import write_json
from text2filter import read_rows
from text2filter_n6_reference import atomic_rows

from avito_text2filter.iterations import add_aliases, add_displacement
from avito_text2filter.study import evaluate, latency_summary


def benchmark(fn, counts):
    rng = random.Random(261216)
    queries = rng.choices(list(counts), weights=list(counts.values()), k=2100)
    for q in queries[:100]:
        fn(q)
    times = []
    for _ in range(3):
        for q in queries[100:]:
            start = perf_counter()
            fn(q)
            times.append((perf_counter() - start) * 1000)
    return {
        **latency_summary(times),
        "p99": sorted(times)[5939],
        "over40": sum(t > 40 for t in times) / len(times),
        "n": len(times),
    }


def run_baselines(run, archive, counts):
    old = run.parent / "text2filter_iterations"
    args = Namespace(run=old, archive=archive)
    if seal(args) != json.loads((old / "seal.json").read_text()):
        raise ValueError("Historical inputs changed")
    cat, idx, _ = setup(args)
    config = json.loads((old / "candidate.json").read_text())
    aliases = {k: idx.cards[tuple(v)] for k, v in config["aliases"].items()}
    infer = base_runner(cat)

    def current(q, pred):
        return add_aliases(add_displacement(dict(pred, query=q)), cat, idx, aliases)

    gold = [r for r in read_rows(old / "test_labels.jsonl") if r["intent"] != "parts"]
    ids = {r["id"] for r in gold}

    def subset(name):
        return [r for r in read_rows(old / name) if r["id"] in ids]

    check = evaluate(gold, subset("test_aliases_prediction.jsonl"), subset("test_manifest.jsonl"))
    scores = check["families"]
    if [round(scores[k] * 100, 2) for k in ("filter_precision", "filter_recall", "exact_filters")] != [
        86.14,
        77.06,
        66.92,
    ]:
        raise ValueError("Old scores changed")
    write_json(run / "replay.json", check)

    def rows():
        texts = list(counts)
        for start in range(0, len(texts), 256):
            part = texts[start : start + 256]
            out = infer.batch(part, at=V3_THRESHOLD)
            for q, v in zip(part, out, strict=True):
                yield {
                    "query": q,
                    "v3": v["filters"],
                    "current": current(q, v)["filters"],
                    "catalog": cat.parse(q)["filters"],
                }
            if start % 5120 == 0:
                print(start, flush=True)

    atomic_rows(run / "base.jsonl", rows())

    def v3(q):
        return infer(q, at=V3_THRESHOLD)

    methods = {"catalog": cat.parse, "v3": v3, "current": lambda q: current(q, v3(q))}
    write_json(run / "time_base.json", {name: benchmark(fn, counts) for name, fn in methods.items()})
