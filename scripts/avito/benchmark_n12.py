"""One-thread end-to-end N12 deployment and replay check."""

import os
import random
from argparse import Namespace
from time import perf_counter
from run_text2filter_n12 import (
    D,
    RUN,
    ARCHIVE,
    Extended,
    MAKE,
    MODEL,
    allow,
    cascade,
    read,
    read_frequencies,
    catalog_values,
    train_rows,
    write_json,
)
from n11_runtime import Runtime, forward, load_head
from run_text2filter_iterations import V3_THRESHOLD, base_runner, setup
from run_text2filter_n10 import read_json, filter_key
from avito_text2filter.iterations import add_aliases, add_displacement
from avito_text2filter.study import latency_summary


class Candidate:
    def __init__(self):
        self.rt = Runtime()
        self.pool = Extended(
            self.rt.cat,
            catalog_values(ARCHIVE),
            train_rows(RUN.parent / "text2filter_n10"),
        )
        self.heads = [load_head(v, "deep") for v in ["v2", "v6"]]
        self.cfg = read_json(RUN / "config.json")

    def infer(self, q, current):
        old = self.rt.infer(q, current, **self.cfg)
        if not current:
            return old if allow(old) else []
        makes = {v["value_id"] for v in old if v["attr_id"] == MAKE}
        if len(makes) != 1 or any(v["attr_id"] == MODEL for v in old):
            return old
        x = []
        opts = []
        for o in self.pool.options(q, current, self.rt.rules(q)["filters"]):
            f = o["field"]
            if f["attr_id"] != MODEL:
                continue
            owner = self.pool.owner(f)
            if owner and owner.value_id in makes:
                opts.append((len(x), f))
                x.append(o["x"])
        return old + cascade(opts, [forward(head, x) for head in self.heads])


def run():
    import torch

    candidate = Candidate()
    old = RUN.parent / "text2filter_iterations"
    cat, idx, _ = setup(Namespace(run=old, archive=ARCHIVE))
    fn = base_runner(cat)
    torch.set_num_threads(1)
    aliases = {
        k: idx.cards[tuple(v)]
        for k, v in read_json(old / "candidate.json")["aliases"].items()
    }

    def predict(q, variant):
        current = add_aliases(
            add_displacement(dict(fn(q, at=V3_THRESHOLD), query=q)), cat, idx, aliases
        )["filters"]
        if variant == "locked":
            return candidate.rt.infer(q, current, **candidate.cfg) if current else []
        return candidate.infer(q, current)

    diff = []
    for r in read(D / "test_manifest.jsonl"):
        out = predict(r["query"], "combined")
        if set(map(filter_key, out)) != set(
            map(filter_key, r["base"] + r["model"] + r["unlock"])
        ):
            diff.append(r["id"])
    print("replay discrepancies", len(diff), flush=True)
    counts = read_frequencies(ARCHIVE)
    qs = random.Random(26121612).choices(
        list(counts), weights=list(counts.values()), k=2100
    )
    times = {"locked": [], "combined": []}
    for q in qs[:100]:
        for k in times:
            predict(q, k)
    for rep in range(3):
        for i, q in enumerate(qs[100:]):
            for k in list(times)[:: 1 if (i + rep) % 2 else -1]:
                start = perf_counter()
                predict(q, k)
                times[k].append(1000 * (perf_counter() - start))
    stats = {
        k: dict(
            latency_summary(v),
            n=len(v),
            p99=sorted(v)[5939],
            over40=sum(t > 40 for t in v) / len(v),
        )
        for k, v in times.items()
    }
    stats["mismatches"] = len(diff)
    print(stats)
    write_json(D / "latency.json", stats)


if __name__ == "__main__":
    os.umask(0o077)
    run()
