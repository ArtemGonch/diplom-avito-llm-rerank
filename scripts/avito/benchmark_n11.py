"""Paired CPU benchmark with one inference thread for a contended host."""

from argparse import Namespace
import os
import random
from time import perf_counter

from n11_runtime import Runtime
from run_text2filter_n11 import RUN, ARCHIVE, write_json, read_frequencies
from run_text2filter_iterations import V3_THRESHOLD, base_runner, setup
from run_text2filter_n10 import read_json
from avito_text2filter.iterations import add_aliases, add_displacement
from avito_text2filter.study import latency_summary


def run():
    import torch

    rt = Runtime()
    old = RUN.parent / "text2filter_iterations"
    cat, idx, _ = setup(Namespace(run=old, archive=ARCHIVE))
    fn = base_runner(cat)
    torch.set_num_threads(1)
    aliases = {
        k: idx.cards[tuple(v)]
        for k, v in read_json(old / "candidate.json")["aliases"].items()
    }
    cfg = read_json(RUN / "config.json")
    counts = read_frequencies(ARCHIVE)
    queries = random.Random(261216).choices(
        list(counts), weights=list(counts.values()), k=2100
    )
    times = {"base": [], "new": [], "locked": []}

    def apply(q, k):
        current = add_aliases(
            add_displacement(dict(fn(q, at=V3_THRESHOLD), query=q)), cat, idx, aliases
        )["filters"]
        if k == "base" or (k == "locked" and not current):
            return current
        return rt.infer(q, current, **cfg)

    for q in queries[:100]:
        for k in times:
            apply(q, k)
    for rep in range(3):
        for i, q in enumerate(queries[100:]):
            order = list(times)
            start = (i + rep) % 3
            for k in order[start:] + order[:start]:
                begin = perf_counter()
                apply(q, k)
                times[k].append(1000 * (perf_counter() - begin))
        print(rep, flush=True)
    stats = {
        k: dict(
            latency_summary(v),
            n=len(v),
            p99=sorted(v)[5939],
            over40=sum(t > 40 for t in v) / len(v),
        )
        for k, v in times.items()
    }
    print(stats)
    write_json(RUN / "single_thread.json", stats)


if __name__ == "__main__":
    os.umask(0o077)
    run()
