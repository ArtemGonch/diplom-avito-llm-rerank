"""Measure the last candidate and replay the incremental changes on top of selected N22."""

from time import perf_counter
import random, os
from seal_n23 import D, read, refine, write_json, key
from evaluate_n20 import Selected
from predict_n18 import ARCHIVE, read_frequencies, latency_summary, SEED


def check():
    model = Selected(22)
    for i, r in enumerate(read(D / "audit.jsonl")):
        q = r["query"]
        fields = model.parse(q)
        if key(fields) != key(r["combined"]) or key(refine(q, fields)) != key(
            r["restricted"]
        ):
            raise ValueError("replay")
    counts = read_frequencies(ARCHIVE)
    qs = random.Random(SEED).choices(
        list(counts), weights=list(counts.values()), k=2100
    )
    times = []
    for j, q in enumerate(qs + qs[100:] * 2):
        t = perf_counter()
        refine(q, model.parse(q))
        if j >= 100:
            times.append((perf_counter() - t) * 1000)
    stats = dict(
        changed=i + 1,
        n=len(times),
        over40=sum(t > 40 for t in times),
        **latency_summary(times),
    )
    write_json(D / "latency.json", stats)
    print(stats)


if __name__ == "__main__":
    os.umask(0o077)
    check()
