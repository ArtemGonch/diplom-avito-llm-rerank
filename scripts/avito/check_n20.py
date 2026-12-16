"""Verify all eligible rows and profile the N20 candidate on an event-weighted sample."""

import os, random, sys
from time import perf_counter
from predict_n18 import Final, ARCHIVE, read_frequencies, latency_summary, SEED
from seal_n20 import D, PREV, nested, index, read, write_json
from seal_n17 import key


def check(folder=D):
    model = Final()
    from n21_model import Recovery

    recovery = Recovery(model.repair, model.owners)
    audit = index(folder / "audit.jsonl")

    if folder.name.endswith("22"):
        from n22_model import refine, model_index
        from seal_n21 import read_json

        control = read_json(folder / "design.json")["control"]
        model_index()

    def pair(q):
        f = model.predict(q)["combined"]
        g = nested(f, model.repair, model.owners)
        if folder.name.endswith("22"):
            if control == "N21":
                g = recovery.extra(q, g)
            return g, refine(q, g)
        return (f, g) if folder == D else (g, recovery.extra(q, g))

    hits = set()
    for i, r in enumerate(read(PREV / "frame.jsonl")):
        f, g = pair(r["query"])
        if key(f) != key(g):
            if key(g) != key(audit[r["id"]]["restricted"]) or key(f) != key(
                audit[r["id"]]["combined"]
            ):
                raise ValueError("replay")
            hits.add(r["id"])
    if hits != set(audit):
        raise ValueError("missing change")
    counts = read_frequencies(ARCHIVE)
    qs = random.Random(SEED).choices(
        list(counts), weights=list(counts.values()), k=2100
    )
    times = []
    for q in qs[100:] * 3:
        t = perf_counter()
        pair(q)
        times.append((perf_counter() - t) * 1000)
    stats = dict(
        frame=i + 1,
        changed=len(hits),
        n=len(times),
        over40=sum(t > 40 for t in times),
        **latency_summary(times),
    )
    write_json(folder / "latency.json", stats)
    print(stats)


if __name__ == "__main__":
    os.umask(0o077)
    from seal_n21 import D as nxt

    check(
        D.parent / "text2filter_n22"
        if "--n22" in sys.argv
        else nxt
        if "--n21" in sys.argv
        else D
    )
