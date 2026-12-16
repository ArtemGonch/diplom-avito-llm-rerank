"""Run N18 on one string or replay the panel and interleaved timing."""

import argparse, os, json, random
from time import perf_counter
from collections import defaultdict
from predict_n17 import (
    System,
    read,
    read_frequencies,
    ARCHIVE,
    latency_summary,
    write_json,
    SEED,
    filter_key,
)
from seal_n18 import D, Repair


class Final(System):
    def __init__(self):
        super().__init__()
        self.repair = Repair()

    def predict(self, q):
        r = super().predict(q)
        a, e, f = self.repair.stages(q, r["base"], r["rules"], self.owners)
        return dict(
            base=r["base"],
            rules=r["combined"],
            restored=a,
            explicit=e,
            combined=f,
            discarded=[x for x in r["rules"] if x not in f],
        )


def replay():
    model = Final()
    for j, r in enumerate(read(D / "panel.jsonl")):
        got = model.predict(r["query"])
        for k in ("base", "rules", "restored", "explicit", "combined"):
            if set(map(filter_key, got[k])) != set(map(filter_key, r[k])):
                raise ValueError(("runtime", k, j))
    print("replay", j + 1, flush=True)
    counts = read_frequencies(ARCHIVE)
    qs = random.Random(SEED).choices(
        list(counts), weights=list(counts.values()), k=2100
    )
    times = defaultdict(list)
    for rep in range(3):
        for pos, q in enumerate(qs[0 if rep == 0 else 100 :]):
            for k, fn in [("base", model.model.predict), ("combined", model.predict)][
                :: 1 if (pos + rep) % 2 else -1
            ]:
                start = perf_counter()
                fn(q)
                ms = (perf_counter() - start) * 1000
                if rep or pos >= 100:
                    times[k].append(ms)
    stats = {
        k: dict(
            latency_summary(v),
            n=len(v),
            p99=sorted(v)[5939],
            over40=sum(t > 40 for t in v),
        )
        for k, v in times.items()
    }
    result = dict(timing=stats, replayed=j + 1)
    write_json(D / "latency.json", result)
    print(result)


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser()
    cli.add_argument("query", nargs="?")
    args = cli.parse_args()
    if args.query:
        print(json.dumps(Final().predict(args.query), ensure_ascii=False, indent=2))
    else:
        replay()
