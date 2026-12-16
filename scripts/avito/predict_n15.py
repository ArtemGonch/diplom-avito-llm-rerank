"""Evaluate and serve the Qwen make-only fallback if the independent audit passes."""

from time import perf_counter
import random, os, json, argparse
from run_text2filter_n15 import TARGET, fallback, read, read_json, write_json
from predict_n14 import Final, ARCHIVE, read_frequencies, latency_summary, filter_key


class Latest(Final):
    def __init__(self):
        super().__init__()
        self.enabled_make = read_json(TARGET / "aggregate.json")["results"]["passes"]

    def predict(self, q):
        values = super().predict(q)
        if values or not self.enabled_make:
            return values
        return fallback(q, self.candidate.rt.rules(q)["filters"])


def check(parser):
    count = 0
    for r in read(TARGET / "test_manifest.jsonl"):
        trial = fallback(r["query"], parser.candidate.rt.rules(r["query"])["filters"])
        assert set(map(filter_key, trial)) == set(map(filter_key, r["new"]))
        assert not Final.predict(parser, r["query"])
        count += 1
    print("verified", count, flush=True)
    counts = read_frequencies(ARCHIVE)
    qs = random.Random(26121614).choices(
        list(counts), weights=list(counts.values()), k=2100
    )
    for q in qs[:100]:
        parser.predict(q)
    times = []
    for _ in range(3):
        for q in qs[100:]:
            start = perf_counter()
            parser.predict(q)
            times.append(1000 * (perf_counter() - start))
    result = dict(
        latency_summary(times),
        n=len(times),
        p99=sorted(times)[5939],
        over40=sum(t > 40 for t in times) / len(times),
        replay=count,
        enabled=parser.enabled_make,
    )
    print(result)
    write_json(TARGET / "latency.json", result)


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser()
    cli.add_argument("query", nargs="?")
    args = cli.parse_args()
    parser = Latest()
    if args.query:
        print(json.dumps(parser.predict(args.query), ensure_ascii=False, indent=2))
    else:
        check(parser)
