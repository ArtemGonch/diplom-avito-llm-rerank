"""Final CPU inference. Repeat numeric parsing only on cases unchanged by N13."""

import argparse
import json
import random
import os
from time import perf_counter
from run_text2filter_n14 import DEST, post
from run_text2filter_n13 import OUT
from run_text2filter_n12 import ARCHIVE, read_frequencies, write_json
from predict_n13 import Parser, read_json, filter_key, read
from avito_text2filter.study import latency_summary


class Final(Parser):
    def __init__(self):
        super().__init__()
        self.repeat = read_json(DEST / "aggregate.json")["results"]["passes"]

    def predict(self, q):
        initial = self.parse_base(q)
        updated = self.refine(q, initial)
        if self.repeat and initial == updated:
            return initial + post(q, initial)
        return updated


def check(parser):
    checks = {}
    for folder in (OUT, DEST):
        count = 0
        for r in read(folder / "test_manifest.jsonl"):
            a = r["arms"].get(parser.version)
            if not a:
                continue
            want = (
                a["new"]
                if (
                    parser.enabled.intersection(a["kinds"])
                    or ("repeat" in a["kinds"] and parser.repeat)
                )
                else a["old"]
            )
            actual = parser.predict(r["query"])
            assert set(map(filter_key, actual)) == set(map(filter_key, want)), (
                "replay mismatch"
            )
            count += 1
        checks[folder.name] = count
    print(checks, flush=True)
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
        replay=checks,
    )
    print(result)
    write_json(DEST / "latency.json", result)


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser()
    cli.add_argument("query", nargs="?")
    args = cli.parse_args()
    parser = Final()
    if args.query:
        print(json.dumps(parser.predict(args.query), ensure_ascii=False, indent=2))
    else:
        check(parser)
