"""Private per-family candidate construction. No text leaves the feature builder."""

import os
from collections import Counter

import numpy as np
from run_text2filter_n10 import catalog_values, read, train_rows, values
from run_text2filter_n11 import ARCHIVE, RUN, atomic_rows, read_rows

from avito_text2filter import Catalog
from avito_text2filter.n11.pool import Pool
from avito_text2filter.study import filter_key


def build(version):
    from avito_text2filter.n11.extended import Extended

    dest = RUN / version
    dest.mkdir(mode=0o700, exist_ok=True)
    prior = RUN.parent / "text2filter_n10"
    hist = train_rows(prior)
    src = catalog_values(ARCHIVE)
    cat = Catalog(src)
    base = {r["query"]: r["current"] for r in read(prior / "base.jsonl")}
    rules = {r["query"]: r["combined"]["filters"] for r in read(prior / "cpu.jsonl")}
    pool = (Pool if version == "v1" else Extended)(cat, src, hist)
    batches = {
        "train": read_rows(prior / "test_labels.jsonl") + read_rows(prior / "dev_labels.jsonl"),
        "dev": read_rows(RUN / "dev_manifest.jsonl"),
        "test": read_rows(RUN / "test_manifest.jsonl"),
    }
    features = []
    targets = []
    families = []
    splits = []
    assert not (
        {r["query"] for r in hist + batches["train"]}
        & {r["query"] for r in batches["dev"] + batches["test"]}
    )
    for j, (s, rows) in enumerate(batches.items()):
        packet = []
        stats = Counter()
        for i, r in enumerate(rows):
            q = r["query"]
            b = base[q]
            opts = pool.options(q, b, rules[q])
            want = values(r) - set(map(filter_key, b)) if s == "train" else set()
            stats["missing"] += len(want)
            for o in opts:
                features.append(o.pop("x"))
                targets.append(int(filter_key(o["field"]) in want) if s == "train" else -1)
                families.append(i)
                splits.append(j)
                if s == "train":
                    stats[o["source"], targets[-1]] += 1
                o["i"] = len(features) - 1
            packet.append(dict(id=r["id"], base=b, opts=opts, study=r["study"]))
        print(s, len(rows), stats, flush=True)
        atomic_rows((RUN if version == "v1" else dest) / f"{s}_options.jsonl", packet)
    np.savez(
        dest / "features.npz",
        x=np.array(features, np.float32),
        y=np.array(targets),
        family=np.array(families),
        split=np.array(splits),
    )


if __name__ == "__main__":
    os.umask(0o077)
    import sys

    build(sys.argv[1])
