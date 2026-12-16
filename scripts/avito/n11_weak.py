"""Generate auxiliary supervision from the previous offline Qwen run."""

import os
import random
from collections import Counter

import numpy as np
from run_text2filter_n10 import catalog_values, filter_key, read, train_rows, values
from run_text2filter_n11 import ARCHIVE, RUN, SEED, read_frequencies

from avito_text2filter import Catalog
from avito_text2filter.n8 import close_families
from avito_text2filter.n11.pool import Pool


def build():
    dest = RUN / "v4"
    dest.mkdir(exist_ok=True, mode=0o700)
    prior = RUN.parent / "text2filter_n10"
    hist = train_rows(prior)
    src = catalog_values(ARCHIVE)
    pool = Pool(Catalog(src), src, hist)
    counts = read_frequencies(ARCHIVE)
    families = close_families(set(counts))
    blocked = {families[r["query"]] for r in hist}
    for path in [*prior.glob("*_manifest.jsonl"), *RUN.glob("*_manifest.jsonl")]:
        blocked.update(families[r["query"]] for r in read(path))
    texts = sorted(counts, key=lambda q: (-counts[q], q))
    seen = set(blocked)
    available = []
    for q in texts:
        if families[q] not in seen:
            available.append(q)
            seen.add(families[q])
    chosen = set(random.Random(SEED).sample(available, min(14000, len(available))))
    base = {r["query"]: r["current"] for r in read(prior / "base.jsonl") if r["query"] in chosen}
    rules = {
        r["query"]: r["combined"]["filters"] for r in read(prior / "cpu.jsonl") if r["query"] in chosen
    }
    feat = []
    targets = []
    ids = []
    sources = Counter()
    for i, r in enumerate(read(prior / "qwen.jsonl")):
        q = r["query"]
        if q not in chosen or r["status"] == "model_error":
            continue
        gold = values(r)
        for o in pool.options(q, base[q], rules[q]):
            f = o["field"]
            correct = filter_key(f) in gold
            if not correct and not any(g[0] == f["attr_id"] for g in gold):
                continue
            feat.append(o["x"])
            targets.append(int(correct))
            ids.append(5000 + i)
            sources[o["source"], int(correct)] += 1
    print(sources)
    arr = dict(np.load(RUN / "v1/features.npz"))
    for key, v in dict(x=feat, y=targets, family=ids, split=[0] * len(feat)).items():
        arr[key] = np.concatenate([arr[key], np.array(v, dtype=arr[key].dtype)])
    np.savez(dest / "features.npz", **arr)


if __name__ == "__main__":
    os.umask(0o077)
    build()
