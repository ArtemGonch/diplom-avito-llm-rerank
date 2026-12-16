"""Historical supervision for additional candidates from held-out family folds."""

import os
from collections import Counter

import numpy as np
from run_text2filter_n10 import catalog_values, filter_key, read, train_rows, values
from run_text2filter_n11 import ARCHIVE, RUN

from avito_text2filter import Catalog
from avito_text2filter.n11.extended import Extended
from avito_text2filter.n11.pool import Pool


def build():
    prior = RUN.parent / "text2filter_n10"
    hist = train_rows(prior)
    src = catalog_values(ARCHIVE)
    cat = Catalog(src)
    base = {r["query"]: r["current"] for r in read(prior / "base.jsonl")}
    families = {k: i for i, k in enumerate(sorted(set(r["family"] for r in hist)))}
    for model, version, source in [(Pool, "v5", "v1"), (Extended, "v6", "v2")]:
        dest = RUN / version
        dest.mkdir(exist_ok=True, mode=0o700)
        x = []
        y = []
        ids = []
        for fold in range(5):
            support = [r for r in hist if families[r["family"]] % 5 != fold]
            pool = model(cat, src, support)
            for r in hist:
                if families[r["family"]] % 5 != fold:
                    continue
                q = r["query"]
                for o in pool.options(q, base[q], []):
                    x.append(o["x"])
                    y.append(int(filter_key(o["field"]) in values(r)))
                    ids.append(5000 + families[r["family"]])
        print(version, Counter(y), flush=True)
        arr = dict(np.load(RUN / source / "features.npz"))
        for k, v in dict(x=x, y=y, family=ids, split=[0] * len(y)).items():
            arr[k] = np.concatenate([arr[k], np.array(v, dtype=arr[k].dtype)])
        np.savez(dest / "features.npz", **arr)


if __name__ == "__main__":
    os.umask(0o077)
    build()
