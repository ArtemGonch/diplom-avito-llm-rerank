"""Paired census of edits; no extrapolation of F1 from edited cases alone."""

from pathlib import Path
import os
from collections import Counter
import run_text2filter_n13 as design
from run_text2filter_n13 import OUT, D, fingerprint, write_json
from run_text2filter_n10 import index, filter_key, read_json
from scipy.stats import binomtest


def compare(rows, version, kind):
    c = Counter()
    for r in rows:
        a = r["arms"].get(version)
        if not a or kind not in a["kinds"]:
            continue
        if len(a["kinds"]) != 1 or not a["new"] or not a["old"]:
            raise ValueError("partition")
        c["changed"] += 1
        if r["intent"] == "parts":
            c["parts"] += 1
            continue
        y, l, h = [set(map(filter_key, v)) for v in (r["filters"], a["old"], a["new"])]
        c["clean"] += 1
        c["old_correct"] += len(l & y)
        c["new_correct"] += len(h & y)
        c["old_total"] += len(l)
        c["new_total"] += len(h)
        c["old_exact"] += int(y == l)
        c["new_exact"] += int(y == h)
        c["gold"] += len(y)
        c["gained"] += len((h - l) & y)
        c["lost"] += len((l - h) & y)
        delta = len(l ^ y) - len(h ^ y)
        c["wins" if delta > 0 else "losses" if delta < 0 else "ties"] += 1
    n = c["wins"] + c["losses"]
    p = float(binomtest(c["wins"], n, 0.5, alternative="greater").pvalue) if n else 1.0
    passed = c["gained"] > c["lost"] and p < 0.025
    return dict(c, p=p, passes=passed)


def run():
    seal = read_json(OUT / "design.json")
    if seal["code"] != fingerprint(Path(design.__file__)) or seal[
        "manifest"
    ] != fingerprint(OUT / "test_manifest.jsonl"):
        raise ValueError("seal")
    manifest = index(OUT / "test_manifest.jsonl")
    labels = index(OUT / "test_labels.jsonl")
    if manifest.keys() != labels.keys() or any(
        labels[i][k] != v for i, r in manifest.items() for k, v in r.items()
    ):
        raise ValueError("manifest")
    if labels.keys() & index(D / "test_manifest.jsonl").keys():
        raise ValueError("overlap")
    version = "combined" if read_json(D / "aggregate.json")["passes"] else "locked"
    results = {
        kind: compare(labels.values(), version, kind) for kind in ["suffix", "year"]
    }
    print(results)
    write_json(
        OUT / "aggregate.json",
        dict(
            version=version,
            frame=50783,
            agreement=read_json(OUT / "test_agreement.json"),
            results=results,
        ),
    )


if __name__ == "__main__":
    os.umask(0o077)
    run()
