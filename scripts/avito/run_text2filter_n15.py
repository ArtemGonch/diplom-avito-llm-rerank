"""Last-mile Qwen rule check on all newly activated families."""

import os, sys, random
from pathlib import Path
from run_text2filter_n14 import (
    DEST,
    OUT,
    D,
    read,
    atomic_rows,
    fingerprint,
    work_packet,
    write_json,
    read_json,
    index,
    MAKE,
    _parts,
)
from run_text2filter_n12 import spelling_key

TARGET = D.parent / "text2filter_n15"


def fallback(q, fields):
    if _parts(q):
        return []
    makes = [
        f
        for f in fields
        if f["attr_id"] == MAKE and len(spelling_key(f["evidence"])) >= 3
    ]
    return makes if len(makes) == 1 else []


def build():
    if (TARGET / "design.json").exists():
        raise ValueError("sealed")
    TARGET.mkdir(exist_ok=True, mode=0o700)
    skip = set().union(
        *(index(d / "test_manifest.jsonl").keys() for d in [D, OUT, DEST])
    )
    rules = {
        r["query"]: r["combined"]["filters"]
        for r in read(D.parent / "text2filter_n10/cpu.jsonl")
    }
    rows = []
    total = 0
    for r in read(D / "panel.jsonl"):
        if r["id"] in skip:
            continue
        total += 1
        if r["base"] or r["unlock"]:
            continue
        assert not r["opts"]
        new = fallback(r["query"], rules[r["query"]])
        if new:
            rows.append(dict(id=r["id"], query=r["query"], new=new))
    random.Random(26121615).shuffle(rows)
    print(total, len(rows))
    atomic_rows(TARGET / "test_manifest.jsonl", rows)
    for k in "ab":
        atomic_rows(TARGET / f"test_{k}_blind.jsonl", work_packet(rows))
    write_json(
        TARGET / "design.json",
        dict(
            frame=total,
            criteria="sign p<.05, added precision >=.90, additional false on empty <=.002 using conservative reference denominator",
            code=fingerprint(Path(__file__)),
            manifest=fingerprint(TARGET / "test_manifest.jsonl"),
        ),
    )


def evaluate():
    from run_text2filter_n10 import filter_key
    from scipy.stats import binomtest

    design = read_json(TARGET / "design.json")
    if design["code"] != fingerprint(Path(__file__)) or design[
        "manifest"
    ] != fingerprint(TARGET / "test_manifest.jsonl"):
        raise ValueError("seal")
    m = index(TARGET / "test_manifest.jsonl")
    labels = index(TARGET / "test_labels.jsonl")
    if m.keys() != labels.keys() or any(
        labels[i][k] != v for i, r in m.items() for k, v in r.items()
    ):
        raise ValueError("manifest")
    clean = [r for r in labels.values() if r["intent"] != "parts"]
    wins = sum(
        filter_key(r["new"][0]) in set(map(filter_key, r["filters"])) for r in clean
    )
    empty = sum(not r["filters"] for r in clean)
    n = len(clean)
    p = float(binomtest(wins, n, 0.5, alternative="greater").pvalue)
    denominator = read_json(D / "aggregate.json")["lower_empty_same"] - (
        51783 - design["frame"]
    )
    result = dict(
        n=n,
        changed=len(labels),
        wins=wins,
        losses=n - wins,
        empty=empty,
        added_precision=wins / n,
        reference_lower=denominator,
        risk=empty / denominator,
        p=p,
        passes=p < 0.05 and wins / n >= 0.9 and empty / denominator <= 0.002,
    )
    print(result)
    write_json(
        TARGET / "aggregate.json",
        dict(
            frame=design["frame"],
            agreement=read_json(TARGET / "test_agreement.json"),
            results=result,
        ),
    )


if __name__ == "__main__":
    os.umask(0o077)
    {"build": build, "evaluate": evaluate}[sys.argv[1]]()
