"""Fix deployment artifacts and sample new non-empty cases before evaluation."""

import os
import random

from n11_runtime import Runtime
from run_text2filter_n10 import read, read_json
from run_text2filter_n11 import (
    ARCHIVE,
    ROOT,
    RUN,
    SEED,
    atomic_rows,
    fingerprint,
    make_panel,
    read_frequencies,
    read_rows,
    work_packet,
    write_json,
)


def hashes():
    paths = [
        *RUN.glob("*.npz"),
        *RUN.glob("v*/*.npz"),
        *RUN.glob("v*/cuda.json"),
        RUN / "config.json",
        RUN / "design.json",
        *RUN.glob("*_manifest.jsonl"),
        *RUN.glob("*_labels.jsonl"),
        *RUN.glob("v*/dev_results.json"),
        RUN / "runtime_dev.json",
        RUN / "predictions.jsonl",
        RUN / "risk_blind.jsonl",
        RUN.parent / "text2filter_n10/base.jsonl",
        RUN.parent / "text2filter_n10/accepted.jsonl",
        *ROOT.glob("src/avito_text2filter/n11/*.py"),
        *ROOT.glob("scripts/avito/n11_*.py"),
        ROOT / "scripts/avito/run_text2filter_n11.py",
    ]
    return {
        str(p.relative_to(ROOT)): fingerprint(p)
        for p in paths
        if not p.name.startswith("risk_") or p.name == "risk_blind.jsonl"
    }


def freeze():
    if (RUN / "seal.json").exists():
        raise ValueError("Frozen")
    design = read_json(RUN / "design.json")
    if design["archive"] != fingerprint(ARCHIVE) or any(
        fingerprint(RUN / k) != v for k, v in design["checksums"].items()
    ):
        raise ValueError("Invalid data")
    rt = Runtime()
    config = read_json(RUN / "config.json")

    def rows():
        for i, r in enumerate(read(RUN.parent / "text2filter_n10/base.jsonl")):
            if i % 10000 == 0:
                print(i, flush=True)
            q = r["query"]
            base = r["current"]
            yield dict(query=q, current=base, filters=rt.infer(q, base, **config))

    atomic_rows(RUN / "predictions.jsonl", rows())
    # Rebuild the exact original selection frame including the same spelling draw.
    from argparse import Namespace

    from run_text2filter_n11 import exclusions

    excluded = exclusions(Namespace(run=RUN.parent / "text2filter_n9"), test=True)
    for folder in ("text2filter_n9", "text2filter_iterations", "text2filter_n10"):
        for p in (RUN.parent / folder).rglob("*manifest.jsonl"):
            excluded.update(r["query"] for r in read_rows(p) if r.get("query"))
    panel = make_panel(read_frequencies(ARCHIVE), excluded, seed=SEED)
    by_id = {r["id"]: r["query"] for r in panel}
    if len(by_id) != design["families"] or any(
        by_id[r["id"]] != r["query"]
        for split in ["dev", "test"]
        for r in read(RUN / f"{split}_manifest.jsonl")
    ):
        raise ValueError("panel mismatch")
    dev = {r["id"] for r in read(RUN / "dev_manifest.jsonl")}
    changes = {r["query"] for r in read(RUN / "predictions.jsonl") if not r["current"] and r["filters"]}
    risk = [r for r in panel if r["id"] not in dev and r["query"] in changes]
    picked = random.Random(SEED + 107).sample(risk, min(300, len(risk)))
    atomic_rows(RUN / "risk_blind.jsonl", work_packet(picked))
    print(len(risk), len(picked))
    write_json(
        RUN / "seal.json",
        dict(
            risk_population=len(risk),
            risk_sample=len(picked),
            hashes=hashes(),
            criteria=dict(
                recall_lower=0, precision_lower=-0.01, exact_lower=-0.01, false_upper=0.01, p95_ms=40
            ),
        ),
    )


if __name__ == "__main__":
    os.umask(0o077)
    freeze()
