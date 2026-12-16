"""Fresh panels and offline verification for Text2Filter N11."""

import argparse
import os
import random
from collections import Counter

from run_text2filter_n10 import (
    ARCHIVE,
    ROOT,
    allocate,
    atomic_rows,
    exclusions,
    fingerprint,
    make_panel,
    read_frequencies,
    read_rows,
    reconcile,
    sample_panel,
    work_packet,
    write_json,
)

SEED = 26121611
RUN = ROOT / "reports/text2filter_n11"


def prepare(run):
    if (run / "design.json").exists():
        raise ValueError("Frozen panel already exists")
    run.mkdir(exist_ok=True, parents=True, mode=0o700)
    excluded = exclusions(argparse.Namespace(run=run.parent / "text2filter_n9"), test=True)
    for folder in ("text2filter_n9", "text2filter_iterations", "text2filter_n10"):
        for p in (run.parent / folder).rglob("*manifest.jsonl"):
            excluded.update(r["query"] for r in read_rows(p) if r.get("query"))
    counts = read_frequencies(ARCHIVE)
    panel = make_panel(counts, excluded, seed=SEED)
    design = dict(
        seed=SEED,
        archive=fingerprint(ARCHIVE),
        families=len(panel),
        events=sum(r["study"]["family_count"] for r in panel),
    )
    rng = random.Random(SEED)
    for split, n in [("test", 1200), ("dev", 400)]:
        sizes = Counter(r["study"]["stratum"] for r in panel)
        quota = allocate(sizes, n)
        strata = {k: dict(families=v, test=quota[k]) for k, v in sizes.items()}
        picked = sample_panel(panel, strata, seed=SEED + n)
        ids = {r["id"] for r in picked}
        panel = [r for r in panel if r["id"] not in ids]
        packets = [[], []]
        for k in sorted(sizes):
            group = [r for r in picked if r["study"]["stratum"] == k]
            for i, r in enumerate(group):
                r["split"] = split
                r["study"]["spelling_probability"] = counts[r["query"]] / r["study"]["family_count"]
                packets[i % 2].append(r)
            for r in rng.sample(group, round(len(group) * 0.2)):
                packets[int(r in packets[0])].append(r)
        atomic_rows(run / f"{split}_manifest.jsonl", picked)
        for key, rows in zip("ab", packets):
            rng.shuffle(rows)
            atomic_rows(run / f"{split}_{key}_blind.jsonl", work_packet(rows))
        design[split] = strata
    design["checksums"] = {p.name: fingerprint(p) for p in run.glob("*.jsonl")}
    write_json(run / "design.json", design)


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser()
    cli.add_argument("stage", choices=["prepare", "labels"])
    cli.add_argument("--split", default="dev")
    args = cli.parse_args()
    if args.stage == "prepare":
        prepare(RUN)
    else:
        reconcile(RUN, args.split)
