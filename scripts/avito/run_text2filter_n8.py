#!/usr/bin/env python3
"""Prepare, evaluate, and reproduce the private Text2Filter N8 experiment."""

import argparse
import json
from pathlib import Path
import random
from shutil import copyfile

from run_text2filter_n7 import ROOT, catalog_values, fingerprint, old_families, write_json
from audit_text2filter_population import read_frequencies
from avito_text2filter.n7 import sample_split
from avito_text2filter.n8 import close_families
from text2filter import read_rows
from text2filter_n6_reference import atomic_rows

SEED = 26120981
HISTORICAL = (
    "text2filter_n7/dev_manifest.jsonl",
    "text2filter_n7/sealed/test_manifest.jsonl",
    "text2filter_n7/sealed/challenge_manifest.jsonl",
    "text2filter_n7/n6_audit_manifest.jsonl",
    "text2filter_n7/n6_known_disputes_blind.jsonl",
)


def prepare(args):
    project_reports = args.run.parent
    counts = read_frequencies(args.archive)
    used = old_families(project_reports)
    for name in HISTORICAL:
        for row in read_rows(project_reports / name):
            used.update(value for key in ("query", "family_key") if (value := row.get(key)))
    groups = close_families(set(counts) | used)
    entries, strata = sample_split(counts, used, test_size=1200, dev_size=240, seed=SEED,
                                   family=groups.__getitem__, study_name="n8", test_first=True)
    rng = random.Random(SEED)
    excluded = {groups[query] for query in used}
    reserved = excluded | {row["near"] for row in entries}
    train_pool = {}
    for query in sorted(counts, key=lambda text: (-counts[text], text)):
        if groups[query] and groups[query] not in reserved:
            train_pool.setdefault(groups[query], query)
    both = rng.sample(sorted(train_pool), 2300)
    args.run.mkdir(parents=True, mode=0o700, exist_ok=False)
    sealed = args.run / "sealed"
    sealed.mkdir(mode=0o700)
    for split, folder in (("dev", args.run), ("test", sealed)):
        rows = [row for row in entries if row["split"] == split]
        atomic_rows(folder / f"{split}_manifest.jsonl", rows)
        midpoint = len(rows) // 2
        packets = (rows[:midpoint], rows[midpoint:])
        for i, group in enumerate(("a", "b")):
            atomic_rows(folder / f"{split}_{group}_blind.jsonl",
                        ({"id": r["id"], "query": r["query"]} for r in packets[i]))
            secondary = packets[1 - i]
            atomic_rows(folder / f"{split}_{group}_overlap_blind.jsonl",
                        ({"id": r["id"], "query": r["query"]}
                         for r in rng.sample(secondary, (len(secondary) + 4) // 5)))
    for split, names in (("train", both[:2000]), ("teacher_audit", both[2000:])):
        atomic_rows(args.run / f"{split}_pool.jsonl",
                    ({"id": f"{split}-{i:04d}", "query": train_pool[key]} for i, key in enumerate(names)))
    catalog = [r for r in catalog_values(args.archive) if r["value_id"]]
    atomic_rows(args.run / "catalog.jsonl", catalog)
    copyfile(project_reports / "text2filter_n7/meeting.json", args.run / "meeting_reference.json")
    write_json(args.run / "design.json", {
        "seed": SEED, "strata": strata, "events": sum(counts.values()), "texts": len(counts),
        "archive_sha256": fingerprint(args.archive), "train_pool": 2000, "teacher_audit_pool": 300,
        "test_size_rationale": "Maximum budget of 1200. Even the optimistic iid guard calculation "
        "for 800 families with 40% clean empty and 2% discordant yields a 95% half-width of 1.55 pp; "
        "unequal weights and fewer usable rows lower precision further. No guarantee of 80% power.",
    })
    print(json.dumps(strata))


def reconcile(args):
    from text2filter_n7_audit import reconcile_n7
    result = reconcile_n7(args.run, args.archive, args.split)
    write_json(args.run / f"annotation_{args.split}.json", result)
    print(json.dumps(result))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "reconcile", "diagnose", "develop", "evaluate", "report", "teacher", "audit-teacher", "train"))
    parser.add_argument("--archive", type=Path, default=ROOT / "data/text2filter/text_queries_filters.zip")
    parser.add_argument("--run", type=Path, default=ROOT / "reports/text2filter_n8")
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    parser.add_argument("--preview", action="store_true",
                        help="Score development without freezing or reuse scores for an interrupted teacher pilot")
    args = parser.parse_args()
    if args.stage in ("prepare", "reconcile"):
        globals()[args.stage](args)
    elif args.stage in ("teacher", "audit-teacher", "train"):
        import text2filter_n8_teacher
        getattr(text2filter_n8_teacher, args.stage.replace("-", "_"))(args)
    else:
        import text2filter_n8_experiment
        getattr(text2filter_n8_experiment, args.stage)(args)


if __name__ == "__main__":
    main()
