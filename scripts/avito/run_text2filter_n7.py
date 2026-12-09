#!/usr/bin/env python3
"""Build and reproduce the independent UsedCars Text2Filter N7 study."""

import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import io
import json
from pathlib import Path
import random
import re
import sys
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from audit_text2filter_population import read_frequencies, fingerprint
from text2filter import read_rows, save_jsonl
from text2filter_n5_sample import historical_families
from avito_text2filter.n7 import SEED, classify_intent, near_key, sample_split
from avito_text2filter.study import family_key


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def work_packet(rows):
    return [{"id": row["id"], "query": row["query"]} for row in rows]


def old_families(reports):
    excluded = historical_families(reports)
    for folder in ("text2filter_dec02", "text2filter_n6"):
        paths = sorted((reports / folder).rglob("*.jsonl"))
        if not paths:
            raise ValueError(f"Missing history for {folder}")
        for path in paths:
            for row in read_rows(path):
                if isinstance(row.get("query"), str):
                    excluded.add(family_key(row["query"]))
                if isinstance(row.get("family_key"), str):
                    excluded.add(row["family_key"])
    return excluded


def catalog_values(archive):
    with ZipFile(archive) as source, io.TextIOWrapper(source.open("attribute_values.csv"), encoding="utf-8") as file:
        return list(csv.DictReader(file))


def challenge_packet(counts, excluded, values, rng):
    labels = [r["value_name"].casefold() for r in values if r["attribute_name"] == "Поколение"]
    codes = {word for label in labels for word in re.findall(r"(?<!\w)[a-z]{1,3}\d{1,3}[a-z]?(?!\w)", label)}
    named = re.compile(r"\b(?:поколен\w*|рестайлинг\w*|кузов\w*|mk\s*[1-9]|[ivx]{2,5})\b", re.I)
    numeric = re.compile(r"\b\d{5,}\b|\b(?:колодки|бампер|на запчасти|пробег)\b", re.I)
    pools = {"generation_hint": [], "hard_negative_hint": []}
    seen = {near_key(query) for query in excluded} | {"330365", "uaz330365"}
    keys = sorted(counts, key=lambda query: (-counts[query], query))
    rng.shuffle(keys)
    for query in keys:
        key = near_key(query)
        if not key or key in seen:
            continue
        tokens = query.casefold().split()
        if len(tokens) > 1 and (named.search(query) or codes.intersection(tokens)):
            pools["generation_hint"].append(query)
        elif numeric.search(query):
            pools["hard_negative_hint"].append(query)
        else:
            continue
        seen.add(key)
    selected = []
    for group, pool in pools.items():
        for query in pool[:40]:
            item_id = sha256(f"n7-challenge\0{near_key(query)}".encode()).hexdigest()[:24]
            selected.append({"id": item_id, "query": query, "group": group})
    rng.shuffle(selected)
    return selected


def prepare(args):
    run, archive, reports = args.run, args.archive, args.run.parent
    run.mkdir(mode=0o700, parents=True, exist_ok=True)
    sealed = run / "sealed"
    sealed.mkdir(mode=0o700, exist_ok=False)
    counts = read_frequencies(archive)
    excluded = old_families(reports)
    entries, strata = sample_split(counts, excluded)
    rng = random.Random(SEED)
    by_split = {name: [row for row in entries if row["split"] == name] for name in ("dev", "test")}
    challenge = challenge_packet(counts, excluded | {row["query"] for row in entries},
                                 catalog_values(archive), rng)
    for name, rows in {**by_split, "challenge": challenge}.items():
        directory = run if name == "dev" else sealed
        save_jsonl(directory / f"{name}_manifest.jsonl", rows)
        midpoint = len(rows) // 2
        groups = [rows[:midpoint], rows[midpoint:]]
        for i, group in enumerate(("a", "b")):
            save_jsonl(directory / f"{name}_{group}_blind.jsonl", work_packet(groups[i]))
            secondary = groups[1 - i]
            save_jsonl(directory / f"{name}_{group}_overlap_blind.jsonl",
                       work_packet(rng.sample(secondary, (len(secondary) + 4) // 5)))

    old = reports / "text2filter_n6" / "sealed"
    groups = defaultdict(list)
    manifest = {row["id"]: row for row in read_rows(old / "manifest.jsonl")}
    for row in read_rows(old / "test_labels.jsonl"):
        groups[(manifest[row["id"]]["study"]["stratum"], bool(row["filters"]))].append(row)
    target = {}
    remaining = 112
    for key in groups:
        target[key] = max(1, len(groups[key]) // 5)
        remaining -= target[key]
    for key in sorted(groups, key=lambda key: -(len(groups[key]) % 5)):
        if remaining <= 0:
            break
        if target[key] < len(groups[key]):
            target[key] += 1
            remaining -= 1
    while remaining > 0:
        key = max(groups, key=lambda key: len(groups[key]) - target[key])
        target[key] += 1
        remaining -= 1
    overlap = [{**row, "audit_probability": target[key] / len(group)}
               for key, group in groups.items() for row in rng.sample(group, target[key])]
    rng.shuffle(overlap)
    save_jsonl(run / "n6_audit_manifest.jsonl",
               [{"id": row["id"], "audit_probability": row["audit_probability"]} for row in overlap])
    save_jsonl(run / "n6_audit_blind.jsonl", work_packet(overlap))
    save_jsonl(run / "n6_known_disputes_blind.jsonl", read_rows(old / "arbitration_blind.jsonl"))
    write_json(run / "design.json", {
        "seed": SEED, "archive_sha256": fingerprint(archive), "strata": strata,
        "counts": {**{k: len(v) for k, v in by_split.items()}, "challenge": len(challenge),
                   "n6_audit": len(overlap)}, "excluded_previous": len(excluded),
        "test_sha256": fingerprint(sealed / "test_manifest.jsonl"),
        "challenge_sha256": fingerprint(sealed / "challenge_manifest.jsonl"),
    })


def screen(args):
    counts = read_frequencies(args.archive)
    totals = defaultdict(Counter)

    def rows():
        for query, n in counts.items():
            label, reason = classify_intent(query)
            totals[label].update(texts=1, events=n)
            yield {"query": query, "frequency": n, "intent": label,
                   "exclude": label == "parts", "reason": reason}

    save_jsonl(args.run / "parts_mask.jsonl", rows())
    write_json(args.run / "parts_summary.json", {
        "policy": "n7-parts-v1", "totals": totals, "texts": len(counts),
        "events": sum(counts.values()), "archive_sha256": fingerprint(args.archive),
        "mask_sha256": fingerprint(args.run / "parts_mask.jsonl"),
    })


def audit(args):
    from text2filter_n7_audit import n6_quality, n6_replay, reconcile_n7

    write_json(args.run / "n6_replay.json", n6_replay(args.run, args.archive))
    write_json(args.run / "n6_audit_summary.json", n6_quality(args.run, args.archive))
    status = {name: reconcile_n7(args.run, args.archive, name)
              for name in ("dev", "test", "challenge")}
    write_json(args.run / "annotation_status.json", status)
    print(json.dumps(status, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    handlers = {"prepare": prepare, "screen": screen, "audit": audit}
    parser.add_argument("stage", choices=(*handlers, "index", "calibrate", "evaluate", "teacher", "report"))
    parser.add_argument("--run", type=Path, default=ROOT / "reports" / "text2filter_n7")
    parser.add_argument("--archive", type=Path, default=ROOT / "data/text2filter/text_queries_filters.zip")
    args = parser.parse_args()
    if args.stage in handlers:
        handlers[args.stage](args)
    elif args.stage == "report":
        from text2filter_n7_report import report
        report(args)
    else:
        from text2filter_n7_experiment import build_index, calibrate, evaluate_locked
        from text2filter_n7_teacher import teacher
        stages = {"index": build_index, "calibrate": calibrate, "evaluate": evaluate_locked, "teacher": teacher}
        stages[args.stage](args)


if __name__ == "__main__":
    main()
