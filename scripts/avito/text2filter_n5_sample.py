#!/usr/bin/env python3
"""Freeze disjoint Text2Filter N5 test, development and discovery packets."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import random

from audit_text2filter_population import read_frequencies
from text2filter import read_rows, save_jsonl
from avito_text2filter import Catalog
from avito_text2filter.study import family_key


SEED = 26120217


def historical_families(reports):
    families = set()
    for folder in ("text2filter_20261125", "text2filter_20261126",
                   "text2filter_20261126_v3", "text2filter_20261126_v4"):
        directory = reports / folder
        if not directory.is_dir():
            raise ValueError(f"Missing prior experiment: {directory}")
        for path in sorted(directory.rglob("*.jsonl")):
            for row in read_rows(path):
                if isinstance(row.get("query"), str):
                    families.add(family_key(row["query"]))
                if isinstance(row.get("family_key"), str):
                    families.add(row["family_key"])
    families.discard("")
    return families


def sample(counts, excluded, has_unresolved, *, seed=SEED, study_name="n5",
           test_sizes=(40, 40, 40, 40), dev_sizes=(20, 20, 20, 20),
           random_discovery=100, total_discovery=400, overlap_size=32):
    variants = defaultdict(Counter)
    for query, count in counts.items():
        variants[family_key(query)][query] += count
    frequency = {key: values.total() for key, values in variants.items()}
    ordered = sorted(variants, key=lambda key: (-frequency[key], key))
    strata = {
        "rank1_400": ordered[:400],
        "rank401_4000": ordered[400:4000],
        "tail_repeat": [key for key in ordered[4000:] if frequency[key] > 1],
        "singleton": [key for key in ordered[4000:] if frequency[key] == 1],
    }
    rng = random.Random(seed)
    manifest = []
    packets = defaultdict(list)
    reserved = set(excluded)
    populations = {}

    def representative(key):
        names, weights = zip(*sorted(variants[key].items()), strict=True)
        return rng.choices(names, weights=weights, k=1)[0]

    def add(split, key, query, stratum, probability=None):
        if key in reserved:
            raise ValueError("Text family appeared in multiple packets or a prior experiment")
        reserved.add(key)
        item_id = sha256((f"usedcars-{study_name}\0" + key).encode()).hexdigest()[:24]
        manifest.append({
            "id": item_id, "split": split, "family_key": key,
            "query_sha256": sha256(query.encode()).hexdigest(),
            "study": {"stratum": stratum, "probability": probability,
                      "family_count": frequency[key]},
        })
        packets[split].append({"id": item_id, "query": query})

    for (stratum, groups), test_size, dev_size in zip(
        strata.items(), test_sizes, dev_sizes, strict=True,
    ):
        eligible = [key for key in groups if key not in excluded]
        populations[stratum] = len(eligible)
        chosen = rng.sample(eligible, test_size + dev_size)
        for split, keys in (("test", chosen[:test_size]), ("dev", chosen[test_size:])):
            for key in keys:
                add(split, key, representative(key), stratum, len(keys) / len(eligible))
    pool = [key for key in ordered if key not in reserved]
    for key in rng.sample(pool, random_discovery):
        add("discovery", key, representative(key), "random")
    pool = [key for key in pool if key not in reserved]
    rng.shuffle(pool)
    for key in pool:
        if len(packets["discovery"]) == total_discovery:
            break
        query = representative(key)
        if has_unresolved(query):
            add("discovery", key, query, "parser_unresolved")
    if len(packets["discovery"]) != total_discovery:
        raise ValueError("Insufficient independent queries for discovery")
    for packet in packets.values():
        rng.shuffle(packet)
    overlap = rng.sample(packets["test"], overlap_size)
    return manifest, packets, overlap, populations


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--historical-reports", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    excluded = historical_families(args.historical_reports)
    catalog = Catalog.from_zip(args.archive)
    manifest, packets, overlap, populations = sample(
        read_frequencies(args.archive), excluded, lambda text: bool(catalog.parse(text)["unresolved"]),
    )
    args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
    save_jsonl(args.out / "manifest.jsonl", manifest)
    for name, packet in packets.items():
        save_jsonl(args.out / f"{name}_blind.jsonl", packet)
    save_jsonl(args.out / "test_a_blind.jsonl", packets["test"][:80])
    save_jsonl(args.out / "test_b_blind.jsonl", packets["test"][80:])
    first_ids = {row["id"] for row in packets["test"][:80]}
    save_jsonl(args.out / "test_overlap_for_a.jsonl", [row for row in overlap if row["id"] not in first_ids])
    save_jsonl(args.out / "test_overlap_for_b.jsonl", [row for row in overlap if row["id"] in first_ids])
    design = {"seed": SEED, "prior_families": len(excluded), "populations": populations,
              "test": 160, "test_overlap": 32, "dev": 80, "discovery": 400}
    (args.out / "design.json").write_text(json.dumps(design, indent=2) + "\n")
    print(json.dumps(design), flush=True)


if __name__ == "__main__":
    main()
