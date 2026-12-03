#!/usr/bin/env python3
"""Freeze the private Text2Filter N6 annotation assignments."""

import argparse
from hashlib import file_digest, sha256
import json
from pathlib import Path
import re

from text2filter_n5_sample import (
    Catalog, family_key, historical_families, read_frequencies, read_rows, sample, save_jsonl,
)


SEED = 261203
TRANSLITERATION = dict(zip(
    "абвгдежзийклмнопрстуфхцчшщъыьэюя",
    ("a", "b", "v", "g", "d", "e", "zh", "z", "i", "y", "k", "l", "m", "n",
     "o", "p", "r", "s", "t", "u", "f", "kh", "ts", "ch", "sh", "shch",
     "", "y", "", "e", "yu", "ya"),
    strict=True,
))


def near_key(query):
    normalized = "".join(TRANSLITERATION.get(c, c) for c in family_key(query))
    return re.sub(r"[\W_]+", "", normalized)


def checksum(path):
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def freeze(archive, reports, out):
    previous = reports / "text2filter_dec02" / "manifest.jsonl"
    excluded = historical_families(reports) | {row["family_key"] for row in read_rows(previous)}
    catalog = Catalog.from_zip(archive)
    manifest, packets, overlap, populations = sample(
        read_frequencies(archive), excluded, lambda text: bool(catalog.parse(text)["unresolved"]),
        seed=SEED, study_name="n6", test_sizes=(80, 160, 160, 160),
        dev_sizes=(20, 40, 40, 40), random_discovery=200, total_discovery=600,
        overlap_size=112,
    )
    trainlike = excluded | {row["family_key"] for row in manifest if row["split"] != "test"}
    near_train = {near_key(query) for query in trainlike}
    for row in manifest:
        row["study"]["near_seen"] = near_key(row["family_key"]) in near_train
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    sealed = out / "sealed"
    sealed.mkdir(mode=0o700)
    save_jsonl(sealed / "manifest.jsonl", manifest)
    save_jsonl(out / "development_manifest.jsonl", [row for row in manifest if row["split"] != "test"])
    save_jsonl(out / "reserved.jsonl", [
        {"family_sha256": sha256(row["family_key"].encode()).hexdigest()}
        for row in manifest if row["split"] != "discovery"
    ])
    for name, packet in packets.items():
        save_jsonl((sealed if name == "test" else out) / f"{name}_blind.jsonl", packet)
    midpoint = len(packets["test"]) // 2
    test_a, test_b = packets["test"][:midpoint], packets["test"][midpoint:]
    first_ids = {row["id"] for row in test_a}
    save_jsonl(sealed / "test_a_blind.jsonl", test_a)
    save_jsonl(sealed / "test_b_blind.jsonl", test_b)
    save_jsonl(sealed / "test_overlap_for_a.jsonl", [row for row in overlap if row["id"] not in first_ids])
    save_jsonl(sealed / "test_overlap_for_b.jsonl", [row for row in overlap if row["id"] in first_ids])
    design = {
        "seed": SEED, "archive_sha256": checksum(archive), "n5_manifest_sha256": checksum(previous),
        "manifest_sha256": checksum(sealed / "manifest.jsonl"),
        "prior_families": len(excluded), "populations": populations,
        "counts": {name: len(packet) for name, packet in packets.items()},
        "test_overlap": len(overlap),
    }
    (out / "design.json").write_text(json.dumps(design, indent=2) + "\n")
    return design


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--historical-reports", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(freeze(args.archive, args.historical_reports, args.out), indent=2))


if __name__ == "__main__":
    main()
