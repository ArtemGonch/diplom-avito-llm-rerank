#!/usr/bin/env python3
"""Reconcile private N6 gold labels while keeping adjudication blind."""

import argparse
import csv
import io
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZipFile

from text2filter import read_rows
from avito_text2filter.n5 import HIDDEN_TYPES, hidden_key
from avito_text2filter.study import filter_key


def index(path):
    rows = read_rows(path)
    indexed = {row["id"]: row for row in rows}
    if len(indexed) != len(rows):
        raise ValueError(f"{path.name}: duplicate IDs")
    return indexed


def catalog_ids(archive):
    with ZipFile(archive) as source, io.TextIOWrapper(source.open("attribute_values.csv"), encoding="utf-8") as file:
        return {(row["attribute_id"], row["value_id"]) for row in csv.DictReader(file) if row["value_id"]}


def validated(directory, name, assignment, allowed=None):
    labels = index(directory / f"{name}.jsonl")
    if labels.keys() != assignment.keys():
        raise ValueError(f"{name}: coverage differs from the frozen assignment")
    for key, row in labels.items():
        query = assignment[key]["query"]
        if row.get("status") != "reviewed" or query != row.get("query"):
            raise ValueError(f"{name}: unfinished annotation or altered query")
        if len(set(map(filter_key, row["filters"]))) != len(row["filters"]):
            raise ValueError(f"{name}: duplicate filters")
        if allowed is not None:
            for item in row["filters"]:
                attr, kind, value, *_ = filter_key(item)
                if (kind == "value" and (attr, value) not in allowed
                        or kind == "range" and attr not in {"price", "164669", "110012", "2687", "110011"}):
                    raise ValueError(f"{name}: filter is outside the supplied catalog")
        for field in row["filters"] + row["unresolved"]:
            start, end = field["start"], field["end"]
            if not (type(start) is type(end) is int and 0 <= start < end <= len(query)
                    and query[start:end] == field["evidence"]):
                raise ValueError(f"{name}: evidence does not match the query")
            if field.get("reason") == "hidden" and field.get("type") not in HIDDEN_TYPES:
                raise ValueError(f"{name}: unknown hidden label type")
    return labels


def atomic_rows(path, rows):
    with NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", delete=False) as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
        source = Path(file.name)
    source.replace(path)


def semantic_sets(row):
    return ({filter_key(item) for item in row["filters"]},
            {hidden_key(item) for item in row["unresolved"] if item.get("reason") == "hidden"})


def reconcile(directory, allowed=None):
    test = index(directory / "test_blind.jsonl")
    assignments = {group: index(directory / f"test_{group}_blind.jsonl") for group in ("a", "b")}
    if assignments["a"].keys() & assignments["b"].keys() or (
        assignments["a"] | assignments["b"]
    ) != test:
        raise ValueError("Primary assignments do not partition test")
    primary = {}
    overlap = {}
    for group, other in (("a", "b"), ("b", "a")):
        primary.update(validated(directory, f"test_{group}_labels", assignments[group], allowed))
        cross = index(directory / f"test_overlap_for_{group}.jsonl")
        if not cross.keys() <= assignments[other].keys() or any(
            row != test[key] for key, row in cross.items()
        ):
            raise ValueError("Invalid overlap assignment")
        overlap.update(validated(directory, f"test_overlap_{group}_labels", cross, allowed))
    if 5 * len(overlap) < len(test):
        raise ValueError("Fewer than 20 percent of families judged twice")
    filter_agreement = hidden_agreement = 0
    disputed = {}
    for key, second in overlap.items():
        a_filters, a_hidden = semantic_sets(primary[key])
        b_filters, b_hidden = semantic_sets(second)
        filter_agreement += a_filters == b_filters
        hidden_agreement += a_hidden == b_hidden
        if a_filters != b_filters or a_hidden != b_hidden:
            disputed[key] = test[key]
    atomic_rows(directory / "arbitration_blind.jsonl", disputed.values())
    arbitration_ready = not disputed or (directory / "arbitration_labels.jsonl").exists()
    if arbitration_ready:
        if disputed:
            primary.update(validated(directory, "arbitration_labels", disputed, allowed))
        atomic_rows(directory / "test_labels.jsonl", (primary[key] for key in test))
    return {"test": len(test), "overlap": len(overlap), "filter_set_matches": filter_agreement,
            "hidden_set_matches": hidden_agreement, "disputed": len(disputed),
            "complete": arbitration_ready}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sealed_directory", type=Path)
    parser.add_argument("--archive", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(reconcile(args.sealed_directory, catalog_ids(args.archive))))
