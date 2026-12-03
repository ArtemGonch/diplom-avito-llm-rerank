#!/usr/bin/env python3
"""Train, freeze, then evaluate the independent UsedCars Text2Filter N6 study."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import batched
import json
from pathlib import Path
import random
from types import SimpleNamespace

from text2filter import proposals_v3, read_rows, save_jsonl
from run_text2filter_n5 import (THRESHOLDS, V3_THRESHOLD, candidate_coverage, checksum,
                                dev_objective, json_save)
from avito_text2filter import Catalog
from avito_text2filter.n5 import HIDDEN_TYPES, add_hidden, paired_bootstrap, teacher_result
from avito_text2filter.n5_hidden import hidden_runner, train_hidden
from avito_text2filter.n6 import hidden_scores, paired_hidden_f1, proposals_v6, rule_spans
from avito_text2filter.student import student_runner, train
from avito_text2filter.study import assemble, evaluate, family_key, filter_key


HIDDEN_GRID = (0.25, 0.35, 0.50, 0.65, 0.80, 0.95)
MATCHED_SEED = 261203
STEPS = 300
BIO_STEPS = 300


def validate_labels(rows, manifest, *, require_complete=True):
    ids = {row["id"]: row for row in manifest}
    by_id = {row["id"]: row for row in rows}
    if (len(ids) != len(manifest) or len(by_id) != len(rows) or not by_id.keys() <= ids.keys()
            or (require_complete and by_id.keys() != ids.keys())):
        raise ValueError("Labels must match the IDs in the frozen split")
    for row in rows:
        record = ids[row["id"]]
        query = row["query"]
        if (sha256(query.encode()).hexdigest() != record["query_sha256"]
                or family_key(query) != record["family_key"]
                or row.get("status") != "reviewed"):
            raise ValueError("Expected reviewed labels for the exact frozen query")
        if not isinstance(row.get("filters"), list) or not isinstance(row.get("unresolved"), list):
            raise ValueError("Expected complete reviewed filters and unresolved spans")
        for span in row["filters"] + row["unresolved"]:
            start, end = span["start"], span["end"]
            if not (type(start) is type(end) is int and 0 <= start < end <= len(query)
                    and query[start:end] == span["evidence"]):
                raise ValueError("Reviewed labels must be grounded in the frozen query")
            if span.get("reason") == "hidden" and span.get("type") not in HIDDEN_TYPES:
                raise ValueError("Unknown reviewed hidden type")
    return sorted(rows, key=lambda row: row["id"])


def auxiliary_pairs(rows, cache, catalog):
    """Match extra budgets by label using one reviewed query pool in both arms."""
    source = {r["id"]: r for r in cache}
    if len(source) != len(cache):
        raise ValueError("Duplicate Qwen input ID")
    arms = {"control": defaultdict(list), "qwen": defaultdict(list)}
    for row in rows:
        mined = source.get(row["id"])
        if mined is None or mined["status"] != "qwen_candidate":
            continue
        options = proposals_v6(catalog, row["query"])[1]
        if mined["query"] != row["query"] or mined["options"] != options:
            raise ValueError("Qwen cache does not match the grounded v6 options")
        try:
            verified_cache = teacher_result(json.loads(mined["raw_response"]), row["query"], options)
        except (ValueError, KeyError, TypeError) as error:
            raise ValueError("Qwen cache does not match a valid raw response") from error
        if verified_cache["filters"] != mined["filters"]:
            raise ValueError("Qwen cache filters do not match raw response")
        gold = {filter_key(f) for f in row["filters"]}
        teacher = {filter_key(f) for f in mined["filters"]}
        # Keep each candidate key once here. The trainer sees the same admitted evidence
        # variants in both arms where they exist.
        for key in sorted({filter_key(option) for option in options}, key=repr):
            sample = (row["id"], key)
            label = int(key in gold)
            arms["control"][label].append(sample)
            if (key in teacher) == bool(label):
                arms["qwen"][label].append(sample)
    rng = random.Random(MATCHED_SEED)
    by_id = {row["id"]: row for row in rows}
    selected = {name: defaultdict(set) for name in arms}
    counts = {}
    for label in (0, 1):
        pool = arms["control"][label]
        budget = min(64, len(pool) // 2, len(arms["qwen"][label]))
        counts[label] = budget
        for arm in arms:
            for uid, key in rng.sample(arms[arm][label], budget):
                selected[arm][uid].add(key)
    results = {}
    for arm, chosen in selected.items():
        results[arm] = []
        for uid, keys in sorted(chosen.items()):
            row = by_id[uid]
            gold = {filter_key(f) for f in row["filters"]}
            options = proposals_v6(catalog, row["query"])[1]
            unique = {filter_key(option): option for option in options}
            results[arm].append({
                "id": uid, "query": row["query"], "status": "audited_pairs",
                "filters": [unique[key] for key in sorted(keys & gold, key=repr)],
                "verified_rejections": [unique[key] for key in sorted(keys - gold, key=repr)],
            })
    overlap = sum(len(selected["control"][uid] & keys) for uid, keys in selected["qwen"].items())
    return results, {"pairs_per_arm": counts, "overlap_pairs": overlap,
                     "valid_teacher_queries": sum(row["id"] in source and
                                                  source[row["id"]]["status"] == "qwen_candidate" for row in rows)}


def manifest_rows(args, split):
    return [row for row in read_rows(args.run / "development_manifest.jsonl") if row["split"] == split]


def models(args):
    return {
        "v3": (proposals_v3, args.v3),
        "n6_frozen": (proposals_v6, args.v3),
        "n6_control": (proposals_v6, args.run / "control"),
        "n6_qwen": (proposals_v6, args.run / "qwen"),
    }


def train_models(args, catalog):
    discovery = validate_labels(read_rows(args.run / "discovery_labels.jsonl"),
                                manifest_rows(args, "discovery"), require_complete=False)
    reserved = {row["family_sha256"] for row in read_rows(args.run / "reserved.jsonl")}
    dev = {row["family_key"] for row in manifest_rows(args, "dev")}
    if any(family_key(row["query"]) in dev or sha256(family_key(row["query"]).encode()).hexdigest() in reserved
           for row in discovery):
        raise ValueError("A discovery family crossed a reserved split")
    raw_cache = read_rows(args.run / "qwen_discovery.jsonl")
    reviewed_ids = {row["id"] for row in discovery}
    cache_ids = {row["id"] for row in raw_cache}
    # Keep unmatched rows for equal common reference training, while reserving a
    # mined-heavy subset for equal-budget pair selection across the two arms.
    mined_rows = [row for row in discovery if row["id"] in cache_ids]
    rng = random.Random(MATCHED_SEED)
    rng.shuffle(mined_rows)
    auxiliary = mined_rows[:len(mined_rows) // 2]
    auxiliary_ids = {row["id"] for row in auxiliary}
    reviewed = [row for row in discovery if row["id"] not in auxiliary_ids]
    weak, budgets = auxiliary_pairs(auxiliary, [row for row in raw_cache if row["id"] in reviewed_ids], catalog)
    if not budgets["pairs_per_arm"][1]:
        raise ValueError("Matched augmentation needs at least one independently verified Qwen-positive pair")
    manifest = [{"id": row["id"], "split": "train", "family_key": family_key(row["query"]),
                 "query_sha256": sha256(row["query"].encode()).hexdigest()} for row in reviewed]
    save_jsonl(args.run / "train_manifest.jsonl", manifest)
    save_jsonl(args.run / "train_reference.jsonl", reviewed)
    summary = {"common_filter_queries": len(reviewed), "auxiliary_queries": len(auxiliary), "matched": budgets}
    for arm, rows in weak.items():
        pseudo = args.run / f"pairs_{arm}.jsonl"
        save_jsonl(pseudo, rows)
        summary[arm] = train(catalog, proposals_v6, SimpleNamespace(
            manifest=args.run / "train_manifest.jsonl", train=args.run / "train_reference.jsonl",
            pseudo=pseudo, base=args.base, out=args.run / arm, steps=STEPS, linker="v6",
        ), read_rows)
        print(f"N6 trained {arm}", flush=True)
    summary["bio"] = train_hidden(discovery, args.base, args.run / "hidden", steps=BIO_STEPS)
    json_save(args.run / "training.json", summary)


def batch_predictions(infer, gold, at):
    results = []
    for batch in batched(gold, 32):
        queries = [row["query"] for row in batch]
        inferred = infer.batch(queries, at=at)
        results.extend({"id": row["id"], "query": row["query"], **prediction}
                       for row, prediction in zip(batch, inferred, strict=True))
    return results


def hidden_predictions(filtered, method, threshold=None):
    if method is None:
        return filtered
    if threshold is None:
        return [add_hidden(row, row["query"], method(row["query"])) for row in filtered]
    output = []
    for batch in batched(filtered, 32):
        spans = method.batch([row["query"] for row in batch], threshold)
        output.extend(add_hidden(row, row["query"], evidence) for row, evidence in zip(batch, spans, strict=True))
    return output


def model_checksums(args):
    paths = {name: path for name, (_, path) in models(args).items()}
    paths["hidden"] = args.run / "hidden"
    return {name: {file.name: checksum(file) for file in sorted(path.iterdir()) if file.is_file()}
            for name, path in paths.items()}


def code_checksums():
    script = Path(__file__).resolve()
    source = script.parents[2] / "src" / "avito_text2filter"
    return {str(file.relative_to(source.parents[1])): checksum(file)
            for file in [script, script.with_name("text2filter.py"), script.with_name("run_text2filter_n5.py"),
                         *sorted(source.glob("*.py"))]}


def select(args, catalog):
    dev = manifest_rows(args, "dev")
    gold = validate_labels(read_rows(args.run / "dev_labels.jsonl"), dev)
    scoring = [{**row, "split": "test"} for row in dev]
    chosen, summaries = {}, {}
    for name, (propose, path) in models(args).items():
        infer = student_runner(catalog, path, propose, assemble, allow_linked=True)
        grid = (V3_THRESHOLD,) if name in {"v3", "n6_frozen"} else THRESHOLDS
        scores = {value: evaluate(gold, batch_predictions(infer, gold, value), scoring)["families"]
                  for value in grid}
        if name == "v3":
            reference = scores[V3_THRESHOLD]
        chosen[name] = max(grid, key=lambda value: (dev_objective(scores[value], reference), value))
        summaries[name] = scores
        print(f"N6 {name}: dev threshold {chosen[name]}", flush=True)
    overrides = ("n6_frozen", "n6_control", "n6_qwen")
    eligible = [name for name in overrides if dev_objective(summaries[name][chosen[name]], reference)[0]]
    winner = max(eligible, key=lambda name: dev_objective(summaries[name][chosen[name]], reference),
                 default="v3")
    # Hold the main filter output fixed while comparing hidden span methods.
    filtered = batch_predictions(
        student_runner(catalog, args.v3, proposals_v3, assemble, allow_linked=True), gold, V3_THRESHOLD,
    )
    spans = hidden_runner(args.run / "hidden")
    hidden_grid = {threshold: hidden_scores(gold, hidden_predictions(filtered, spans, threshold))
                   for threshold in HIDDEN_GRID}
    hidden_threshold = max(HIDDEN_GRID, key=lambda value: (hidden_grid[value]["all"]["f1"] or 0, value))
    design = json.loads((args.run / "design.json").read_text())
    json_save(args.run / "frozen.json", {
        "winner": winner, "thresholds": chosen, "hidden_threshold": hidden_threshold, "dev": summaries,
        "hidden_dev": hidden_grid, "archive_sha256": checksum(args.archive),
        "test_manifest_sha256": design["manifest_sha256"],
        "development_manifest_sha256": checksum(args.run / "development_manifest.jsonl"),
        "models": model_checksums(args), "code": code_checksums(),
    })


def attribute_counts(gold, predicted):
    support = defaultdict(Counter)
    for actual, observed in zip(gold, predicted, strict=True):
        truth = {filter_key(row) for row in actual["filters"]}
        output = {filter_key(row) for row in observed["filters"]}
        for key in truth | output:
            support[key[0]].update({"tp": key in (truth & output), "gold": key in truth, "predicted": key in output})
    for counts in support.values():
        counts["precision"] = counts["tp"] / counts["predicted"] if counts["predicted"] else None
        counts["recall"] = counts["tp"] / counts["gold"] if counts["gold"] else None
    return support


def score(args, catalog):
    if (args.run / "metrics.json").exists():
        raise ValueError("N6 test was already scored")
    frozen = json.loads((args.run / "frozen.json").read_text())
    if (checksum(args.archive) != frozen["archive_sha256"]
            or checksum(args.test_manifest) != frozen["test_manifest_sha256"]
            or checksum(args.run / "development_manifest.jsonl") != frozen["development_manifest_sha256"]
            or model_checksums(args) != frozen["models"] or code_checksums() != frozen["code"]):
        raise ValueError("N6 configuration changed since selection")
    manifest = [row for row in read_rows(args.test_manifest) if row["split"] == "test"]
    gold = validate_labels(read_rows(args.test_labels), manifest)
    predictions = {name: batch_predictions(student_runner(catalog, path, propose, assemble, allow_linked=True),
                                           gold, frozen["thresholds"][name])
                   for name, (propose, path) in models(args).items()}
    for arm in ("n6_control", "n6_qwen"):
        propose, path = models(args)[arm]
        predictions[arm + "_fixed"] = (
            predictions[arm] if frozen["thresholds"][arm] == V3_THRESHOLD else
            batch_predictions(student_runner(catalog, path, propose, assemble, allow_linked=True),
                              gold, V3_THRESHOLD)
        )
    winner = frozen["winner"]
    comparisons = {}
    for a, b in ((winner, "v3"), ("n6_frozen", "v3"), ("n6_control", "n6_frozen"),
                 ("n6_qwen", "n6_control"), ("n6_qwen_fixed", "n6_control_fixed")):
        comparisons[f"{a}_vs_{b}"] = paired_bootstrap(gold, predictions[b], predictions[a], manifest)
    decisions = comparisons[f"{winner}_vs_v3"]["families"]
    gates = {key: bool(row["ci95"] and (row["ci95"][0] > 0 if key == "filter_recall" else row["ci95"][0] >= -.01))
             for key, row in decisions.items()}
    active = predictions["v3"]
    hidden = {
        "none": active,
        "rules": hidden_predictions(active, rule_spans),
        "bio": hidden_predictions(active, hidden_runner(args.run / "hidden"), frozen["hidden_threshold"]),
    }
    hidden_comparison = {
        "rules_vs_none": paired_hidden_f1(gold, hidden["none"], hidden["rules"], manifest),
        "bio_vs_rules": paired_hidden_f1(gold, hidden["rules"], hidden["bio"], manifest),
        "bio_vs_none": paired_hidden_f1(gold, hidden["none"], hidden["bio"], manifest),
    }
    hidden_choice = ("bio" if (hidden_comparison["bio_vs_rules"]["ci95"][0] > 0 and
                               hidden_comparison["bio_vs_none"]["ci95"][0] > 0) else
                     "rules" if hidden_comparison["rules_vs_none"]["ci95"][0] > 0 else "none")
    near = [row for row in manifest if not row["study"].get("near_seen", True)]
    near_ids = {row["id"] for row in near}
    counters_v6 = Counter()
    coverage_v6 = candidate_coverage(gold, catalog, lambda cat, query: proposals_v6(cat, query, counters_v6))
    summary = {
        "study": "N6 closed test with independent Astra model annotations",
        "families": len(gold), "winner": winner, "thresholds": frozen["thresholds"],
        "metrics": {name: evaluate(gold, rows, manifest) for name, rows in predictions.items()},
        "not_near_previous_count": len(near),
        "not_near_previous": {name: evaluate([row for row in gold if row["id"] in near_ids],
                                             [r for r in rows if r["id"] in near_ids], near)
                              for name, rows in predictions.items()} if near else None,
        "by_attribute": {name: attribute_counts(gold, rows) for name, rows in predictions.items()},
        "candidate_coverage": {"v3": candidate_coverage(gold, catalog, proposals_v3), "n6": coverage_v6},
        "candidate_limits": counters_v6, "comparisons": comparisons,
        "promotion_gate": gates, "promoted": all(gates.values()),
        "hidden_threshold": frozen["hidden_threshold"], "hidden_choice": hidden_choice,
        "hidden_scope": "Unweighted sample micro, conditional on frozen v3 filter output",
        "hidden": {name: hidden_scores(gold, rows) for name, rows in hidden.items()},
        "hidden_paired": hidden_comparison,
        "training": json.loads((args.run / "training.json").read_text()),
    }
    for name, rows in predictions.items():
        save_jsonl(args.run / f"pred_{name}.jsonl", rows)
    save_jsonl(args.run / "pred_hidden.jsonl", hidden[hidden_choice])
    json_save(args.run / "metrics.json", summary)


def population(args, catalog):
    from audit_text2filter_population import read_frequencies

    frozen = json.loads((args.run / "frozen.json").read_text())
    result = json.loads((args.run / "metrics.json").read_text())
    if (checksum(args.archive) != frozen["archive_sha256"]
            or model_checksums(args) != frozen["models"] or code_checksums() != frozen["code"]):
        raise ValueError("N6 configuration changed since evaluation")
    counts = read_frequencies(args.archive)
    totals = {}
    for name in dict.fromkeys(("v3", result["winner"])):
        propose, path = models(args)[name]
        infer = student_runner(catalog, path, propose, assemble, allow_linked=True)
        output = Counter()
        for batch in batched(counts.items(), 48):
            queries, weights = zip(*batch, strict=True)
            rows = infer.batch(queries, at=frozen["thresholds"][name])
            for row, weight in zip(rows, weights, strict=True):
                output.update({"texts": 1, "events": weight, "texts_with_filters": bool(row["filters"]),
                               "events_with_filters": weight * bool(row["filters"])})
        totals[name] = output
    json_save(args.run / "population.json", {"scope": "Output coverage, without accuracy labels", "totals": totals})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("train", "select", "score", "population"))
    for name in ("archive", "run", "v3", "base"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--test-manifest", type=Path)
    parser.add_argument("--test-labels", type=Path)
    args = parser.parse_args()
    if args.stage == "score" and (args.test_manifest is None or args.test_labels is None):
        parser.error("score requires explicit access to the frozen test manifest and labels")
    if args.stage != "score" and (args.test_manifest is not None or args.test_labels is not None):
        parser.error("only score accepts test data paths")
    catalog = Catalog.from_zip(args.archive)
    {"train": train_models, "select": select, "score": score, "population": population}[args.stage](args, catalog)


if __name__ == "__main__":
    main()
