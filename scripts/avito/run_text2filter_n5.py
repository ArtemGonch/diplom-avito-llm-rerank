#!/usr/bin/env python3
"""Select Text2Filter N5 thresholds on development, then evaluate the locked test."""
import argparse
from collections import Counter
import hashlib
import json
from itertools import batched
from pathlib import Path
from types import SimpleNamespace
import time

from text2filter import proposals_v3, read_rows, save_jsonl
from avito_text2filter import Catalog
from avito_text2filter.n5 import HIDDEN_TYPES, add_hidden, hidden_metrics, paired_bootstrap, proposals_v5
from avito_text2filter.n5_hidden import hidden_runner, train_hidden
from avito_text2filter.student import student_runner, train
from avito_text2filter.study import assemble, evaluate, family_key, filter_key


THRESHOLDS = (0.50, 0.90, 0.95, 0.98, 0.99, 0.995, 0.999)
HIDDEN_THRESHOLDS = (0.50, 0.65, 0.80, 0.95)
V3_THRESHOLD = 0.995


def json_save(path, value):
    with path.open("x", encoding="utf-8") as file:
        json.dump(value, file, ensure_ascii=False, indent=2, allow_nan=False)
        file.write("\n")


def checksum(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def predict(rows, infer):
    output = []
    for row in rows:
        start = time.perf_counter()
        result = infer(row["query"])
        output.append({"id": row["id"], "query": row["query"], **result,
                       "latency_ms": (time.perf_counter() - start) * 1000})
    return output


def candidate_coverage(rows, catalog, propose):
    correct = supplied = 0
    by_attribute = {}
    for row in rows:
        expected = {filter_key(f) for f in row["filters"]}
        options = {filter_key(f) for f in propose(catalog, row["query"])[1]}
        correct += len(expected)
        supplied += len(expected & options)
        for key in expected:
            counts = by_attribute.setdefault(key[0], {"gold": 0, "supplied": 0})
            counts["gold"] += 1
            counts["supplied"] += key in options
    return {"gold": correct, "supplied": supplied, "recall": supplied / correct if correct else None,
            "by_attribute": by_attribute}


def dev_objective(summary, reference):
    names = ("filter_precision", "filter_recall", "exact_filters")
    precision, recall, exact = ((summary[name] or 0) - (reference[name] or 0) for name in names)
    admissible = precision >= -0.01 and exact >= -0.01
    return admissible, recall if admissible else min(precision + 0.01, exact + 0.01), exact, precision


def validate_audit(audit, cached, discovery, archive):
    source = {r["id"]: r for r in cached}
    pool = {r["id"]: r["query"] for r in discovery}
    families = {family_key(r["query"]) for r in audit}
    if not audit or len(families) != len(audit) or len(source) != len(cached):
        raise ValueError("Audit and mining inputs require unique families")
    for row in audit:
        if row.get("status") != "audited_pairs" or pool.get(row["id"]) != row["query"]:
            raise ValueError("Unexpected audited query")
        mined = source[row["id"]]
        if mined.get("status") != "qwen_candidate" or mined["query"] != row["query"]:
            raise ValueError("Audit must correspond to a valid teacher response")
        accepted = {filter_key(f) for f in mined["filters"]}
        options = {filter_key(f) for f in proposals_v5(archive, row["query"])[1]}
        positives = {filter_key(f) for f in row["filters"]}
        negatives = {filter_key(f) for f in row["verified_rejections"]}
        if not positives <= (accepted & options) or not negatives <= (options - accepted):
            raise ValueError("Audited pairs must verify actual stable teacher decisions")
        for span in row["unresolved"]:
            start, end = span["start"], span["end"]
            if (span.get("reason") != "hidden" or span.get("type") not in HIDDEN_TYPES
                    or not 0 <= start < end <= len(row["query"]) or row["query"][start:end] != span["evidence"]):
                raise ValueError("Audited hidden labels require exact source evidence and a supported type")
    return [r for r in audit if r.get("hidden_complete") is True]


def order_by_key(rows):
    return sorted(rows, key=lambda row: row["id"])


def add_span_predictions(rows, spans, threshold):
    return [add_hidden(r, r["query"], spans(r["query"], threshold)) for r in rows]


def active_models(catalog, args):
    return {
        "v3": (proposals_v3, args.v3),
        "v5_frozen": (proposals_v5, args.v3),
        "v5_control": (proposals_v5, args.control),
        "v5_qwen": (proposals_v5, args.augmented),
    }


def verified_bio_rows(args, catalog):
    return validate_audit(read_rows(args.audit), read_rows(args.cache),
                          read_rows(args.run / "discovery_blind.jsonl"), catalog)


def audit(args, catalog, _manifest):
    bio_rows = verified_bio_rows(args, catalog)
    audited = read_rows(args.audit)
    print(json.dumps({"audited": len(audited),
                      "positive_pairs": sum(len(r["filters"]) for r in audited),
                      "negative_pairs": sum(len(r["verified_rejections"]) for r in audited),
                      "hidden_labeled": len(bio_rows),
                      "hidden_positive": sum(bool(r["unresolved"]) for r in bio_rows)}))


def train_augmented(args, catalog, manifest):
    verified_bio_rows(args, catalog)
    holdout = {record["family_key"] for record in manifest if record["split"] != "discovery"}
    audit_rows = read_rows(args.audit)
    if any(family_key(row["query"]) in holdout for row in audit_rows):
        raise ValueError("An audited query crossed the frozen development or test split")
    if args.reference is None or args.student_manifest is None:
        raise ValueError("Augmented training requires the original training references and manifest")
    summary = train(catalog, proposals_v5, SimpleNamespace(
        manifest=args.student_manifest, train=args.reference, pseudo=args.audit, base=args.base,
        out=args.augmented, steps=300, linker="v5",
    ), read_rows)
    json_save(args.run / "v5_qwen_training.json", summary)
    print(json.dumps(summary), flush=True)


def select(args, catalog, manifest):
    gold = order_by_key(read_rows(args.run / "dev_labels.jsonl"))
    dev = [{**r, "split": "test"} for r in manifest if r["split"] == "dev"]
    models = active_models(catalog, args)
    selections = {}
    dev_summary = {}
    for method, (propose, path) in models.items():
        infer = student_runner(catalog, path, propose, assemble, V3_THRESHOLD, allow_linked=True)
        grid = (V3_THRESHOLD,) if method in {"v3", "v5_frozen"} else THRESHOLDS
        scores = {value: evaluate(gold, predict(gold, lambda q: infer(q, at=value)), dev)
                  for value in grid}
        if method == "v3":
            reference = scores[V3_THRESHOLD]["families"]
        chosen = max(grid, key=lambda value: (dev_objective(scores[value]["families"], reference), value))
        selections[method] = chosen
        dev_summary[method] = scores
        print(f"{method}: DEV threshold {chosen}", flush=True)

    bio_rows = verified_bio_rows(args, catalog)
    if args.hidden.exists():
        bio_summary = json.loads((args.run / "hidden_training.json").read_text())
    else:
        bio_summary = train_hidden(bio_rows, args.base, args.hidden)
        json_save(args.run / "hidden_training.json", bio_summary)
    spans = hidden_runner(args.hidden)
    empty = [{"id": row["id"], "query": row["query"], "filters": [], "unresolved": []} for row in gold]
    hidden_grid = {value: hidden_metrics(gold, add_span_predictions(empty, spans, value))["all"]
                   for value in HIDDEN_THRESHOLDS}
    hidden_threshold = max(HIDDEN_THRESHOLDS, key=lambda value: (hidden_grid[value]["f1"] or 0.0, value))
    signatures = {name: checksum(path / "model.safetensors") for name, (_, path) in models.items()}
    signatures["hidden"] = checksum(args.hidden / "model.safetensors")
    json_save(args.run / "frozen.json", {
        "thresholds": selections, "hidden_threshold": hidden_threshold, "dev_metrics": dev_summary,
        "hidden_dev": hidden_grid, "hidden_training": bio_summary, "model_sha256": signatures,
        "manifest_sha256": checksum(args.run / "manifest.jsonl"), "audit_sha256": checksum(args.audit),
    })


def exact_cases(gold, predicted):
    return [int({filter_key(f) for f in expected["filters"]} ==
                {filter_key(f) for f in observed["filters"]})
            for expected, observed in zip(gold, predicted, strict=True)]


def study_counts(gold, predictions):
    exact = {method: exact_cases(gold, rows) for method, rows in predictions.items()}
    improvements = Counter(current - baseline for current, baseline in zip(
        exact["v5_qwen"], exact["v3"], strict=True))
    return {"raw_exact": {method: sum(flags) for method, flags in exact.items()},
            "v5_qwen_vs_v3": {"wins": improvements[1], "ties": improvements[0], "losses": improvements[-1]}}

def score(args, catalog, manifest):
    frozen = json.loads((args.run / "frozen.json").read_text())
    test = order_by_key(read_rows(args.run / "test_labels.jsonl"))
    models = active_models(catalog, args)
    if (checksum(args.run / "manifest.jsonl") != frozen["manifest_sha256"] or any(
        checksum(path / "model.safetensors") != frozen["model_sha256"][name]
        for name, (_, path) in models.items()
    ) or checksum(args.hidden / "model.safetensors") != frozen["model_sha256"]["hidden"]):
        raise ValueError("N5 experiment no longer matches the frozen inputs or checkpoints")
    spans = hidden_runner(args.hidden)
    predictions = {}
    for name, (propose, path) in models.items():
        infer = student_runner(catalog, path, propose, assemble, frozen["thresholds"][name], allow_linked=True)
        predictions[name] = predict(test, infer)
        if name in {"v5_qwen", "v5_control"}:
            predictions[name + "_fixed"] = predict(test, lambda q: infer(q, at=V3_THRESHOLD))
    predictions["v5_qwen_hidden"] = add_span_predictions(
        predictions["v5_qwen"], spans, frozen["hidden_threshold"])
    metrics = {name: evaluate(test, rows, manifest) for name, rows in predictions.items()}
    comparisons = {}
    for candidate, control in (("v5_frozen", "v3"), ("v5_control", "v5_frozen"),
                               ("v5_qwen", "v3"), ("v5_qwen", "v5_control"),
                               ("v5_qwen_fixed", "v5_control_fixed")):
        comparisons[f"{candidate}_vs_{control}"] = paired_bootstrap(
            test, predictions[control], predictions[candidate], manifest)
    outcomes = comparisons["v5_qwen_vs_v3"]["families"]
    gates = {label: row["ci95"] and (row["ci95"][0] > 0 if label == "filter_recall"
                                    else row["ci95"][0] >= -0.01)
             for label, row in outcomes.items()}
    for name, rows in predictions.items():
        save_jsonl(args.run / f"pred_{name}.jsonl", rows)
    json_save(args.run / "metrics.json", {
        "study": "N5 disjoint frequency-stratified query families; offline Astra annotations",
        "metrics": metrics, "thresholds": frozen["thresholds"], "hidden_threshold": frozen["hidden_threshold"],
        **study_counts(test, predictions),
        "hidden": hidden_metrics(test, predictions["v5_qwen_hidden"]), "comparisons": comparisons,
        "candidate_coverage": {name: candidate_coverage(test, catalog, propose) for name, propose in
                               (("v3", proposals_v3), ("v5", proposals_v5))},
        "promotion_gate": gates, "promoted": all(gates.values()),
        "dev": {"families": len([r for r in manifest if r["split"] == "dev"])},
        "model_sha256": frozen["model_sha256"],
        "audited_rows": len(read_rows(args.audit)),
        "bio_training": frozen["hidden_training"],
    })
    examples = []
    for query in ("Toyota Highlander не старше 2018 года, один владелец, без ДТП",
                  "Ford Mondeo, 110 тыс пробег, автомат", "фары для Ford, не битые"):
        outcomes = {}
        for name in ("v3", "v5_qwen"):
            propose, path = models[name]
            infer = student_runner(catalog, path, propose, assemble,
                                   frozen["thresholds"][name], allow_linked=True)
            out = infer(query)
            outcomes[name] = add_hidden(out, query, spans(query, frozen["hidden_threshold"])) if name == "v5_qwen" else out
        examples.append({"query": query, "outputs": outcomes})
    json_save(args.run / "demo_examples.json", examples)


def population(args, catalog, _manifest):
    from audit_text2filter_population import read_frequencies

    frozen = json.loads((args.run / "frozen.json").read_text())
    model = args.augmented
    for name, path in (("v5_qwen", model), ("hidden", args.hidden)):
        if checksum(path / "model.safetensors") != frozen["model_sha256"][name]:
            raise ValueError(f"{name} checkpoint is not frozen")
    predict_filters = student_runner(catalog, model, proposals_v5, assemble,
                                     frozen["thresholds"]["v5_qwen"], allow_linked=True)
    predict_spans = hidden_runner(args.hidden)
    counts = read_frequencies(args.archive)
    totals = {"texts": Counter(), "search_events": Counter()}
    hidden_types = {"texts": Counter(), "search_events": Counter()}
    processed = 0
    for part in batched(counts.items(), 48):
        queries, frequency = zip(*part, strict=True)
        filters = predict_filters.batch(queries)
        spans = predict_spans.batch(queries, frozen["hidden_threshold"])
        for query, count, applied, found in zip(queries, frequency, filters, spans, strict=True):
            output = add_hidden(applied, query, found)
            kinds = {row["type"] for row in output["unresolved"] if row["reason"] == "hidden"}
            for scope, weight in (("texts", 1), ("search_events", count)):
                totals[scope].update({"inputs": weight, "filters": weight * bool(output["filters"]),
                                      "hidden": weight * bool(kinds)})
                hidden_types[scope].update({kind: weight for kind in kinds})
        processed += len(part)
        if processed % 5000 < len(part):
            print(f"{processed}/{len(counts)} population texts", flush=True)
    json_save(args.run / "population.json", {
        "scope": "Output behavior across the search export; no reference filters", "totals": totals,
        "hidden_types": hidden_types, "archive_sha256": checksum(args.archive),
    })

def mining_summary(args, _catalog, manifest):
    mined = read_rows(args.cache)
    if len(mined) != len({row["id"] for row in mined}):
        raise ValueError("Mining cache includes duplicate query IDs")
    expected = {row["id"] for row in manifest if row["split"] == "discovery"}
    if {row["id"] for row in mined} != expected:
        raise ValueError("The mining summary requires all 400 frozen discovery rows")
    status = Counter(row["status"] for row in mined)
    hidden = Counter(span["type"] for row in mined if row["status"] == "qwen_candidate"
                     for span in row["unresolved"] if span["reason"] == "hidden")
    frequency = Counter()
    cited = set()
    for row in mined:
        if row["status"] != "qwen_candidate":
            continue
        for span in row["unresolved"]:
            if span["reason"] == "hidden":
                cited.add((span["type"], span["evidence"].casefold()))
    for kind, _ in cited:
        frequency[kind] += 1
    json_save(args.run / "mining_summary.json", {
        "scope": "Development-only Qwen proposals; discovered inputs are not a population sample",
        "queries": len(mined), "responses": status, "proposed_hidden_spans": hidden,
        "distinct_evidence_phrases": frequency, "inference_seconds": sum(row["time_s"] for row in mined),
        "prompt_revisions": sorted({row["prompt_revision"] for row in mined}),
        "model_revisions": sorted({row["model_revision"] for row in mined}),
        "batch_sizes": sorted({row.get("generation_batch_size", 1) for row in mined}),
    })

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("audit", "train", "select", "score", "population", "mining-summary"))
    for name in ("archive", "run", "v3", "control", "augmented", "hidden", "base", "audit", "cache"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--student-manifest", type=Path)
    args = parser.parse_args()
    catalog = Catalog.from_zip(args.archive)
    manifest = read_rows(args.run / "manifest.jsonl")
    {"audit": audit, "train": train_augmented, "select": select,
     "score": score, "population": population, "mining-summary": mining_summary}[args.stage](args, catalog, manifest)


if __name__ == "__main__":
    main()
