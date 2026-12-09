"""Run locked catalog retrieval and the matched, local Qwen listing pilot."""

from collections import Counter
import json
from pathlib import Path
from statistics import median, quantiles
from time import perf_counter

from run_text2filter_n5 import V3_THRESHOLD
from run_text2filter_n6 import batch_predictions
from text2filter import proposals_v3, read_rows
from text2filter_n6_reference import atomic_rows, index
from run_text2filter_n7 import ROOT, catalog_values, write_json, fingerprint
from avito_text2filter import Catalog
from avito_text2filter.n7 import classify_intent
from avito_text2filter.n7_eval import compare, decision
from avito_text2filter.n7_retrieval import (
    GEN, GenerationIndex, generation_cards, grounded_generation, unit_vectors,
)
from avito_text2filter.study import assemble, filter_key
from avito_text2filter.student import student_runner


MODELS = ROOT / "checkpoints"
V3 = MODELS / "text2filter_v3_verified_qwen_20261126"
E5 = MODELS / "multilingual-e5-small-614241f"
BX = ROOT / "data/bx_usedcars/notext_400k/item_snapshots.parquet"
VARIANTS = ("sparse_direct", "dense_direct", "hybrid_direct", "sparse_bert", "dense_bert", "hybrid_bert")
INPUTS = (V3 / "model.safetensors", E5 / "model.safetensors")
def build_index(args):
    import numpy as np

    run = args.run
    cards = generation_cards(catalog_values(args.archive), BX)
    vectors = unit_vectors(E5, [card["text"] for card in cards], "passage: ")
    write_json(run / "generation_cards.json", cards)
    with (run / "generation_vectors.npy").open("wb") as file:
        np.save(file, vectors, allow_pickle=False)
    write_json(run / "generation_index.json", {
        "catalog_values": len({card["value_id"] for card in cards}),
        "documents": len(cards), "with_observed_parent": len({card["value_id"] for card in cards if card["model"]}),
        "embeddings_revision": "614241f622f53c4eeff9890bdc4f31cfecc418b3",
        "weights_sha256": fingerprint(E5 / "model.safetensors"),
        "bx_sha256": fingerprint(BX),
    })


def provenance(args):
    import avito_text2filter.n7 as core

    module_paths = sorted(Path(core.__file__).parent.glob("*.py"))
    files = [Path(__file__), ROOT / "scripts/avito/run_text2filter_n7.py",
             ROOT / "scripts/avito/text2filter.py", args.archive,
             args.run / "parts_mask.jsonl", args.run / "dev_manifest.jsonl",
             args.run / "dev_labels.jsonl", args.run / "generation_cards.json",
             args.run / "generation_vectors.npy", args.run / "sealed/test_manifest.jsonl",
             args.run / "sealed/challenge_manifest.jsonl", *INPUTS, *module_paths,
             *sorted(V3.glob("*.json")), *sorted(E5.glob("*.json"))]
    return {str(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path): fingerprint(path)
            for path in files}


def measured(values):
    return {"median": median(values), "p95": quantiles(values, n=20, method="inclusive")[-1]}


def retrieval(args, gold, methods):
    import numpy as np

    cards = json.loads((args.run / "generation_cards.json").read_text())
    vectors = np.load(args.run / "generation_vectors.npy", allow_pickle=False)
    engine = GenerationIndex(cards, vectors)
    catalog = Catalog.from_zip(args.archive)
    start = perf_counter()
    embeddings = unit_vectors(E5, [row["query"] for row in gold], "query: ")
    embedding_ms = (perf_counter() - start) * 1000 / len(gold)
    ranks = {}
    timings = []
    for row, vector in zip(gold, embeddings, strict=True):
        ranks[row["query"]], timing = engine.ranks(row["query"], vector)
        timings.append(timing)
    v3 = student_runner(catalog, V3, proposals_v3, assemble, allow_linked=True)
    predictions = {"v3": batch_predictions(v3, gold, V3_THRESHOLD)}
    makes = {row["query"]: next((f["value_name"] for f in row["filters"] if f["attr_id"] == "110000"), None)
             for row in predictions["v3"]}
    options = {name: {query: grounded_generation(query, cards, ranking[name], makes[query])
                      for query, ranking in ranks.items()} for name in ("sparse", "dense", "hybrid")}
    for label in methods:
        if label == "v3":
            continue
        method, consumer = label.split("_")
        if consumer == "direct":
            predictions[label] = []
            for row in predictions["v3"]:
                candidates = options[method][row["query"]]
                if (len(candidates) != 1 or classify_intent(row["query"])[0] == "parts"
                        or any(f["attr_id"] == GEN for f in row["filters"])):
                    predictions[label].append(row)
                else:
                    choice = candidates[0]
                    rest = [item for item in row["unresolved"] if item["reason"] != "unrecognized"
                            or (item["start"], item["end"]) != (choice["start"], choice["end"])]
                    predictions[label].append({**row, "filters": [*row["filters"], choice], "unresolved": rest})
        else:
            def propose(cat, query):
                base, existing = proposals_v3(cat, query)
                extra = options[method].get(query, ())
                return base, [*existing, *extra] if classify_intent(query)[0] != "parts" else existing

            infer = student_runner(catalog, V3, propose, assemble, allow_linked=True)
            generated = batch_predictions(infer, gold, V3_THRESHOLD)
            predictions[label] = [
                {**base, "filters": [f for f in base["filters"] if f["attr_id"] != GEN] +
                 ([f for f in alternative["filters"] if f["attr_id"] == GEN] or
                  [f for f in base["filters"] if f["attr_id"] == GEN])}
                for base, alternative in zip(predictions["v3"], generated, strict=True)
            ]
    scores = {name: Counter() for name in ("sparse", "dense", "hybrid")}
    example = []
    ids = {card["value_id"] for card in cards}
    retained = {name: index_from_rows(rows) for name, rows in predictions.items()}
    for row in gold:
        query, uid = row["query"], row["id"]
        expected = {key[2] for f in row["filters"] if (key := filter_key(f))[0] == GEN}
        retrieved = {}
        for name, keys in ranks[query].items():
            guessed = [cards[i]["value_id"] for i in keys]
            retrieved[name] = [cards[i]["text"] for i in keys[:5]]
            results = scores[name]
            supported = expected & ids
            results.update(gold=len(expected), covered=len(supported), families=1)
            for value in supported:
                if value in guessed:
                    rank = guessed.index(value) + 1
                    results.update(r1=rank <= 1, r5=rank <= 5, r10=rank <= 10, rr=1/rank)
        example.append({"query": query, "intent": row["intent"], "gold": row["filters"],
                        "retrieval": retrieved, "prediction": {k: v[uid]["filters"] for k, v in retained.items()}})
    for results in scores.values():
        covered = results["covered"]
        for name, key in (("recall@1", "r1"), ("recall@5", "r5"), ("recall@10", "r10"), ("mrr", "rr")):
            results[name] = results[key]/covered if covered else None
    generation = {}
    for method, rows in retained.items():
        tp = fp = fn = hard_fp = hard_n = 0
        for row in gold:
            expected = {filter_key(f) for f in row["filters"] if f["attr_id"] == GEN}
            predicted = {filter_key(f) for f in rows[row["id"]]["filters"] if f["attr_id"] == GEN}
            tp += len(expected & predicted)
            fp += len(predicted - expected)
            fn += len(expected - predicted)
            hard_n += not expected
            hard_fp += bool(predicted) and not expected
        generation[method] = {"tp": tp, "fp": fp, "fn": fn, "negative_queries": hard_n,
                              "negative_with_generation": hard_fp}
    return predictions, {"retrieval": scores, "generation": generation, "query_embedding_avg_ms": embedding_ms,
                         "lookup_ms": {name: measured([row[name] for row in timings]) for name in timings[0]}}, example


def index_from_rows(rows):
    return {x["id"]: x for x in rows}


def calibrate(args):
    gold = list(index(args.run / "dev_labels.jsonl").values())
    manifest = list(index(args.run / "dev_manifest.jsonl").values())
    predictions, retrieval_metrics, _ = retrieval(args, gold, VARIANTS)
    clean = [row for row in gold if row["intent"] != "parts"]
    dev = compare(clean, predictions, manifest, draws=400)
    metrics = {k: v["families"] for k, v in dev["models"].items()}
    reference = metrics["v3"]
    eligible = [name for name in VARIANTS if
                (metrics[name]["filter_precision"] or 0) >= (reference["filter_precision"] or 0) - .01 and
                (metrics[name]["exact_filters"] or 0) >= (reference["exact_filters"] or 0) - .01]
    selected = max(eligible or VARIANTS, key=lambda method: (
        metrics[method]["filter_recall"] or 0, metrics[method]["filter_precision"] or 0,
        metrics[method]["exact_filters"] or 0, -VARIANTS.index(method)))
    historical = json.loads((args.run.parent / "text2filter_n6/metrics.json").read_text())
    comparisons = historical["comparisons"]["n6_frozen_vs_v3"]["families"]["filter_recall"]
    ci = comparisons["ci95"]
    ties = [method for method in eligible or VARIANTS if all(
        metrics[method][key] == metrics[selected][key] for key in ("filter_recall", "filter_precision", "exact_filters"))]
    write_json(args.run / "frozen.json", {
        "candidate": selected, "selection": "max development recall subject to precision/exact tolerances",
        "v3_threshold": V3_THRESHOLD, "dev": dev, "retrieval_dev": retrieval_metrics, "ties": ties,
        "precision_check": {"historic_n6_generation_gold": 3, "projected_n7_at_n6_rate": 320*3/560,
                            "historic_n6_recall_ci": ci,
                            "warning": "Little power to detect a generation-only effect on the probability sample."},
        "sha256": provenance(args),
    })


def evaluate_locked(args):
    run = args.run
    lock = json.loads((run / "frozen.json").read_text())
    if lock["sha256"] != provenance(args):
        raise ValueError("Frozen experiment inputs differ. Do not select again after opening test.")
    gold = list(index(run / "sealed/test_labels.jsonl").values())
    manifest = list(index(run / "sealed/test_manifest.jsonl").values())
    if {r["id"]: r["query"] for r in gold} != {r["id"]: r["query"] for r in manifest}:
        raise ValueError("Test reference differs from the frozen sample")
    clean = [row for row in gold if row["intent"] != "parts"]
    preds, diagnostic, examples = retrieval(args, gold, [lock["candidate"]])
    original, cleaned = compare(gold, preds, manifest), compare(clean, preds, manifest)
    delta = cleaned["deltas_vs_v3"][lock["candidate"]]["families"]
    write_json(run / "test_metrics.json", {
        "candidate": lock["candidate"], "decision": decision(delta), "original": original, "clean": cleaned,
        "retrieval_diagnostic": diagnostic, "intent": Counter(r["intent"] for r in gold),
    })
    atomic_rows(run / "sealed/test_examples.jsonl", examples)
    challenge = list(index(run / "sealed/challenge_labels.jsonl").values())
    manifest_challenge = index(run / "sealed/challenge_manifest.jsonl")
    if {r["id"]: r["query"] for r in challenge} != {uid: r["query"] for uid, r in manifest_challenge.items()}:
        raise ValueError("Challenge reference differs from the frozen sample")
    comparisons = retrieval(args, challenge, VARIANTS)
    write_json(run / "challenge_metrics.json", comparisons[1])
    atomic_rows(run / "sealed/challenge_examples.jsonl", comparisons[2])


