#!/usr/bin/env python3
"""Develop three paired Text2Filter iterations and check the frozen chain."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path
from statistics import median, quantiles
from time import perf_counter

from run_text2filter_n9 import (
    ROOT, assign_labels, exclusions, fingerprint, historical, read_frequencies, read_json, read_rows, write_json,
)
from run_text2filter_n6 import batch_predictions
from run_text2filter_n5 import V3_THRESHOLD
from text2filter import proposals_v3
from text2filter_n6_reference import atomic_rows
from text2filter_n7_audit import reconcile_n7
from text2filter_n8_experiment import V3, setup

from avito_text2filter.iterations import (
    add_aliases, add_displacement, add_verified, difference_counts, identity_options, point_pass,
)
from avito_text2filter.n9 import collect_aliases, fit_gate, training_examples
from avito_text2filter.n9_eval import allocate_panel, compare, make_panel, sample_panel
from avito_text2filter.study import evaluate, filter_key

SEED = 261209104
STEPS = ("displacement", "aliases", "verifier")
SAMPLE_SIZE = 520


def indexed(rows):
    by_id = {r["id"]: r for r in rows}
    if len(by_id) != len(rows):
        raise ValueError("Duplicate iteration ID")
    return by_id


def ordered(root, file, rows):
    table = indexed(read_rows(root / file))
    return [table[r["id"]] for r in rows]


def base_runner(catalog):
    from avito_text2filter.student import student_runner
    from avito_text2filter.study import assemble

    return student_runner(catalog, V3, proposals_v3, assemble, allow_linked=True)


def fit_verifier(fit, catalog, propose):
    left = batch_predictions(base_runner(catalog), fit, V3_THRESHOLD)
    examples, support = [], Counter({0: 0, 1: 0})
    for gold, pred in zip(fit, left, strict=True):
        if gold.get("intent") == "parts":
            continue
        options = identity_options(pred, propose(catalog, pred["query"])[1], catalog)
        batch = training_examples(pred, {**pred, "filters": options}, gold, catalog, proposals=options)
        support.update({label for _, label in batch})
        examples.extend(batch)
    # A model with fewer than 20 distinct families in either class is a diagnostic only.
    gate = fit_gate(examples)
    return gate, {"families_by_label": {str(k): v for k, v in support.items()}, "examples": len(examples)}


def transform(step, baseline, options, catalog, index, config, aliases):
    if step == "displacement":
        return add_displacement(baseline)
    if step == "aliases":
        return add_aliases(baseline, catalog, index, aliases)
    if step == "verifier":
        return add_verified(baseline, options, catalog, config["gate"], config["threshold"])
    raise ValueError(f"Unknown iteration {step}")


def summarize(gold, manifest, predictions):
    clean = {r["id"] for r in gold if r["intent"] != "parts"}
    return evaluate([r for r in gold if r["id"] in clean], [r for r in predictions if r["id"] in clean],
                    [{**r, "split": "test"} for r in manifest if r["id"] in clean])


def develop(args):
    n8 = args.run.parent / "text2filter_n8"
    fit, dev, hist, groups = historical(argparse.Namespace(archive=args.archive, run=args.run.parent / "text2filter_n9"))
    catalog, index, linkers = setup(args)
    propose = linkers["exact_guarded"]
    aliases = collect_aliases(fit, index, groups)
    gate, support = fit_verifier(fit, catalog, propose)
    config = {"gate": gate, "threshold": .90,
              "aliases": {term: [v.attr_id, v.value_id] for term, v in aliases.items()}}
    tables = {}
    for name, gold, folder, prefix in (("dev", dev, n8, "dev"), ("history", hist, n8 / "sealed", "test")):
        manifest = ordered(folder, f"{prefix}_manifest.jsonl", gold)
        base = ordered(folder, f"{prefix}_pred_v3.jsonl", gold)
        options = [r["candidates"] for r in ordered(folder, f"{prefix}_candidates_n8_exact_guarded.jsonl", gold)]
        tables[name] = (gold, manifest, base, options)
        atomic_rows(args.run / f"{name}_v3.jsonl", base)
    chain, rounds = [], []
    parent = "v3"
    for step in STEPS:
        detail = {"step": step, "parent": parent}
        for name, (gold, manifest, base, options) in tables.items():
            current = [transform(step, p, opts, catalog, index, config, aliases)
                       for p, opts in zip(base, options, strict=True)]
            detail[name] = {"before": summarize(gold, manifest, base), "after": summarize(gold, manifest, current),
                            "changes": difference_counts(gold, base, current)}
            atomic_rows(args.run / f"{name}_{step}.jsonl", current)
        main = detail["history"]
        detail["passed_history"] = point_pass(main["before"]["families"], main["after"]["families"])
        if step == "verifier":
            detail["enough_training_support"] = min(support["families_by_label"].values()) >= 20
            detail["passed_history"] &= detail["enough_training_support"]
        if detail["passed_history"]:
            chain.append(step)
            parent = step
            for name, (gold, manifest, _, options) in tables.items():
                tables[name] = (gold, manifest, ordered(args.run, f"{name}_{step}.jsonl", gold), options)
        rounds.append(detail)
        print(json.dumps({"step": step, "passed_history": detail["passed_history"],
                          "changes": main["changes"], "families": main["after"]["families"]}), flush=True)
    config["chain"] = chain
    write_json(args.run / "candidate.json", config)
    write_json(args.run / "development.json",
               {"archived_rounds": rounds, "historical_chain": chain, "training": {**support,
                "fit_families": len(fit), "alias_count": len(aliases)}})


def frozen_paths(args):
    code = [*sorted((ROOT / "src/avito_text2filter").glob("*.py")),
            *(ROOT / f"scripts/avito/{name}.py" for name in (
                "run_text2filter_iterations", "text2filter", "run_text2filter_n9", "run_text2filter_n6",
                "run_text2filter_n5", "run_text2filter_n7", "text2filter_n8_experiment",
                "text2filter_n7_audit", "text2filter_n6_reference",
            ))]
    return [*code, *sorted(p for p in V3.iterdir() if p.is_file()), args.archive,
            *(args.run / k for k in ("candidate.json", "development.json")),
            *sorted(p for p in args.run.glob("test_*") if
                    p.name.endswith("_blind.jsonl") or p.name.endswith("_prediction.jsonl")),
            args.run / "test_manifest.jsonl", args.run / "design.json", args.run / "frame.jsonl"]


def seal(args):
    return {os.path.relpath(path, args.run): fingerprint(path) for path in frozen_paths(args)
            if path.name != "test_arb_blind.jsonl"}


def freeze(args):
    if (args.run / "seal.json").exists():
        raise ValueError("Already frozen")
    config = read_json(args.run / "candidate.json")
    chain = config["chain"]
    if not chain:
        print("No archival candidate passed", flush=True)
        return
    n9 = args.run.parent / "text2filter_n9"
    excluded = exclusions(argparse.Namespace(run=n9), test=True)
    for path in sorted(n9.rglob("*manifest.jsonl")):
        excluded.update(r["query"] for r in read_rows(path) if r.get("query"))
    counts = read_frequencies(args.archive)
    panel = make_panel(counts, excluded, seed=SEED)
    catalog, index, linkers = setup(args)
    propose = linkers["exact_guarded"]
    aliases = {term: index.cards[tuple(key)] for term, key in config["aliases"].items()}
    infer = base_runner(catalog)
    parents = ("v3", *chain)
    outputs = {key: {} for key in parents}
    any_activity_change = dict.fromkeys(chain, False)
    timers = {step: [] for step in chain}
    change_pop = Counter()
    for start in range(0, len(panel), 512):
        rows = panel[start:start+512]
        base = batch_predictions(infer, rows, V3_THRESHOLD)
        for row, output in zip(rows, base, strict=True):
            uid = row["id"]
            outputs["v3"][uid] = output
            options = propose(catalog, row["query"])[1] if "verifier" in chain else ()
            changed = []
            for step in chain:
                tick = perf_counter()
                candidate = transform(step, output, options, catalog, index, config, aliases)
                timers[step].append(1000 * (perf_counter()-tick))
                before = {filter_key(f) for f in output["filters"]}
                after = {filter_key(f) for f in candidate["filters"]}
                if before != after:
                    change_pop[step] += 1
                    changed.append(step)
                any_activity_change[step] |= bool(before) != bool(after)
                outputs[step][uid] = candidate
                output = candidate
            frequency = row["study"]["stratum"]
            profile = "+".join(changed)
            row["study"]["stratum"] = f"{frequency}:{profile}:disagree" if changed else f"{frequency}:equal"
        if start % 4096 == 0:
            print(f"Fresh frame {start + len(rows)}/{len(panel)}", flush=True)
    if any(any_activity_change.values()):
        raise ValueError("An iteration changed which queries get filters in the full frame")
    atomic_rows(args.run / "frame.jsonl", (
        {"id": row["id"], "study": row["study"], "filters": {
            name: sorted((filter_key(f) for f in outputs[name][row["id"]]["filters"]), key=repr)
            for name in parents}}
        for row in panel))
    design = allocate_panel(panel, SAMPLE_SIZE, minimum=12)
    manifest = sample_panel(panel, design, seed=SEED + 1)
    for name in parents:
        atomic_rows(args.run / f"test_{name}_prediction.jsonl", (outputs[name][r["id"]] for r in manifest))
    assign_labels(args.run, "test", manifest)
    write_json(args.run / "design.json", {
        "strata": design, "families": len(panel), "events": sum(r["study"]["family_count"] for r in panel),
        "archive_events": sum(counts.values()), "sample": len(manifest), "seed": SEED,
        "changed_families": dict(change_pop), "activity_change": any_activity_change,
        "extra_latency_ms": {step: {"median": median(v), "p95": quantiles(v, n=20, method="inclusive")[-1]}
                             for step, v in timers.items()},
    })
    write_json(args.run / "seal.json", seal(args))
    print(f"Frozen {len(manifest)} families", flush=True)


def gold_hashes(run):
    paths = [*run.glob("test_*_labels.jsonl"), run / "test_labels.jsonl", run / "annotation.json",
             run / "test_arb_blind.jsonl"]
    return {path.name: fingerprint(path) for path in paths}


def assess(args):
    if read_json(args.run / "seal.json") != seal(args):
        raise ValueError("A frozen input changed")
    marker = args.run / "gold_seal.json"
    if marker.is_file() and read_json(marker) != gold_hashes(args.run):
        raise ValueError("Reconciled annotation changed")
    if marker.is_file():
        metadata = read_json(args.run / "annotation.json")
    else:
        metadata = reconcile_n7(args.run, args.archive, "test", directory=args.run)
        write_json(args.run / "annotation.json", metadata)
        if metadata["complete"]:
            write_json(marker, gold_hashes(args.run))
    if not metadata["complete"]:
        print(json.dumps(metadata), flush=True)
        return
    manifest = read_rows(args.run / "test_manifest.jsonl")
    gold = ordered(args.run, "test_labels.jsonl", manifest)
    design = read_json(args.run / "design.json")
    chain = read_json(args.run / "candidate.json")["chain"]
    parent, accepted, rounds = "v3", "v3", []
    can_accept = True
    for step in chain:
        left, right = (ordered(args.run, f"test_{key}_prediction.jsonl", manifest) for key in (parent, step))
        outcome = compare(gold, {"v3": left, "n8": left, "n9": right}, manifest, design["strata"])
        clean = outcome["clean"]
        deltas = clean["deltas_vs_v3"]["n9"]["families"]
        lower = {key: (val["ci95"] or [None])[0] for key, val in deltas.items()}
        before, after = (clean["models"][key]["families"] for key in ("v3", "n9"))
        stable_activity = not design["activity_change"][step]
        checks = {"point_metrics": point_pass(before, after),
                  "recall": lower["filter_recall"] is not None and lower["filter_recall"] > 0,
                  "precision": lower["filter_precision"] is not None and lower["filter_precision"] >= -.01,
                  "exact": lower["exact_filters"] is not None and lower["exact_filters"] >= -.01,
                  "false_empty": stable_activity}
        accepted_here = can_accept and all(checks.values())
        if accepted_here:
            accepted = step
        rounds.append({"step": step, "parent": parent, "eligible": can_accept, "accepted": accepted_here,
                       "checks": checks, "clean": clean["models"], "original": outcome["original"]["models"],
                       "deltas": deltas, "changes": difference_counts(gold, left, right),
                       "false_empty_structurally_equal": stable_activity})
        can_accept = accepted_here
        parent = step
    result = {**read_json(args.run / "development.json"), "fresh": {"design": design, "annotation": metadata,
              "rounds": rounds, "accepted": accepted}}
    write_json(args.run / "metrics.json", result)
    print(json.dumps({"accepted": accepted, "rounds": [r["checks"] for r in rounds]}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("develop", "freeze", "assess"))
    parser.add_argument("--archive", type=Path, default=ROOT / "data/text2filter/text_queries_filters.zip")
    parser.add_argument("--run", type=Path, default=ROOT / "reports/text2filter_iterations")
    args = parser.parse_args()
    args.run = args.run.resolve()
    args.archive = args.archive.resolve()
    args.run.mkdir(parents=True, exist_ok=True, mode=0o700)
    if args.stage == "develop" and (args.run / "seal.json").exists():
        raise ValueError("Use a new run directory after freezing")
    {"develop": develop, "freeze": freeze, "assess": assess}[args.stage](args)


if __name__ == "__main__":
    main()
