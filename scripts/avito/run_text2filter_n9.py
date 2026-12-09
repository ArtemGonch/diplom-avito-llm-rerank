#!/usr/bin/env python3
"""Develop and reproduce the Text2Filter N9 paired experiment."""
import argparse
from collections import Counter, defaultdict
import fcntl
from hashlib import sha256
import json
from pathlib import Path
import random
from statistics import median, quantiles
from time import perf_counter

from run_text2filter_n7 import ROOT, fingerprint, old_families, write_json
from run_text2filter_n8 import HISTORICAL
from text2filter_n8_experiment import V3, V3_THRESHOLD, setup
from audit_text2filter_population import read_frequencies
from avito_text2filter.n8 import close_families
from avito_text2filter.student import student_runner
from avito_text2filter.study import assemble, evaluate, filter_key
from text2filter import read_rows
from text2filter_n6_reference import atomic_rows
from text2filter_n7_audit import reconcile_n7
from run_text2filter_n6 import batch_predictions

SEED = 26120991
ARMS = ("control", "rules", "gate", "aliases")
GRID = (.5, .7, .8, .9, .95, .99)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def manifest_for(rows):
    return [{**row, "split": "test", "study": {"stratum": "train", "family_count": 1,
                                             "probability": 1.}} for row in rows]


def historical(args):
    n6, n7, n8 = (args.run.parent / f"text2filter_n{i}" for i in (6, 7, 8))
    train = [row for folder, name in ((n6, "train_reference"), (n6, "dev_labels"),
             (n6, "sealed/test_labels"), (n7, "dev_labels"), (n7, "sealed/test_labels"))
             for row in read_rows(folder / f"{name}.jsonl")]
    extra = {}
    for directory in sorted(args.run.glob("train_[0-9][0-9][0-9]")):
        audit = directory / "annotation.json"
        if not audit.exists() or not read_json(audit)["complete"]:
            raise ValueError(f"{directory.name} has an unresolved annotation packet")
        path = directory / "train_labels.jsonl"
        if read_json(audit)["labels_sha256"] != fingerprint(path):
            raise ValueError(f"{directory.name} labels differ from the reconciled artifact")
        for label in read_rows(path):
            if label["query"] in extra:
                raise ValueError("Duplicate query in the new training annotations")
            extra[label["query"]] = label
    train.extend(extra.values())
    calibr = read_rows(n8 / "dev_labels.jsonl")
    selection = read_rows(n8 / "sealed/test_labels.jsonl")
    counts = read_frequencies(args.archive)
    groups = close_families(set(counts) | {row["query"] for row in train + calibr + selection})
    # Preserve the N8 probability sample and reserve its families first.
    select_groups = {groups[row["query"]] for row in selection}
    calibr = [r for r in calibr if groups[r["query"]] not in select_groups]
    used = select_groups | {groups[row["query"]] for row in calibr}
    fit = {}
    for row in train:
        family = groups[row["query"]]
        if family and family not in used and row["status"] == "reviewed":
            # Prefer the last adjudicated record where available.
            fit[family] = row
    return list(fit.values()), calibr, selection, groups


def make_baseline_runners(args):
    catalog, _, linkers = setup(args)
    left = student_runner(catalog, V3, linkers["v3"], assemble, allow_linked=True)
    right = student_runner(catalog, V3, linkers["exact_guarded"], assemble, allow_linked=True)
    return catalog, linkers["exact_guarded"], left, right


def baseline_scores(args, rows, *, prior=None, runners=None):
    if prior:
        directory, prefix = prior
        arms = ("v3", "n8_exact_guarded")
        found = [{r["id"]: r for r in read_rows(directory / f"{prefix}_pred_{arm}.jsonl")}
                 for arm in arms]
        proposals = {r["id"]: r["candidates"] for r in read_rows(
            directory / f"{prefix}_candidates_n8_exact_guarded.jsonl")}
        return [found[0][r["id"]] for r in rows], [found[1][r["id"]] for r in rows], proposals
    catalog, propose, left, right = runners or make_baseline_runners(args)
    return (batch_predictions(left, rows, V3_THRESHOLD), batch_predictions(right, rows, V3_THRESHOLD),
            {r["id"]: propose(catalog, r["query"])[1] for r in rows})


def alias_scores(args, rows, aliases, right, proposals):
    from avito_text2filter.n9 import exact_alias_proposals
    if not aliases:
        return right, proposals
    catalog, index, linkers = setup(args)
    alias_options = {}
    touched = []
    for row, pred in zip(rows, right, strict=True):
        query, uid = row["query"], row["id"]
        baseline, options = linkers["exact_guarded"](catalog, query)
        expanded = exact_alias_proposals(query, baseline, options, index, aliases)
        if expanded != options:
            alias_options[query] = baseline, expanded
            touched.append(row)
    if not touched:
        return right, proposals
    infer = student_runner(catalog, V3, lambda _, q: alias_options[q], assemble, allow_linked=True)
    changed = {r["id"]: r for r in batch_predictions(infer, touched, V3_THRESHOLD)}
    return ([changed.get(r["id"], r) for r in right],
            proposals | {r["id"]: alias_options[r["query"]][1] for r in touched})


def measure_runtime(args, rows, aliases, params):
    from avito_text2filter.n9 import exact_alias_proposals

    catalog, index, linkers = setup(args)
    _, propose, base, n8 = make_baseline_runners(args)

    def augmented_proposal(cat, query):
        baseline, options = propose(cat, query)
        return baseline, exact_alias_proposals(query, baseline, options, index, aliases)

    proposed = augmented_proposal if aliases else propose
    candidate = (student_runner(catalog, V3, proposed, assemble, allow_linked=True) if aliases else n8)

    def n9(query):
        left = {"query": query, **base(query, at=V3_THRESHOLD)}
        right = {"query": query, **candidate(query, at=V3_THRESHOLD)}
        predict(params, left, right, proposed(catalog, query)[1], catalog, aliases=aliases)

    sample = [r["query"] for r in rows[:100]]
    methods = {"v3": lambda query: base(query, at=V3_THRESHOLD),
               "n8": lambda query: n8(query, at=V3_THRESHOLD), params[0]: n9}
    for model in methods.values():
        model(sample[0])
    timings = defaultdict(list)
    for query in sample:
        for name, predict_one in methods.items():
            begin = perf_counter()
            predict_one(query)
            timings[name].append((perf_counter() - begin) * 1000)
    return {name: {"median": median(values), "p95": quantiles(values, n=20, method="inclusive")[-1],
                   "queries": len(values)} for name, values in timings.items()}


def pick_threshold(scores, baseline):
    def rank(threshold):
        row = scores[threshold]
        violations = sum((row["filter_precision"] < baseline["filter_precision"],
                          row["exact_filters"] < baseline["exact_filters"] - .01,
                          row["false_apply_on_empty"] > baseline["false_apply_on_empty"] + .01))
        return (-violations, row["filter_recall"], row["filter_precision"], threshold)
    return max(scores, key=rank)


def pick_arm(scores):
    baseline, n8 = scores["v3"], scores["n8"]
    eligible = [name for name in ARMS[1:] if name in scores
                and scores[name]["filter_recall"] > baseline["filter_recall"]
                and scores[name]["filter_precision"] >= max(baseline["filter_precision"], n8["filter_precision"])
                and scores[name]["exact_filters"] >= baseline["exact_filters"] - .01
                and scores[name]["false_apply_on_empty"] <= baseline["false_apply_on_empty"] + .01]
    return max(eligible, key=lambda a: (scores[a]["filter_recall"], scores[a]["filter_precision"],
                                        -ARMS.index(a)), default="v3")


def compare_dev(manifest, gold, predictions):
    clean = [r for r in gold if r.get("intent") != "parts"]
    ids = {r["id"] for r in clean}
    return evaluate(clean, [r for r in predictions if r["id"] in ids],
                    [{**r, "split": "test"} for r in manifest if r["id"] in ids])


def training_pairs(rows, left, right, proposals, catalog, aliases=None):
    from avito_text2filter.n9 import training_examples
    examples = []
    counts = Counter({0: 0, 1: 0})
    for gold, a, b in zip(rows, left, right, strict=True):
        batch = training_examples(a, b, gold, catalog, proposals=proposals[b["id"]], aliases=aliases)
        for label in {label for _, label in batch}:
            counts[label] += 1
        examples.extend(batch)
    return examples, counts


def train_gate(args, fit, groups, catalog, index):
    from avito_text2filter.n9 import collect_aliases, fit_gate
    left, right, proposals = baseline_scores(args, fit)
    examples, counts = training_pairs(fit, left, right, proposals, catalog)
    result = {"fit_families": len(fit), "gate_support": dict(counts)}
    if min(counts.values()) < 50:
        return result, None, None, {}
    alias_map = collect_aliases(fit, index, groups)
    fold = [int(sha256(groups[r["query"]].encode()).hexdigest(), 16) % 3 for r in fit]
    out_of_fold = []
    alias_counts = Counter()
    for i in range(3):
        build = [r for r, group in zip(fit, fold, strict=True) if group != i]
        aliases = collect_aliases(build, index, groups)
        targets = [j for j, group in enumerate(fold) if group == i]
        batch = [fit[j] for j in targets]
        expanded, available = alias_scores(args, batch, aliases, [right[j] for j in targets], proposals)
        examples_c, support = training_pairs(batch, [left[j] for j in targets], expanded, available, catalog, aliases)
        out_of_fold.extend(examples_c)
        alias_counts.update(support)
    result.update(alias_count=len(alias_map), alias_gate_support=dict(alias_counts))
    return (result, fit_gate(examples),
            fit_gate(out_of_fold) if min(alias_counts.values()) >= 50 else None, alias_map)


def predict(params, a, b, options, catalog, *, aliases=None):
    from avito_text2filter.n9 import augment
    variant, gate, threshold = params
    return augment(a, b, catalog, rules=variant != "control", gate=gate,
                   threshold=threshold, proposals=options, aliases=aliases)


def score_arms(args, manifest, gold, left, right, proposals, catalog, alias_map, variants):
    all_scores = {"v3": compare_dev(manifest, gold, left), "n8": compare_dev(manifest, gold, right)}
    predictions = {"v3": left, "n8": right}
    traces = defaultdict(dict)
    grid_scores = {}
    by_arm = {}
    expanded = alias_scores(args, gold, alias_map, right, proposals) if "aliases" in variants else None
    for name, (gate, thresholds) in variants.items():
        scored, outputs = {}, {}
        candidates, options = expanded if name == "aliases" else (right, proposals)
        by_arm[name] = options
        for threshold in thresholds:
            results = [predict((name, gate, threshold), a, b, options[b["id"]], catalog,
                               aliases=alias_map if name == "aliases" else None)
                       for a, b in zip(left, candidates, strict=True)]
            pred, logs = map(list, zip(*results, strict=True))
            scored[threshold] = compare_dev(manifest, gold, pred)
            outputs[threshold] = (pred, {r["id"]: log for r, log in zip(pred, logs, strict=True)})
        chosen = pick_threshold({k: v["families"] for k, v in scored.items()}, all_scores["v3"]["families"])
        all_scores[name] = scored[chosen]
        predictions[name], traces[name] = outputs[chosen]
        variants[name] = gate, (chosen,)
        grid_scores[name] = scored
    return all_scores, predictions, traces, grid_scores, by_arm


def develop(args):
    fit, calibr, selection, groups = historical(args)
    catalog, index, _ = setup(args)
    training, gate, alias_gate, alias_map = train_gate(args, fit, groups, catalog, index)
    print(json.dumps(training), flush=True)
    audit = [read_json(p) for p in args.run.glob("train_*/annotation.json")]
    training["additional_annotation"] = {key: sum(batch[key] for batch in audit)
                                         for key in ("primary", "overlap", "disagreed")}
    if min(training["gate_support"].values()) < 50 and training["additional_annotation"]["primary"] < 400:
        write_json(args.run / "training_status.json", training)
        print("Additional training labels required; use prepare-train then reconcile-train.", flush=True)
        return
    variants = {name: (None, (.5,)) for name in ("control", "rules")}
    if gate is not None:
        variants["gate"] = gate, GRID
    if alias_gate is not None and alias_map:
        variants["aliases"] = alias_gate, GRID
    prior = args.run.parent / "text2filter_n8"
    out = {}
    grids = {}
    for split, gold, folder in (("calibration", calibr, prior), ("selection", selection, prior / "sealed")):
        prefix = "dev" if split == "calibration" else "test"
        ids = {r["id"] for r in gold}
        manifest = [r for r in read_rows(folder / f"{prefix}_manifest.jsonl") if r["id"] in ids]
        left, right, proposals = baseline_scores(args, gold, prior=(folder, prefix))
        out[split], preds, traces, grids[split], candidate_lists = score_arms(args, manifest, gold, left, right, proposals, catalog,
                                               alias_map, variants)
        if split == "selection":
            winner = pick_arm({k: v["families"] for k, v in out[split].items()})
            atomic_rows(args.run / "selection_manifest.jsonl", manifest)
            atomic_rows(args.run / "selection_gold.jsonl", gold)
            for name, data in preds.items():
                atomic_rows(args.run / f"selection_{name}.jsonl", data)
            write_json(args.run / "selection_traces.json", traces)
            example_arm = winner if winner != "v3" else "rules"
            atomic_rows(args.run / "selection_candidates.jsonl", (
                {"id": uid, "candidates": options} for uid, options in candidate_lists[example_arm].items()))
    training["rules_fallback"] = gate is None
    summary_arm = winner if winner != "v3" else "rules"
    fitted, threshold = variants[summary_arm]
    runtime = measure_runtime(args, selection, alias_map if summary_arm == "aliases" else {},
                              (summary_arm, fitted, threshold[0]))
    plan = {"selected": winner, "training": training, "calibration_grid": grids["calibration"],
            "runtime_ms": runtime, **out}
    write_json(args.run / "development.json", plan)
    artifact = {"selected": winner, "threshold": variants.get(winner, (None, (.5,)))[1][0],
                "gate": variants.get(winner, (None, ()))[0],
                "aliases": {term: [v.attr_id, v.value_id] for term, v in alias_map.items()}
                if winner == "aliases" else {}}
    write_json(args.run / "candidate.json", artifact)
    write_json(args.run / "development_sha256.json", development_hashes(args.run))
    print(json.dumps({"selected": winner, "selection": {k: v["families"] for k, v in out["selection"].items()}}),
          flush=True)


def development_hashes(run):
    files = [run / "development.json", run / "candidate.json", *sorted(run.glob("selection_*"))]
    for folder in sorted(run.glob("train_[0-9][0-9][0-9]")):
        files.extend(sorted(folder.glob("train_manifest.jsonl")))
        files.extend(sorted(folder.glob("annotation.json")))
        files.extend(sorted(folder.glob("train_labels.jsonl")))
    return {str(p.relative_to(run)): fingerprint(p) for p in files}


def exclusions(args, *, test=False):
    reports = args.run.parent
    seen = old_families(reports)
    names = (*HISTORICAL, "text2filter_n8/dev_manifest.jsonl",
             "text2filter_n8/sealed/test_manifest.jsonl", "text2filter_n8/teacher_audit_pool.jsonl")
    if test:
        names += ("text2filter_n8/train_pool.jsonl",)
    for name in names:
        for row in read_rows(reports / name):
            seen.update(row[key] for key in ("query", "family_key") if row.get(key))
    for directory in args.run.glob("train_[0-9][0-9][0-9]"):
        seen.update(r["query"] for r in read_rows(directory / "train_manifest.jsonl"))
    return seen


def assign_labels(directory, split, manifest):
    atomic_rows(directory / f"{split}_manifest.jsonl", manifest)
    rng = random.Random(SEED)
    midpoint = len(manifest) // 2
    batches = (manifest[:midpoint], manifest[midpoint:])
    for index, group in enumerate(("a", "b")):
        primary, other = batches[index], batches[1 - index]
        overlap = rng.sample(other, (len(other) + 4) // 5)
        for suffix, rows in (("", primary), ("_overlap", overlap)):
            atomic_rows(directory / f"{split}_{group}{suffix}_blind.jsonl",
                        ({"id": r["id"], "query": r["query"]} for r in rows))


def prepare_train(args):
    previous = sorted(args.run.glob("train_[0-9][0-9][0-9]"))
    if len(previous) + args.batches > 4:
        raise ValueError("The 400-family limit would be exceeded")
    from avito_text2filter.n9 import augment

    pool = read_rows(args.run.parent / "text2filter_n8/train_pool.jsonl")
    prior = exclusions(args)
    groups = close_families({r["query"] for r in pool} | prior)
    excluded = {groups[q] for q in prior}
    remaining = list({groups[row["query"]]: row for row in pool
                      if groups[row["query"]] not in excluded}.values())
    rng = random.Random(SEED + len(previous))
    rng.shuffle(remaining)
    quota = args.batches * 50
    random_rows, candidates = remaining[:quota], remaining[quota:]
    catalog, _, _ = setup(args)
    left, right, proposals = baseline_scores(args, candidates)
    conflicts = []
    for row, left_row, right_row in zip(candidates, left, right, strict=True):
        options = proposals[row["id"]]
        _, trace = augment(left_row, right_row, catalog, proposals=options)
        eligible = [event for event in trace if event["reason"] in {"accepted", "competing_addition"}]
        disagreement = len({filter_key(f) for f in left_row["filters"]} ^
                           {filter_key(f) for f in right_row["filters"]})
        if trace or disagreement:
            conflicts.append((len(eligible), disagreement, row))
    flagged = [r for _, _, r in sorted(conflicts, key=lambda x: (-x[0], -x[1]))[:quota]]
    if len(flagged) < quota:
        used = {r["id"] for r in flagged}
        flagged.extend([r for r in candidates if r["id"] not in used][:quota - len(flagged)])
    if len(flagged) != quota or len(random_rows) != quota:
        raise ValueError("Not enough separate training families")
    for offset in range(args.batches):
        start = offset * 50
        selected = random_rows[start:start+50] + flagged[start:start+50]
        rng.shuffle(selected)
        path = args.run / f"train_{(len(previous) + offset + 1) * 100:03}"
        path.mkdir(mode=0o700)
        assign_labels(path, "train", [{**r, "split": "train"} for r in selected])
        print(path, flush=True)


def reconcile_train(args):
    for directory in sorted(args.run.glob("train_[0-9][0-9][0-9]")):
        result = reconcile_n7(directory, args.archive, "train", directory=directory)
        if result["complete"]:
            result["labels_sha256"] = fingerprint(directory / "train_labels.jsonl")
        write_json(directory / "annotation.json", result)
        print(directory.name, result, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("develop", "prepare-train", "reconcile-train", "freeze",
                                          "reconcile-test", "report"))
    parser.add_argument("--archive", type=Path, default=ROOT / "data/text2filter/text_queries_filters.zip")
    parser.add_argument("--run", type=Path, default=ROOT / "reports/text2filter_n9")
    parser.add_argument("--batches", type=int, choices=range(1, 5), default=1)
    args = parser.parse_args()
    args.run.mkdir(parents=True, mode=0o700, exist_ok=True)
    with (args.run / ".stage.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.stage in ("develop", "prepare-train", "reconcile-train") and (args.run / "sealed").exists():
            raise ValueError("Training/development is locked once the test has been frozen")
        if args.stage in ("freeze", "reconcile-test", "report"):
            import text2filter_n9_closed
            getattr(text2filter_n9_closed, args.stage.replace("-", "_"))(args)
        else:
            globals()[args.stage.replace("-", "_")](args)


if __name__ == "__main__":
    main()
