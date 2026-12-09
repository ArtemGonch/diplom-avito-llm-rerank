"""Weighted estimates and paired uncertainty for N7."""

from collections import Counter, defaultdict
import math
import random

from .study import evaluate, filter_key


METRICS = ("filter_precision", "filter_recall", "exact_filters", "false_apply_on_empty")


def ratio(a, b):
    return a / b if b else None


def pair_counts(expected, predicted):
    tp = len(expected & predicted)
    return tp, len(predicted), len(expected), expected == predicted, bool(predicted) and not expected, not expected


def estimates(counts):
    tp, predicted, expected, exact, false_apply, empty, n = counts
    return (ratio(tp, predicted), ratio(tp, expected), ratio(exact, n), ratio(false_apply, empty))


def paired(gold, control, candidate, manifest, *, draws=2000, metric_support=False):
    refs, left, right = [{r["id"]: {filter_key(f) for f in r["filters"]} for r in rows}
                         for rows in (gold, control, candidate)]
    group = defaultdict(list)
    for row in manifest:
        uid = row["id"]
        study = row["study"]
        group[study["stratum"]].append((pair_counts(refs[uid], left[uid]),
                                       pair_counts(refs[uid], right[uid]), study))
    rng = random.Random(261209)

    def difference(rows, traffic):
        totals = [[0.0] * 7 for _ in range(2)]
        for a, b, stats in rows:
            w = (stats["family_count"] if traffic else 1) / stats["probability"]
            for dest, vals in zip(totals, (a, b), strict=True):
                for i, val in enumerate((*vals, 1)):
                    dest[i] += val * w
        control, candidate = map(estimates, totals)
        return [None if a is None or b is None else b-a for a, b in zip(control, candidate, strict=True)]

    flat = [row for rows in group.values() for row in rows]
    output = {}
    for scope in ("families", "traffic"):
        traffic = scope == "traffic"
        points = difference(flat, traffic)
        samples = [[] for _ in points]
        for _ in range(draws):
            resampled = [row for rows in group.values() for row in rng.choices(rows, k=len(rows))]
            for records, value in zip(samples, difference(resampled, traffic), strict=True):
                if value is not None:
                    records.append(value)
        output[scope] = {}
        for i, (metric, point, values) in enumerate(zip(METRICS, points, samples, strict=True)):
            values.sort()
            if i == 3:
                denom = sum(a[5] for a, _, _ in flat)
                discordant = sum(a[4] != b[4] for a, b, _ in flat)
            elif metric_support and i == 0:
                denom = sum(bool(a[1] or b[1]) for a, b, _ in flat)
                discordant = sum(a[:2] != b[:2] for a, b, _ in flat)
            elif metric_support and i == 1:
                denom = sum(bool(a[2]) for a, _, _ in flat)
                discordant = sum(a[0] != b[0] for a, b, _ in flat)
            elif metric_support and i == 2:
                denom = len(flat)
                discordant = sum(a[3] != b[3] for a, b, _ in flat)
            else:
                denom = len(flat)
                discordant = sum(a[:4] != b[:4] for a, b, _ in flat)
            ci = None
            if len(values) >= math.ceil(draws * .95) and denom >= 30 and discordant >= (5 if i == 3 else 1):
                ci = [values[int((len(values)-1)*q)] for q in (.025, .975)]
            output[scope][metric] = {"delta": point, "ci95": ci, "support": denom,
                                     "discordant": discordant, "valid_replicates": len(values)}
    return output


def compare(gold, arms, manifest, *, draws=2000, metric_support=False):
    ids = {x["id"] for x in gold}
    if not ids:
        return {"support": 0, "models": {}}
    eligible = [{**x, "split": "test"} for x in manifest if x["id"] in ids]
    predictions = {name: [r for r in rows if r["id"] in ids] for name, rows in arms.items()}
    models = {name: evaluate(gold, rows, eligible) for name, rows in predictions.items()}
    diffs = {name: paired(gold, predictions["v3"], rows, eligible, draws=draws, metric_support=metric_support)
             for name, rows in predictions.items() if name != "v3"} if "v3" in arms else {}
    return {"support": len(ids), "models": models, "deltas_vs_v3": diffs}


def decision(deltas):
    checks = {}
    for metric, minimum, upper in (("filter_recall", 0, False),
                                   ("filter_precision", -.01, False),
                                   ("exact_filters", -.01, False),
                                   ("false_apply_on_empty", .01, True)):
        interval = deltas.get(metric, {}).get("ci95")
        checks[metric] = (None if interval is None else interval[1] <= minimum if upper else
                          interval[0] > minimum if metric == "filter_recall" else interval[0] >= minimum)
    return {"winner": "challenger" if all(checks.values()) else "v3", "checks": checks,
            "reason": "passed" if all(checks.values()) else
            "insufficient_support" if None in checks.values() else "gate_failed"}


def mask_audit(intent, mask, manifest):
    expected = {row["id"]: row for row in intent}
    indexed = {row["query"]: row for row in mask}
    totals = {"families": Counter(), "traffic": Counter()}
    errors = []
    for row in manifest:
        label = expected[row["id"]]
        automatic = indexed[label["query"]]
        actual, predicted = label["intent"] == "parts", automatic["exclude"]
        group = ("tp" if predicted else "fn") if actual else ("fp" if predicted else "tn")
        w = 1 / row["study"]["probability"]
        totals["families"][group] += w
        totals["traffic"][group] += w * row["study"]["family_count"]
        if actual != predicted:
            errors.append({"query": label["query"], "intent": label["intent"],
                           "automatic": automatic["intent"], "reason": automatic["reason"],
                           "reference_reason": label["intent_reason"], "kind": group})
    for values in totals.values():
        values["precision"] = ratio(values["tp"], values["tp"] + values["fp"])
        values["recall"] = ratio(values["tp"], values["tp"] + values["fn"])
        values["false_removal"] = ratio(values["fp"], values["fp"] + values["tn"])
    return {"support": len(intent), "totals": totals}, errors
