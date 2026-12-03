"""Frozen-pool BX reranking with structured history and optional Qwen supervision."""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from itertools import combinations
from statistics import median, quantiles


TOP_K = 5
SEED = "bx-notext-dec02-v1"
DISCOUNT = 0.8
IDCG_EPSILON = 1e-5
NUMERIC = ("price", "year", "mileage")
CATEGORICAL = ("brand", "model", "gearbox")


def stable_key(value, suffix=""):
    return hashlib.sha256(f"{SEED}:{suffix}:{value}".encode()).hexdigest()


def eligible_price(value, effective_at, loaded_at, cutoff):
    if (value is not None and math.isfinite(value) and value > 0
            and effective_at is not None and loaded_at is not None
            and effective_at <= cutoff and loaded_at <= cutoff):
        return value
    return None


def profile_facts(events):
    """Use at most one vote per listing, with latest observations first."""
    unique = {}
    for event in events:
        unique.setdefault(event["item"], event)
    facts = []
    for field in CATEGORICAL:
        counts = Counter(event[field] for event in unique.values() if event.get(field))
        ranked = sorted(counts, key=lambda value: (-counts[value], value))
        if ranked and counts[ranked[0]] >= 2 and (len(ranked) == 1 or counts[ranked[0]] > counts[ranked[1]]):
            facts.append({"field": field, "value": ranked[0], "support": counts[ranked[0]]})
    for field in NUMERIC:
        values = [event[field] for event in unique.values() if event.get(field) is not None]
        if len(values) >= 3:
            low, _, high = quantiles(values, n=4, method="inclusive")
            facts.append({"field": field, "value": [round(low), round(high)], "support": len(values)})
    return facts


def fact_match(candidate, facts):
    votes = []
    for fact in facts:
        field, value = fact["field"], fact["value"]
        actual = candidate.get(field)
        if actual is not None:
            votes.append(float(value[0] <= actual <= value[1]) if field in NUMERIC else float(actual == value))
    return sum(votes) / len(votes) if votes else 0.


def candidate_features(candidates, events, scope):
    """Baseline and history features. Retrospective snapshot features are opt-in."""
    import numpy as np

    scores = np.asarray([x["baseline"] for x in candidates])
    deviations = scores - scores.mean()
    normalized = deviations / max(scores.std(), 1.e-12)
    common = np.column_stack((normalized, deviations, -np.arange(len(scores), dtype=float)))
    if scope == "none":
        return common
    previous = {event["item"]: event for event in reversed(events)}
    rows = []
    for c in candidates:
        event = previous.get(c["item"])
        rows.append([float(event is not None), 1 / (1 + event["days"]) if event else 0.])
    if scope == "strict":
        strict_events = [{"item": e["item"], "price": e.get("strict_price")} for e in events]
        facts = profile_facts(strict_events)
        for r, c in zip(rows, candidates, strict=True):
            r.append(fact_match({"price": c.get("strict_price")}, facts))
    elif scope == "retrospective":
        facts = profile_facts(events)
        for r, c in zip(rows, candidates, strict=True):
            r.extend(fact_match(c, [f for f in facts if f["field"] == field])
                     for field in CATEGORICAL + NUMERIC)
    else:
        raise ValueError(f"Unknown feature scope {scope}")
    return np.column_stack((common, rows))


def parse_permutation(text, size):
    try:
        parsed = json.loads(text)
    except (ValueError, TypeError):
        return None
    if not isinstance(parsed, dict) or set(parsed) != {"order"}:
        return None
    order = parsed["order"]
    if (not isinstance(order, list) or any(type(value) is not int for value in order)
            or sorted(order) != list(range(1, size + 1))):
        return None
    return [value - 1 for value in order]


def teacher_pairs(order):
    return list(combinations(order, 2))


def rerank_top(scores, candidates):
    if scores is None:
        return list(range(candidates))
    size = min(candidates, TOP_K)
    if len(scores) != size or any(not math.isfinite(value) for value in scores):
        raise ValueError("Invalid leading scores")
    return sorted(range(size), key=lambda i: (-scores[i], i)) + list(range(size, candidates))


def norm_scores(scores):
    import numpy as np
    values = np.asarray(scores, dtype=float)
    return (values - values.mean()) / max(values.std(), 1.e-12)


def ndcg_delta(gains, top_order):
    """Score the entire list after masking, then compute the exact top-K delta."""
    if sorted(top_order) != list(range(min(TOP_K, len(gains)))):
        raise ValueError("Prediction must order exactly the first min(5, N) candidates")
    has_gain = [value is not None and math.isfinite(value) for value in gains]
    observed = [value for value, keep in zip(gains, has_gain, strict=True) if keep]
    if not observed or min(observed) == max(observed):
        return None, None, False, False
    weights = [DISCOUNT ** rank for rank in range(1, len(observed) + 1)]
    denom = math.fsum(y * w for y, w in zip(sorted(observed, reverse=True), weights)) + IDCG_EPSILON
    base = math.fsum(y * w for y, w in zip(observed, weights)) / denom
    original = [gains[i] for i in range(len(top_order)) if has_gain[i]]
    permuted = [gains[i] for i in top_order if has_gain[i]]
    delta = math.fsum((b - a) * w for a, b, w in zip(original, permuted, weights)) / denom
    return base, delta, True, original != permuted


def pairwise_design(features, target):
    """A positive target chooses the earlier candidate in each candidate pair."""
    import numpy as np

    for left, right in combinations(range(len(target)), 2):
        if target[left] != target[right] and math.isfinite(target[left]) and math.isfinite(target[right]):
            delta = features[left] - features[right]
            yield np.asarray(delta, dtype=float), int(target[left] > target[right])
