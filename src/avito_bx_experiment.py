"""Fit frozen top-five BX controls and apply cached, validated Qwen decisions."""

import numpy as np

from avito_bx_rerank import (
    candidate_features, fact_match, norm_scores, pairwise_design, profile_facts,
    rerank_top, teacher_pairs,
)

SCOPES = {"student_no_history": "none", "student_strict": "strict",
          "student_history": "retrospective", "student_qwen": "retrospective"}
BTC_SCOPES = {
    "student_btc_control": "btc_control",
    "student_btc_repeat": "btc_repeat",
    "student_btc_recency": "btc_recency",
}
QWEN_WEIGHTS = {"qwen_weight_05": .05, "qwen_weight_15": .15, "qwen_weight_30": .30,
                "student_qwen": .50}
FOLLOWUP_SCOPES = {**SCOPES, **BTC_SCOPES, **dict.fromkeys(QWEN_WEIGHTS, "retrospective")}


def row_events(row, scope):
    key = "btc_activity" if scope in BTC_SCOPES.values() else "events"
    return row.get(key) or []


def row_features(row, scope):
    events = row_events(row, scope)
    candidates = row["candidates"]
    if scope not in BTC_SCOPES.values():
        return candidate_features(candidates, events, scope)
    features = candidate_features(candidates, events, "strict")
    if scope == "btc_control":
        return features
    activity = {event["item"]: event for event in events}
    fields = ("count_30d",) if scope == "btc_repeat" else ("count_30d", "count_1d", "count_7d")
    # Keep a unique previous visit distinct from repeated visits.
    counts = [[np.log1p(max(0, activity.get(c["item"], {}).get(field, 0) - 1))
               if field == "count_30d" else np.log1p(activity.get(c["item"], {}).get(field, 0))
               for field in fields] for c in candidates]
    return np.column_stack((features, counts))


def pair_weights(observed, teacher, fraction):
    if not 0 <= fraction < 1 or (fraction and not teacher):
        raise ValueError("Invalid teacher fraction or empty teacher sample")
    weights = np.full(observed, 1 - fraction)
    if fraction:
        weights = np.r_[weights, np.full(teacher, fraction * observed / teacher)]
    return weights


PILOT = ("qwen_pointwise", "qwen_pointwise_gate", "qwen_listwise_plain",
         "qwen_listwise_template", "qwen_listwise_profile", "match_template", "match_profile")


def pairs_for_rows(rows, scopes, teacher):
    arrays = {scope: ([], []) for scope in scopes}
    qwen = ([], [])
    for row in rows:
        candidates = row["candidates"]
        if len(candidates) < 2:
            continue
        gains = np.asarray(row["gains"], dtype=float)
        if not (np.isfinite(gains).sum() > 1 and np.nanmin(gains) < np.nanmax(gains)) and row["serp_x"] not in teacher:
            continue
        for scope in scopes:
            features = row_features(row, scope)
            pair_rows = arrays[scope]
            for vector, label in pairwise_design(features, gains):
                pair_rows[0].append(vector)
                pair_rows[1].append(label)
            if scope == "retrospective" and (order := teacher.get(row["serp_x"])) is not None:
                if sorted(order) != list(range(len(candidates))):
                    raise ValueError("Invalid cached teacher order")
                for i, j in teacher_pairs(order):
                    qwen[0].append(features[i] - features[j])
                    qwen[1].append(1)
    return arrays, qwen


def train_students(rows, teacher, *, followup=False):
    from sklearn.linear_model import LogisticRegression

    scopes = FOLLOWUP_SCOPES if followup else SCOPES
    arrays, qwen = pairs_for_rows(rows, set(scopes.values()), teacher)
    models = {}
    counts = {}
    for method, scope in scopes.items():
        features, labels = arrays[scope]
        x, y = np.asarray(features), np.asarray(labels)
        fraction = QWEN_WEIGHTS.get(method, 0.)
        if fraction and not qwen[0]:
            continue
        weights = pair_weights(len(y), len(qwen[0]), fraction)
        if fraction:
            x = np.concatenate((x, qwen[0]))
            y = np.concatenate((y, qwen[1]))
        model = LogisticRegression(fit_intercept=False, C=1, max_iter=100)
        model.fit(np.concatenate((x, -x)), np.concatenate((y, 1-y)),
                  sample_weight=np.tile(weights, 2))
        models[method] = model.coef_[0].tolist()
        counts[method] = {"observed_pairs": len(labels),
                          "teacher_pairs": len(qwen[1]) if fraction else 0,
                          "iterations": int(model.n_iter_[0])}
    return models, counts


def adjacent_priority(values):
    order = list(range(len(values)))
    for i in range(0, len(values) - 1, 2):
        if values[i+1] is not None and values[i] is not None and values[i+1] > values[i]:
            order[i], order[i+1] = order[i+1], order[i]
    return order


def short_orders(row, models, decision=None, gate_threshold=None, blend=None):
    candidates = row["candidates"]
    size = len(candidates)
    bx = list(range(size))
    btc_events = row.get("btc_events") or []
    visited = {event["item"] for event in btc_events}
    brand = next((f["value"] for f in profile_facts(btc_events) if f["field"] == "brand"), None)
    orders = {
        "previous_item": adjacent_priority([c["item"] in visited for c in candidates]),
        "top_brand": adjacent_priority([None if c["brand"] is None else c["brand"].strip().lower() == brand for c in candidates]),
    }
    for method, coefficient in models.items():
        scope = FOLLOWUP_SCOPES[method]
        if row_events(row, scope) or scope == "none":
            features = row_features(row, scope)
            model_score = features @ coefficient
            alpha = None if blend is None else blend[method]
            if alpha is not None:
                model_score = features[:, 0] + alpha * norm_scores(model_score)
            orders[method] = rerank_top(model_score, size)
        else:
            orders[method] = bx
    if decision is not None:
        for name, field in (("plain", "listwise_plain"), ("template", "listwise_template"),
                            ("profile", "listwise_llm")):
            order = decision.get(field)
            if order is not None and sorted(order) != bx:
                raise ValueError("Invalid cached pilot permutation")
            orders[f"qwen_listwise_{name}"] = order if order is not None else bx
        base = [c["baseline"] for c in candidates]
        pts = decision.get("pointwise")
        if pts is not None and (len(pts) != size or any(type(p) is not int or p not in range(5) for p in pts)):
            raise ValueError("Invalid pointwise scores")
        orders["qwen_pointwise"] = rerank_top(pts, size)
        orders["qwen_pointwise_gate"] = (rerank_top(norm_scores(base) + .25 * norm_scores(pts), size)
                                        if pts is not None and size > 1 and base[0]-base[1] <= gate_threshold else bx)
        for name, field in (("template", "template_facts"), ("profile", "llm_facts")):
            facts = decision.get(field) or []
            orders[f"match_{name}"] = (rerank_top(norm_scores(base) + .25 *
                                                  np.array([fact_match(c, facts) for c in candidates]), size)
                                       if facts else bx)
    return orders


def cluster_ci(groups, repetitions=2000):
    """Paired Poisson bootstrap over user clusters within a fixed test."""
    if not groups:
        return None
    values = np.asarray(list(groups.values()))
    rng = np.random.default_rng(20261202)
    replicates = []
    for _ in range(repetitions // 40):
        weights = rng.poisson(1, (40, len(values)))
        counts = weights @ values[:, 1]
        estimates = (weights @ values[:, 0])[counts > 0] / counts[counts > 0]
        replicates.extend(estimates)
    return np.quantile(replicates, [.025, .975]).tolist()
