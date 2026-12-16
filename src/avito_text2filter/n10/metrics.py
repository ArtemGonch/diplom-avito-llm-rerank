"""Weighted micro scores and paired stratified inference for one spelling per family."""

from collections import defaultdict

import numpy as np

NAMES = ("precision", "recall", "f1", "exact", "coverage", "any_correct", "false_apply")
NUM = [0, 0, 0, 3, 4, 5, 6]
DEN = [1, 2, 8, 9, 9, 9, 7]


def counts(ref, pred):
    if len(ref) != len(pred):
        raise ValueError("unaligned rows")
    return np.array(
        [
            [
                len(g & p),
                len(p),
                len(g),
                p == g,
                bool(p),
                bool(g & p),
                bool(p) and not g,
                not g,
                (len(p) + len(g)) / 2,
                1,
            ]
            for g, p in zip(ref, pred)
        ],
        float,
    ).reshape(-1, 10)


def ratios(x):
    d = x[..., DEN]
    return np.divide(x[..., NUM], d, out=np.full_like(d, np.nan), where=d > 0)


def quality(ref, pred, w):
    c = counts(ref, pred)
    if len(w) != len(ref) or not all(0 < x < np.inf for x in w):
        raise ValueError("weights")
    scores = ratios(np.asarray(w) @ c)
    return dict(
        zip(NAMES, [float(s) if np.isfinite(s) else None for s in scores]),
        n=len(ref),
        gold=int(c[:, 2].sum()),
        predicted=int(c[:, 1].sum()),
        empty=int(c[:, 7].sum()),
        tp=int(c[:, 0].sum()),
    )


def paired(ref, old, new, w, strata, draws=5000):
    a, b = counts(ref, old), counts(ref, new)
    groups = defaultdict(list)
    for i, k in enumerate(strata):
        groups[k].append(i)
    rng = np.random.default_rng(261216)
    totals = np.zeros((draws, 20))
    pair = np.column_stack((a, b)) * np.asarray(w)[:, None]
    for group in groups.values():
        n = len(group)
        totals += rng.multinomial(n, [1 / n] * n, size=draws) @ pair[group]
    delta = ratios(totals[:, 10:]) - ratios(totals[:, :10])
    point = ratios(w @ b) - ratios(w @ a)
    out = {}
    for j, k in enumerate(NAMES):
        ok = delta[:, j][np.isfinite(delta[:, j])]
        n, d = NUM[j], DEN[j]
        changes = int(((a[:, n] != b[:, n]) | (a[:, d] != b[:, d])).sum())
        support = int(min((a[:, d] > 0).sum(), (b[:, d] > 0).sum()))
        ci = list(np.quantile(ok, [0.025, 0.975]).tolist()) if len(ok) >= 0.99 * draws else None
        out[k] = {
            "delta": float(point[j]) if np.isfinite(point[j]) else None,
            "ci": ci,
            "changes": changes,
            "support": support,
            "reliable": bool(ci and support >= 30 and changes >= 5),
            "se": float(np.std(ok)) if len(ok) else None,
        }
    return out


def decision(paired_scores, eligible):
    if not eligible:
        return "dev_rejected"
    limits = {"recall": 0, "precision": -0.01, "exact": -0.01, "false_apply": 0.01}
    for k, t in limits.items():
        v = paired_scores[k]
        if v["reliable"] and (v["ci"][0] > t if k == "false_apply" else v["ci"][1] < t):
            return "worse"
    if any(not paired_scores[k]["reliable"] for k in limits):
        return "inconclusive"
    if (
        paired_scores["recall"]["ci"][0] > 0
        and paired_scores["precision"]["ci"][0] >= -0.01
        and paired_scores["exact"]["ci"][0] >= -0.01
        and paired_scores["false_apply"]["ci"][1] <= 0.01
    ):
        return "accept"
    return "inconclusive"
