"""Family isolation and development gates for the N8 Text2Filter study."""

import re

from .n7 import near_key


def close_families(queries):
    """Connect transliteration variants and one-edit long alphabetic spellings."""
    keys = {query: re.sub(r"c(?=[aou])", "k", near_key(query)) for query in queries}
    parents = {key: key for key in keys.values()}

    def root(key):
        while parents[key] != key:
            parents[key] = parents[parents[key]]
            key = parents[key]
        return key

    def join(left, right):
        left, right = sorted((root(left), root(right)))
        parents[right] = left

    signatures = {}
    for key in sorted(parents):
        if len(key) < 9 or not key.isalpha():
            continue
        for offset in range(len(key)):
            signature = key[:offset] + key[offset + 1:]
            if signature in parents:
                join(key, signature)
            prior = signatures.setdefault(signature, key)
            join(key, prior)
    return {query: root(key) for query, key in keys.items()}


def label_decision(forward, reversed_layout, threshold):
    """Accept an aligned positive or negative class across two label layouts."""
    for position, label in enumerate((1, 0)):
        if min(forward[position], reversed_layout[position]) >= threshold:
            return label
    return None


def select_candidate(scores, p95):
    v3 = scores["v3"]
    eligible = [
        name for name, result in scores.items()
        if name != "v3"
        and all(result[key] is not None and v3[key] is not None for key in (
            "filter_recall", "filter_precision", "exact_filters", "false_apply_on_empty"
        ))
        and result["filter_recall"] > v3["filter_recall"]
        and result["filter_precision"] >= v3["filter_precision"] - .01
        and result["exact_filters"] >= v3["exact_filters"] - .01
        and result["false_apply_on_empty"] <= v3["false_apply_on_empty"] + .01
    ]
    return min(eligible, key=lambda arm: (-scores[arm]["filter_recall"], p95[arm], arm), default="v3")
