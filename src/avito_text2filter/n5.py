"""Grounded candidate expansion and evaluation for the frozen N5 comparison."""

from collections import Counter, defaultdict
import json
import re
import random

from .parser import _intersects, _key, _v4_scopes
from .study import assemble, filter_key, selected_options


HIDDEN_TYPES = ("ownership_condition", "vehicle_condition", "provenance",
                "equipment_feature", "transaction_condition", "other")
_BLOCKED = {"alternative", "negated", "unsupported", "invalid_range", "conflict"}
_YEAR = re.compile(r"(?<!\w)(?P<operator>не\s+(?:старше|раньше|ранее|позже|позднее))"
                   r"\s+(?P<year>(?:19|20)\d{2})(?:\s*(?:года|год|г\.))?(?!\w)", re.I)
_MILEAGE_AFTER = re.compile(r"(?<![\w.,\-])(?P<number>\d{1,6})\s*(?P<thousand>тыс\.?\s*)?пробег(?!\w)", re.I)
_LINKED = (
    ("Toyota", "Highlander", r"х[аэ]йлендер"),
    ("Ford", "Mondeo", r"монд[еэ]о"),
    ("Nissan", "Maxima", r"максима"),
    ("Nissan", "Presage", r"пресаж(?:е)?"),
    ("Nissan", "Terrano", r"террано"),
    ("Volkswagen", "Passat", r"пассат"),
    ("Volkswagen", "Vento", r"венто"),
    ("Changan", "UNI-Z", r"(?:юни|uni)[ \-]*(?:зет|z)"),
    ("Chevrolet", "Aveo", r"авео"),
    ("Renault", "Scenic", r"сценик"),
    ("Skoda", "Yeti", r"[уй]ети"),
    ("Geely", "Coolray", r"кул[ \-]*рей"),
    ("Chery", "Tiggo 4 Pro", r"тигго?[ \-]*4[ \-]*про"),
    ("Chery", "Tiggo 4", r"тигго?[ \-]*4(?!\s+про\b)"),
    ("EXEED", "VX", r"[vв][xх]"),
    ("HAVAL", "F7x", r"[fф][ \-]*7[ \-]*[xх]"),
    ("ВАЗ (LADA)", "Niva Legend", r"нив[ау][ \-]+легенд"),
)
_LINKED = tuple((owner, label, re.compile(rf"(?<!\w){pattern}(?!\w)", re.I))
                for owner, label, pattern in _LINKED)


def _catalog_model(catalog, label):
    term = _key(label)
    options = [value for value in catalog._terms.get(term[0], {}).get(term, ())
               if value.attr_id == "110001" and value.value_name == label]
    return options[0] if len(options) == 1 else None


def proposals_v5(catalog, query):
    baseline = catalog.parse(query)
    old = baseline["filters"] + catalog.model_candidates_v3(query, baseline)
    negatives, parts = _v4_scopes(query)
    blocked = [row for row in baseline["unresolved"] if row["reason"] in _BLOCKED]
    supplemental = catalog.model_candidates_v4(query, baseline)
    makes = {row["value_name"] for row in old if row["attr_id"] == "110000"}
    for owner, label, pattern in _LINKED:
        if makes != {owner}:
            continue
        value = _catalog_model(catalog, label)
        if value:
            supplemental.extend(value.grounded(query, *match.span()) for match in pattern.finditer(query))
    for match in _YEAR.finditer(query):
        bound = "max" if match["operator"].lower().split()[-1] in {"позже", "позднее"} else "min"
        value = int(match["year"])
        supplemental.append({"attr_id": "164669", "attr_name": "Год выпуска", "min": None, "max": None,
                             bound: value, "start": match.start(), "end": match.end(), "evidence": match[0]})
    for match in _MILEAGE_AFTER.finditer(query):
        begin, end = match.span()
        if re.search(r"\b(?:от|до|по|не|более|менее|около)\s+$", query[:begin], re.I):
            continue
        value = int(match["number"]) * (1000 if match["thousand"] else 1)
        explicit = {"start": begin, "end": end}
        incompatible = [row for row in blocked if not (
            row["reason"] == "unsupported" and begin <= row["start"] <= row["end"] <= end)]
        if value > 1_000_000 or _intersects(explicit, incompatible + negatives + parts):
            continue
        blocked = incompatible
        old = [row for row in old if not (row["attr_id"] == "price" and begin <= row["start"] <= row["end"] <= end)]
        supplemental.append({"attr_id": "2687", "attr_name": "Пробег, км", "min": value, "max": value,
                             "start": begin, "end": end, "evidence": match[0]})
    already = {filter_key(row) for row in old}
    for row in supplemental:
        identity = filter_key(row)
        if identity in already or _intersects(row, blocked + negatives + parts):
            continue
        if any(other["attr_id"] == row["attr_id"] and filter_key(other) != identity for other in old):
            continue
        old.append(row)
        already.add(identity)
    identities = [(filter_key(row), row["start"], row["end"]) for row in old]
    safe = [row for row in dict(zip(identities, old, strict=True)).values() if not _intersects(row, negatives)]
    if not safe and baseline["filters"]:
        baseline = assemble(baseline, [], allow_linked=True)
    return baseline, safe[:32]


def exact_phrase(query, phrase):
    if not isinstance(phrase, str) or not phrase.strip() or phrase != phrase.strip():
        return None
    pattern = rf"(?<!\w){re.escape(phrase)}(?!\w)"
    hits = list(re.finditer(pattern, query))
    return hits[0].span() if len(hits) == 1 else None


def add_hidden(result, query, spans):
    hidden = []
    for start, end, kind in sorted(set(spans)):
        if kind not in HIDDEN_TYPES or not 0 <= start < end <= len(query):
            continue
        row = {"start": start, "end": end, "evidence": query[start:end], "type": kind, "reason": "hidden"}
        if not _intersects(row, result["filters"] + hidden):
            hidden.append(row)
    unresolved = [row for row in result["unresolved"] if not any(
        span["start"] <= row["start"] and row["end"] <= span["end"] for span in hidden
    )]
    return {**result, "unresolved": sorted(unresolved + hidden, key=lambda row: (row["start"], row["end"]))}


def teacher_result(value, query, options):
    if not isinstance(value, dict) or set(value) != {"accept", "hidden"} or not isinstance(value["hidden"], list):
        raise ValueError("Expected accepted indexes and hidden spans")
    selected = selected_options(json.dumps({"accept": value["accept"]}), options)
    spans = []
    for candidate in value["hidden"]:
        if not isinstance(candidate, list) or len(candidate) != 2 or candidate[1] not in HIDDEN_TYPES:
            raise ValueError("Invalid hidden-attribute type")
        offsets = exact_phrase(query, candidate[0])
        if offsets is None:
            raise ValueError("Invalid hidden-attribute evidence")
        spans.append((*offsets, candidate[1]))
    return add_hidden({"filters": selected, "unresolved": []}, query, spans)


def hidden_key(row):
    return row["start"], row["end"], row["type"]


def _counts(gold, predicted):
    expect = {filter_key(row) for row in gold["filters"]}
    actual = {filter_key(row) for row in predicted["filters"]}
    return len(expect & actual), len(actual), len(expect), expect == actual


def _estimates(counts):
    tp, predicted, expected, exact, total = counts
    return (tp / predicted if predicted else None, tp / expected if expected else None,
            exact / total if total else None)


def paired_bootstrap(gold, control, candidate, manifest, *, draws=2000):
    """Paired family resampling within strata for ratio and exact metrics."""
    examples = [{row["id"]: row for row in data} for data in (gold, control, candidate)]
    groups = defaultdict(list)
    for row in manifest:
        if row["split"] != "test":
            continue
        expected, a, b = [by_id[row["id"]] for by_id in examples]
        study = row["study"]
        counts = [_counts(expected, prediction) for prediction in (a, b)]
        groups[study["stratum"]].append((counts, 1 / study["probability"], study["family_count"]))

    def effect(rows, traffic):
        totals = [[0] * 5 for _ in range(2)]
        for pair, inverse, count in rows:
            weight = inverse * (count if traffic else 1)
            for dest, counts in zip(totals, pair, strict=True):
                for i, value in enumerate((*counts, 1)):
                    dest[i] += value * weight
        a, b = map(_estimates, totals)
        return [None if x is None or y is None else y - x for x, y in zip(a, b, strict=True)]

    observed = [row for part in groups.values() for row in part]
    names = ("filter_precision", "filter_recall", "exact_filters")
    result = {}
    for i, scope in enumerate(("families", "traffic")):
        point = effect(observed, i)
        replicates = [[] for _ in names]
        rng = random.Random(26120218)
        for _ in range(draws):
            sample = [row for group in groups.values() for row in rng.choices(group, k=len(group))]
            for values, delta in zip(replicates, effect(sample, i), strict=True):
                if delta is not None:
                    values.append(delta)
        result[scope] = {}
        for name, estimate, values in zip(names, point, replicates, strict=True):
            values.sort()
            ci = [values[int((len(values) - 1) * q)] for q in (0.025, 0.975)] if values else None
            result[scope][name] = {"difference": estimate, "ci95": ci, "valid_replicates": len(values)}
    return result


def hidden_metrics(gold, predictions):
    counts = defaultdict(Counter)
    for expected, observed in zip(gold, predictions, strict=True):
        if expected["id"] != observed["id"]:
            raise ValueError("Gold and predicted hidden spans must align")
        a, b = ({hidden_key(row) for row in record["unresolved"] if row["reason"] == "hidden"}
                for record in (expected, observed))
        for kind in ("all", *HIDDEN_TYPES):
            gold_items = {key for key in a if kind == "all" or key[-1] == kind}
            predicted_items = {key for key in b if kind == "all" or key[-1] == kind}
            counts[kind].update({"gold": len(gold_items), "predicted": len(predicted_items),
                                 "tp": len(gold_items & predicted_items)})
    return {kind: {**values, "f1": 2 * values["tp"] / (values["gold"] + values["predicted"])
                   if values["gold"] + values["predicted"] else None}
            for kind, values in counts.items()}
