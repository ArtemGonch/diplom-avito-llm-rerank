"""Conservative, sequential additions to the Text2Filter v3 parse."""

import re
from collections import Counter

from .n9 import _blocked_spans, _intersects, _owner, _parts, _with_updated_residual, augment, exact_alias_proposals
from .parser import _LITERS, _MAKE, _MODEL
from .study import filter_key


_DECIMAL = re.compile(r"(?<![\w.,])([0-8])[.,]([0-9])(?![0-9.,])")
_MEASUREMENT_OR_ALTERNATIVE = re.compile(
    r"млн|миллион|тыс|руб|₽|%|тонн|кило|\bкм\b|\bдо\b|\bот\b|\bне\b|\bили\b|\bкроме\b|"
    r"\d\s*[-–—]\s*\d|куб\.\s*см|\bбар\b|\bсек\b|\bметр|\bмес|\bверси|\bversion|"
    r"\bмест|\bкредит|\bипотек", re.I
)
_SUFFIX = re.compile(r"(?:$|[\s)\-/]|[тtлl](?:$|[\s.,]))", re.I)
_IDENTITIES = {_MAKE, _MODEL}
METRICS = ("filter_precision", "filter_recall", "exact_filters", "false_apply_on_empty")


def add_displacement(baseline):
    query = baseline["query"]
    fields = baseline["filters"]
    if (not any(row["attr_id"] in _IDENTITIES for row in fields)
            or any(row["attr_id"] == _LITERS for row in fields)
            or _parts(query) or _MEASUREMENT_OR_ALTERNATIVE.search(query)):
        return baseline
    matches = list(_DECIMAL.finditer(query))
    if len(matches) != 1:
        return baseline
    match = matches[0]
    value = int(match[1]) + int(match[2]) / 10
    if not 0.6 <= value <= 8.5 or not _SUFFIX.match(query[match.end():]):
        return baseline
    extra = {"start": match.start(), "end": match.end(), "evidence": match[0],
             "attr_id": _LITERS, "attr_name": "Объём двигателя, л",
             "min": value, "max": value, "min_inclusive": True, "max_inclusive": True}
    occupied = [part for field in fields for part in field.get("evidence_parts", [field])]
    if any(_intersects(extra, span) for span in occupied + _blocked_spans(query, baseline)):
        return baseline
    return _with_updated_residual(baseline, [extra])


def compatible_additions(baseline, proposals, catalog):
    """Treat an unknown model owner as unresolved when a make is also present."""
    identity = baseline["filters"] + proposals
    makes = [f for f in identity if f["attr_id"] == _MAKE]
    models = [f for f in identity if f["attr_id"] == _MODEL]

    def compatible(field):
        if field["attr_id"] == _MODEL:
            owner = _owner(catalog, field)
            return all(owner and owner.value_id == make["value_id"] for make in makes)
        return all((owner := _owner(catalog, model)) and owner.value_id == field["value_id"] for model in models)

    return [field for field in proposals if compatible(field)]


def add_aliases(baseline, catalog, index, aliases):
    if not baseline["filters"]:
        return baseline
    rows = exact_alias_proposals(baseline["query"], baseline, [], index, aliases)
    options = compatible_additions(baseline, rows, catalog)
    return augment(baseline, {**baseline, "filters": options}, catalog, aliases=aliases)[0]


def identity_options(baseline, proposals, catalog):
    if not baseline["filters"]:
        return []
    options = [row for row in proposals if row["attr_id"] in _IDENTITIES]
    return compatible_additions(baseline, options, catalog)


def add_verified(baseline, proposals, catalog, gate, threshold):
    options = identity_options(baseline, proposals, catalog)
    if gate is None or not options:
        return baseline
    return augment(baseline, {**baseline, "filters": options}, catalog,
                   gate=gate, threshold=threshold, proposals=options)[0]


def point_pass(before, after):
    if any(model[k] is None for model in (before, after) for k in METRICS):
        return False
    return (after["filter_recall"] > before["filter_recall"] + 1e-12
            and after["filter_precision"] >= before["filter_precision"] - 1e-12
            and after["exact_filters"] >= before["exact_filters"] - 1e-12
            and after["false_apply_on_empty"] <= before["false_apply_on_empty"] + 1e-12)


def difference_counts(gold, left, right):
    counts = Counter(dict(correct_added=0, incorrect_added=0, correct_removed=0,
                          incorrect_removed=0, changed_families=0))
    for label, before, after in zip(gold, left, right, strict=True):
        if label["intent"] == "parts":
            continue
        expected, old, new = (
            {filter_key(field) for field in result["filters"]} for result in (label, before, after)
        )
        counts.update(correct_added=len((new - old) & expected), incorrect_added=len(new - old - expected),
                      correct_removed=len((old - new) & expected), incorrect_removed=len(old - new - expected),
                      changed_families=int(old != new))
    return dict(counts)
