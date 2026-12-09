"""Verify catalog additions against the complete Text2Filter v3 parse."""

from collections import defaultdict
from math import exp
import re

from .n6 import spelling_key
from .n7 import WHOLE, classify_intent
from .n8_linker import CAP, DEALER, IDENTITY, NEGATED_PREFIX
from .parser import _MAKE, _MODEL, _TOKEN, _key, _v4_scopes
from .study import assemble, filter_key


_BLOCKED = {"alternative", "negated", "invalid_range", "conflict", "unsupported"}
_WHEEL_QUERY = re.compile(r"^(?:(?:купить|куплю|новые)\s+)*(?:диски|шины|колеса)\s+(?:на|для|от)\b")
_SIMPLE_WORDS = frozenset({"машина", "авто", "машины", "машин", "машину", "новая", "новый",
                           "купить", "продажа", "автомобиль", "автомобили", "легковая"})
_MIN_ALIAS_LENGTH = 5


def _intersects(left, right):
    return left["start"] < right["end"] and right["start"] < left["end"]


def _encloses(left, right):
    return left["start"] <= right["start"] and right["end"] <= left["end"]


def _parts(query):
    normalized = query.strip().casefold().replace("ё", "е")
    return classify_intent(query)[0] == "parts" or (
        not WHOLE.search(normalized) and _WHEEL_QUERY.search(normalized) is not None
    )


def _valid_evidence(query, row):
    start, end = row["start"], row["end"]
    return 0 <= start < end <= len(query) and query[start:end] == row["evidence"]


def _source(row, aliases):
    spelling = spelling_key(row["evidence"])
    if spelling == spelling_key(row["value_name"]):
        return "canonical"
    card = aliases.get(spelling) if aliases else None
    if card and (card.attr_id, card.value_id) == (row["attr_id"], row["value_id"]):
        return "verified_alias"
    return "existing_alias"


def _owner(catalog, model):
    return getattr(catalog, "_v4_model_makes", {}).get(_key(model["value_name"]))


def _blocked_spans(query, baseline):
    negatives, parts = _v4_scopes(query)
    dealer = [{"start": span.start(), "end": span.end()} for span in DEALER.finditer(query)]
    return negatives + parts + dealer + [part for part in baseline["unresolved"]
                                          if part["reason"] in _BLOCKED]


def _rule_rejection(row, baseline, others, catalog, parts, blocked):
    query = baseline["query"]
    if parts:
        return "parts_scope"
    if any(_intersects(row, span) for span in blocked) or NEGATED_PREFIX.search(query, 0, row["start"]):
        return "blocked_scope"
    if any(_intersects(row, evidence) for kept in baseline["filters"]
           for evidence in kept.get("evidence_parts", [kept])):
        return "overlap_with_v3"

    term = spelling_key(row["evidence"])
    if row["evidence"].strip().casefold() in _SIMPLE_WORDS:
        return "ordinary_word"
    if term.isdecimal() and (len(term) > 4 or 1900 <= int(term) <= 2100):
        return "bare_numeric"

    if row["attr_id"] == _MAKE:
        models = [other for other in baseline["filters"] if other["attr_id"] == _MODEL]
        if any((owner := _owner(catalog, model)) and owner.value_id != row["value_id"] for model in models):
            return "parent_conflict"
        return None if len(term) >= 2 else "short_code"

    owner = _owner(catalog, row)
    protected = {other["value_id"] for other in baseline["filters"] if other["attr_id"] == _MAKE}
    explicit = {other["value_id"] for other in others if other["attr_id"] == _MAKE
                and _source(other, None) == "canonical"
                and not _intersects(row, other)
                and not any(_intersects(other, span) for span in blocked)}
    parent_ids = protected or explicit
    if owner and parent_ids and owner.value_id not in parent_ids:
        return "parent_conflict"
    anchored = owner is not None and parent_ids == {owner.value_id}
    if (len(term) < 4 or term.isdecimal()) and not anchored:
        return "short_code_without_parent"
    return None


def _features(row, baseline, proposals, catalog, aliases):
    overlapping = [other for other in proposals if _intersects(row, other) and
                   filter_key(row) != filter_key(other)]
    aliases_source = _source(row, aliases)
    owner = _owner(catalog, row) if row["attr_id"] == _MODEL else None
    nearby = baseline["filters"] + list(proposals)
    return {
        "is_model": float(row["attr_id"] == _MODEL),
        "canonical": float(aliases_source == "canonical"),
        "verified_alias": float(aliases_source == "verified_alias"),
        "length": min(20, len(spelling_key(row["evidence"]))) / 20,
        "contains_digit": float(any(char.isdigit() for char in row["evidence"])),
        "baseline_has_filters": float(bool(baseline["filters"])),
        "first_token": float(row["start"] < 2),
        "parent_anchor": float(owner is not None and any(
            other["attr_id"] == _MAKE and other["value_id"] == owner.value_id
            and not _intersects(row, other) for other in nearby)),
        "competitors": min(4, len({filter_key(option) for option in overlapping})) / 4,
        "longer_competitor": float(any(_encloses(other, row) and not _encloses(row, other)
                                       for other in overlapping)),
        "different_attribute_competitor": float(any(other["attr_id"] != row["attr_id"]
                                                   for other in overlapping)),
    }


def _candidate_rows(baseline, new, catalog, rules, proposals, aliases):
    if new["query"] != baseline["query"]:
        raise ValueError("Text2Filter parses must refer to the same query")
    old_keys = {filter_key(row) for row in baseline["filters"]}
    occupied = {row["attr_id"] for row in baseline["filters"]}
    parts = rules and _parts(baseline["query"])
    blocked = _blocked_spans(baseline["query"], baseline) if rules else []
    seen = set()
    for row in new["filters"]:
        key = filter_key(row)
        if row["attr_id"] not in IDENTITY or key in old_keys or key in seen:
            continue
        seen.add(key)
        source = _source(row, aliases)
        if not _valid_evidence(baseline["query"], row):
            reason = "invalid_evidence"
        elif row["attr_id"] in occupied:
            reason = "occupied_attribute"
        elif any(other["attr_id"] not in IDENTITY and
                 (row["start"], row["end"]) == (other["start"], other["end"])
                 for other in baseline["filters"]):
            reason = "occupied_evidence"
        elif rules:
            reason = _rule_rejection(row, baseline, baseline["filters"] + list(proposals),
                                     catalog, parts, blocked)
        else:
            reason = None
        features = _features(row, baseline, proposals, catalog, aliases) if reason is None else None
        yield row, source, reason, features


def fit_gate(examples):
    """Fit the same L2 logistic gate for exact catalog terms and verified aliases."""
    examples = list(examples)
    if len({label for _, label in examples}) < 2:
        return None
    from sklearn.linear_model import LogisticRegression

    names = sorted(examples[0][0])
    model = LogisticRegression(C=1.0, solver="lbfgs")
    model.fit([[values[name] for name in names] for values, _ in examples],
              [label for _, label in examples])
    return {"intercept": float(model.intercept_[0]),
            "coefficients": dict(zip(names, map(float, model.coef_[0]), strict=True))}


def _probability(gate, features):
    logit = gate["intercept"] + sum(weight * features[name] for name, weight in gate["coefficients"].items())
    return 1 / (1 + exp(-max(-700., min(logit, 700.))))


def training_examples(baseline, new, gold, catalog, *, proposals=(), aliases=None):
    if gold["query"] != baseline["query"]:
        raise ValueError("Text2Filter parse and gold text differ")
    if gold.get("status", "reviewed") not in {"reviewed", "verified", "resolved"}:
        return []
    reference = {filter_key(row): row for row in gold["filters"]}
    uncertain = [row for row in gold["unresolved"] if row["reason"] in {"ambiguous", "conflict"}]
    examples = []
    for row, _, reason, features in _candidate_rows(baseline, new, catalog, True, proposals, aliases):
        if reason is not None or any(_intersects(row, span) for span in uncertain):
            continue
        hit = reference.get(filter_key(row))
        if hit is None or _intersects(row, hit):
            examples.append((features, int(hit is not None)))
    return examples


def _abstention_gaps(query, row, added):
    remaining = [(row["start"], row["end"])]
    for candidate in added:
        start, end = candidate["start"], candidate["end"]
        remaining = [(left, right) for lo, hi in remaining
                     for left, right in ((lo, min(start, hi)), (max(end, lo), hi))
                     if left < right]
    for start, end in remaining:
        original = query[start:end]
        evidence = original.strip(" ,.;")
        if evidence:
            start += original.index(evidence)
            yield row | {"evidence": evidence, "start": start, "end": start + len(evidence)}


def _with_updated_residual(baseline, added):
    choices = baseline["filters"] + added
    unresolved = []
    for row in baseline["unresolved"]:
        if row["reason"] == "model_abstained" and any(_intersects(item, row) for item in added):
            unresolved.extend(_abstention_gaps(baseline["query"], row, added))
        elif row["reason"] != "ambiguous" or not any(_encloses(item, row) for item in added):
            unresolved.append(row)
    # The common assembler validates the schema and clips the covered portions of free text.
    outcome = assemble({"filters": [], "unresolved": unresolved}, choices, allow_linked=True)
    return baseline | outcome


def _conflict(left, right, rules):
    if left["attr_id"] == right["attr_id"]:
        return True
    if rules:
        return _intersects(left, right)
    return False  # The make/model pair may share evidence in the schema-only control.


def augment(baseline, new, catalog, *, rules=True, gate=None, threshold=.5, proposals=(), aliases=None):
    """Return a schema-valid extension to v3 and a reason for each potential addition."""
    trace = []
    eligible = []
    for row, source, reason, features in _candidate_rows(baseline, new, catalog, rules, proposals, aliases):
        score = _probability(gate, features) if gate and features is not None else None
        if score is not None and score < threshold:
            reason = "low_confidence"
        detail = {"candidate": row, "source": source, "reason": reason, "score": score}
        trace.append(detail)
        if reason is None:
            eligible.append(detail)

    for detail in eligible:
        row = detail["candidate"]
        score = detail["score"]
        rivals = [r for r in eligible if r is not detail and _conflict(row, r["candidate"], rules)]
        if any(score is None or r["score"] >= score - 1e-12 for r in rivals):
            detail["reason"] = "competing_addition"
        else:
            detail["reason"] = "accepted"
    if rules:
        accepted_make = next((detail["candidate"] for detail in eligible
                              if detail["reason"] == "accepted" and detail["candidate"]["attr_id"] == _MAKE), None)
        if accepted_make:
            for detail in eligible:
                row = detail["candidate"]
                if detail["reason"] == "accepted" and row["attr_id"] == _MODEL:
                    owner = _owner(catalog, row)
                    if owner and owner.value_id != accepted_make["value_id"]:
                        detail["reason"] = "parent_conflict"
    added = [detail["candidate"] for detail in eligible if detail["reason"] == "accepted"]
    if not added:
        return baseline, trace
    return _with_updated_residual(baseline, added), trace


def collect_aliases(rows, index, family_by_query):
    """Map new exact aliases to a unique catalog entry attested by distinct families."""
    attested = defaultdict(lambda: defaultdict(set))
    for row in rows:
        if row.get("status", "reviewed") not in {"reviewed", "verified", "resolved"}:
            continue
        for field in row["filters"]:
            key = field["attr_id"], field.get("value_id")
            term = spelling_key(field["evidence"])
            if (key in index.cards and len(term) >= _MIN_ALIAS_LENGTH and not term.isdecimal()
                    and term not in index.exact and _valid_evidence(row["query"], field)
                    and field["evidence"].strip().casefold() not in _SIMPLE_WORDS):
                attested[term][key].add(family_by_query[row["query"]])
    return {
        term: index.cards[key]
        for term, cards in sorted(attested.items()) if len(cards) == 1
        for key, families in cards.items() if len(families) >= 2
    }


def exact_alias_proposals(query, baseline, options, index, aliases):
    """Append exact verified aliases while preserving the original N8 scoring budget."""
    if len(options) >= CAP or not aliases or _parts(query):
        return options[:CAP]
    original = {(filter_key(row), row["start"], row["end"]): row for row in options}
    blocked = _blocked_spans(query, baseline)
    tokens = list(_TOKEN.finditer(query))
    additions = []
    for i, first in enumerate(tokens):
        previous = first
        for last in tokens[i:i + 4]:
            if query[previous.end():last.start()].strip(" -‐‑–—.\t"):
                break
            previous = last
            row = aliases.get(spelling_key(query[first.start():last.end()]))
            if row and (row.attr_id, row.value_id) in index.cards:
                candidate = row.grounded(query, first.start(), last.end())
                if not any(_intersects(candidate, span) for span in blocked):
                    additions.append(candidate)
    for row in sorted(additions, key=lambda x: (x["start"], -x["end"], filter_key(x))):
        original.setdefault((filter_key(row), row["start"], row["end"]), row)
    return list(original.values())[:CAP]
