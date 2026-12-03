"""Catalog-backed identity proposals and literal evidence for unsupported conditions."""

from collections import Counter, defaultdict
from functools import lru_cache
import random
import re
import unicodedata

from .n5 import hidden_key, hidden_metrics
from .parser import _MAKE, _MODEL, _TOKEN, _edits, _intersects, _key, _one_edit, _v4_scopes
from .study import filter_key


_TRANSLIT = str.maketrans(dict(zip(
    "абвгдежзийклмнопрстуфхцчшщъыьэюя",
    ("a", "b", "v", "g", "d", "e", "zh", "z", "i", "y", "k", "l", "m", "n", "o",
     "p", "r", "s", "t", "u", "f", "h", "ts", "ch", "sh", "shch", "", "y", "", "e", "yu", "ya"),
    strict=True,
)))
_EN = "qwertyuiop[]asdfghjkl;'zxcvbnm,."
_RU = "йцукенгшщзхъфывапролджэячсмитьбю"
_LAYOUT = str.maketrans(dict(zip(_EN + _RU, _RU + _EN, strict=True)))
_BLOCKED = {"alternative", "negated", "unsupported", "invalid_range", "conflict", "ambiguous"}
_SPACE = re.compile(r"[\s.\-‐‑–—]+")
_IDENTITY = {_MAKE, _MODEL}
_LIMIT = 32


def spelling_key(text):
    text = unicodedata.normalize("NFKC", text).casefold().replace("ё", "е")
    return "".join(char for char in text.translate(_TRANSLIT) if char.isalnum())


def _identity(row):
    return filter_key(row), row["start"], row["end"]


def _unique(rows):
    return list({_identity(row): row for row in rows}.values())


@lru_cache(maxsize=4)
def _indexes(catalog):
    exact = defaultdict(set)
    nearby = defaultdict(set)
    max_tokens = 1
    for terms in (catalog._model_terms, catalog._v3_terms, catalog._v4_terms):
        for entries in terms.values():
            for term, values in entries.items():
                key = spelling_key(" ".join(term))
                options = {value for value in values if value.attr_id in _IDENTITY}
                if len(key) < 4 or not options or key.isdecimal():
                    continue
                exact[key].update(options)
                max_tokens = max(max_tokens, min(len(term), 3))
    for key in exact:
        if len(key) >= 6 and key.isalpha():
            for signature in _edits(key):
                nearby[signature].add(key)
    return exact, nearby, max_tokens


def _mentions(catalog, query, blocked):
    exact, nearby, max_tokens = _indexes(catalog)
    tokens = list(_TOKEN.finditer(query))
    for i, first in enumerate(tokens):
        for last in tokens[i:i + max_tokens]:
            if last is not first and not _SPACE.fullmatch(query[previous.end():last.start()]):
                break
            previous = last
            span = first.start(), last.end()
            if _intersects({"start": span[0], "end": span[1]}, blocked):
                continue
            phrase = query[slice(*span)].casefold()
            key = spelling_key(phrase)
            layout = spelling_key(phrase.translate(_LAYOUT))
            values = set(exact.get(key, ())) | set(exact.get(layout, ()))
            near = False
            if not values and key.isalpha() and len(key) >= 6:
                close = {term for signature in _edits(key) for term in nearby.get(signature, ())
                         if abs(len(key) - len(term)) <= 1 and _one_edit(key, term)}
                values = {value for term in close for value in exact[term]}
                near = True
            if values:
                yield span, values, near


def proposals_v6(catalog, query, counters=None):
    """Append conservative identity candidates after the original v3 ranking."""
    baseline = catalog.parse(query)
    old = _unique(baseline["filters"] + catalog.model_candidates_v3(query, baseline))[:20]
    negatives, parts = _v4_scopes(query)
    if parts:
        return baseline, old
    blocked = negatives + [row for row in baseline["unresolved"] if row["reason"] in _BLOCKED]
    blocked.extend(row for row in baseline["filters"] if row["attr_id"] not in _IDENTITY)
    mentions = list(_mentions(catalog, query, blocked))
    makes = {row["value_id"] for row in old if row["attr_id"] == _MAKE}
    models = {row["value_id"] for row in old if row["attr_id"] == _MODEL}
    additional = []
    explicit_makes = {value.value_id for _, choices, near in mentions if not near and len(choices) == 1
                      for value in choices if value.attr_id == _MAKE}
    for (start, end), choices, near in mentions:
        if any(start < row["end"] and row["start"] < end for row in old if row["attr_id"] in _IDENTITY):
            continue
        compatible = []
        for value in choices:
            if value.attr_id == _MAKE:
                if not makes or makes == {value.value_id}:
                    compatible.append(value)
                continue
            owner = catalog._v4_model_makes.get(_key(value.value_name))
            supplied = makes | explicit_makes
            if (owner and (not models or models == {value.value_id})
                    and (supplied == {owner.value_id} or (not supplied and not near and end - start >= 6))):
                compatible.append(value)
        if len(compatible) != 1:
            continue
        additional.append((near, compatible[0].grounded(query, start, end)))
    extra_ids = defaultdict(set)
    for _, row in additional:
        extra_ids[row["attr_id"]].add(row["value_id"])
    additional = [row for _, row in sorted(additional, key=lambda x: (x[0], -(x[1]["end"] - x[1]["start"]), x[1]["start"]))
                  if len(extra_ids[row["attr_id"]]) == 1]
    options = _unique(old + additional)
    if counters is not None:
        counters.update({"queries": 1, "appended": min(len(options), _LIMIT) - len(old),
                         "cut": max(0, len(options) - _LIMIT)})
    return baseline, options[:_LIMIT]


_RULES = tuple((kind, re.compile(rf"(?<!\w)(?:{pattern})(?!\w)", re.I)) for kind, pattern in (
    ("transaction_condition", r"без\s+обмена|(?:с\s+)?обмен(?:ом)?\s+на\s+авто|в\s+кредит|(?:с|без)\s+ндс|без\s+залога|от\s+собственника|без\s+посредников|только\s+продажа"),
    ("vehicle_condition", r"без\s+(?:дтп|аварий|ржавчины|гнили|вложений|окрасов)|не\s+бит[аыяе]|не\s+крашен[аыяе]|в\s+родной\s+краске|на\s+ходу|после\s+дтп|под\s+восстановление"),
    ("ownership_condition", r"один\s+владелец|(?:1|один)\s+хозяин|(?:1|2)\s+владельца"),
    ("provenance", r"правый\s+руль|(?:из|с)\s+(?:японии|кореи|сша|китая|европы)"),
    ("equipment_feature", r"(?:с\s+)?панорамной\s+крышей|(?:с\s+)?камерой\s+заднего\s+вида|(?:с\s+)?люком|круиз[\s\-]контроль"),
))
# Omit quoted and negated condition mentions that the simple expressions cannot interpret.
_RULE_CONTEXT = re.compile(r"(?:\bне|\bкроме|\bневажно)\s*$", re.I)


def rule_spans(query):
    return sorted((hit.start(), hit.end(), kind) for kind, pattern in _RULES for hit in pattern.finditer(query)
                  if not _RULE_CONTEXT.search(query[:hit.start()]))


def _hidden_set(row):
    return {hidden_key(span) for span in row["unresolved"] if span["reason"] == "hidden"}


def hidden_scores(gold, predicted):
    score = hidden_metrics(gold, predicted)
    for counts in score.values():
        counts["precision"] = counts["tp"] / counts["predicted"] if counts["predicted"] else None
        counts["recall"] = counts["tp"] / counts["gold"] if counts["gold"] else None
    empty = [observed for actual, observed in zip(gold, predicted, strict=True) if not _hidden_set(actual)]
    score["queries_without_hidden"] = len(empty)
    score["false_positive_queries_on_empty"] = sum(bool(_hidden_set(row)) for row in empty)
    return score


def paired_hidden_f1(gold, control, candidate, manifest, *, draws=2000):
    by_id = {row["id"]: row for row in manifest}
    strata = defaultdict(list)
    for actual, a, b in zip(gold, control, candidate, strict=True):
        if not actual["id"] == a["id"] == b["id"]:
            raise ValueError("Hidden evaluations must use aligned queries")
        truth, left, right = map(_hidden_set, (actual, a, b))
        stratum = by_id[actual["id"]]["study"]["stratum"]
        strata[stratum].append((len(truth), len(left), len(right), len(left & truth), len(right & truth)))

    def effect(rows):
        gold_count, count_a, count_b, tp_a, tp_b = map(sum, zip(*rows, strict=True))
        score_a = 2 * tp_a / (gold_count + count_a) if gold_count + count_a else 0
        score_b = 2 * tp_b / (gold_count + count_b) if gold_count + count_b else 0
        return score_b - score_a

    rng = random.Random(261203)
    values = sorted(effect([row for part in strata.values() for row in rng.choices(part, k=len(part))])
                    for _ in range(draws))
    return {"difference": effect([row for part in strata.values() for row in part]),
            "ci95": [values[int((len(values) - 1) * p)] for p in (0.025, 0.975)]}
