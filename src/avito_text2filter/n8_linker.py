"""Grounded retrieval of make/model values for the N8 student."""

from collections import Counter, defaultdict
from functools import lru_cache
import re

from .n6 import spelling_key
from .n7 import classify_intent
from .parser import _MAKE, _MODEL, _TOKEN, _Value, _intersects, _key, _v4_scopes
from .study import filter_key

IDENTITY = {_MAKE, _MODEL}
CAP = 32
NEGATED_PREFIX = re.compile(r"(?<!\w)(?:не|кроме|исключая|без)\s+$", re.I)
DEALER = re.compile(r"[а-яёa-z0-9-]+\s+(?:моторс|motors|автосалон)\b", re.I)


def grams(text):
    padded = f"^{text}$"
    return {padded[i:i + 3] for i in range(len(padded) - 2)}


class IdentityIndex:
    def __init__(self, catalog, rows, train=()):
        self.exact = defaultdict(set)
        self.cards = {}
        self.owners = catalog._v4_model_makes
        for row in rows:
            if row["attribute_id"] in IDENTITY and row["value_id"] and row["value_name"]:
                card = _Value(*(row[key] for key in ("attribute_id", "attribute_name", "value_id", "value_name")))
                self.cards[card.attr_id, card.value_id] = card
                self.exact[spelling_key(card.value_name)].add(card)
        additions = defaultdict(Counter)
        known_models = {key for key, cards in self.exact.items() if any(c.attr_id == _MODEL for c in cards)}
        for row in train:
            for field in row["filters"]:
                card = self.cards.get((str(field["attr_id"]), str(field.get("value_id"))))
                spelling = spelling_key(field["evidence"])
                if (card and len(spelling) >= 5 and spelling.isalpha()
                        and (card.attr_id != _MAKE or spelling not in known_models)):
                    additions[spelling][card] += 1
        self.aliases = {term: next(iter(cards)) for term, cards in additions.items()
                        if term not in self.exact and len(cards) == 1 and sum(cards.values()) >= 2}
        self.postings = defaultdict(set)
        self.grams = {term: grams(term) for term in self.exact if len(term) >= 5 and term.isalpha()}
        for term, parts in self.grams.items():
            for part in parts:
                self.postings[part].add(term)

    @lru_cache(maxsize=16384)
    def ranked(self, spelling, fuzzy):
        exact = self.exact.get(spelling, ())
        if exact:
            return tuple((1., row) for row in sorted(exact))
        if not fuzzy:
            return ()
        if spelling in self.aliases:
            return ((.99, self.aliases[spelling]),)
        if len(spelling) < 5 or not spelling.isalpha():
            return ()
        parts = grams(spelling)
        neighbors = {term for part in parts for term in self.postings[part]}
        scores = {}
        for term in sorted(neighbors):
            if abs(len(term) - len(spelling)) > 2:
                continue
            similarity = 2 * len(self.grams[term] & parts) / (len(self.grams[term]) + len(parts))
            if similarity >= .50:
                for card in self.exact[term]:
                    scores[card] = max(similarity, scores.get(card, 0))
        return tuple(sorted(((score, card) for card, score in scores.items()), key=lambda pair: (-pair[0], pair[1])))

    def proposals(self, query, baseline, options, *, fuzzy=False, threshold=.65, margin=.12, trace=None, ranked_spans=None, guarded=False):
        def log(reason):
            if trace is not None:
                trace[reason] += 1

        if classify_intent(query)[0] == "parts":
            log("parts")
            return options
        negatives, parts = _v4_scopes(query)
        blocked = negatives + parts + [row for row in baseline["unresolved"]
                                      if row["reason"] in {"alternative", "negated", "invalid_range", "conflict", "unsupported"}]
        blocked += [row for row in baseline["filters"] if row["attr_id"] not in IDENTITY]
        if guarded:
            blocked.extend({"start": match.start(), "end": match.end()} for match in DEALER.finditer(query))
        tokens = list(_TOKEN.finditer(query))
        found = []
        explicit_makes = set()
        for i, first in enumerate(tokens):
            previous = first
            for last in tokens[i:i + 4]:
                if last is not first and query[previous.end():last.start()].strip(" -‐‑–—.\t"):
                    break
                previous = last
                start, end = first.start(), last.end()
                evidence = query[start:end]
                term = spelling_key(evidence)
                ranked = self.ranked(term, fuzzy)
                if not ranked:
                    continue
                if (_intersects({"start": start, "end": end}, blocked)
                        or guarded and NEGATED_PREFIX.search(query, 0, start)):
                    log("blocked_span")
                    continue
                if term.isdecimal() and (len(term) > 4 or 1900 <= int(term) <= 2100):
                    log("ambiguous_number")
                    continue
                if len(term) < 2:
                    continue
                exact_makes = {card.value_id for score, card in ranked if score == 1. and card.attr_id == _MAKE}
                if len(exact_makes) == 1 and len(term) >= 3 and term.isalpha():
                    explicit_makes.update(exact_makes)
                found.append((start, end, term, ranked))

        additions = []
        for start, end, term, ranked in found:
            by_attr = defaultdict(list)
            for score, card in ranked:
                owner = self.owners.get(_key(card.value_name)) if card.attr_id == _MODEL else None
                if owner and explicit_makes and owner.value_id not in explicit_makes:
                    log("parent_conflict")
                    continue
                anchored = owner is not None and explicit_makes == {owner.value_id}
                if (guarded and card.attr_id == _MODEL and not anchored
                        and any(other.attr_id == _MAKE and confidence == 1.
                                for confidence, other in ranked)):
                    log("same_spelling_make")
                    continue
                if (len(term) < 4 or term.isdecimal()) and not anchored:
                    log("short_code_without_parent")
                    continue
                if score >= threshold:
                    by_attr[card.attr_id].append((score, anchored, card))
            if ranked_spans is not None:
                pool = sorted((entry for candidates in by_attr.values() for entry in candidates),
                              key=lambda x: (-x[1], -x[0], x[2]))[:10]
                ranked_spans.append([card.grounded(query, start, end) for _, _, card in pool])
            for candidates in by_attr.values():
                candidates = sorted(candidates, key=lambda x: (-x[1], -x[0], x[2]))[:10]
                if trace is not None:
                    trace["ranked_values"] += len(candidates)
                top, *rest = candidates
                if rest and top[1] == rest[0][1] and top[0] - rest[0][0] < margin:
                    log("ambiguous_candidates")
                    continue
                score, anchored, card = top
                additions.append((score, anchored, card.grounded(query, start, end)))
        additions.sort(key=lambda t: (-t[0], -t[1], -(t[2]["end"] - t[2]["start"]), filter_key(t[2])))
        dedup = {(filter_key(row), row["start"], row["end"]): row for row in options}
        for _, _, row in additions:
            dedup.setdefault((filter_key(row), row["start"], row["end"]), row)
        log("searched")
        if len(dedup) > CAP:
            log("cap")
        return list(dedup.values())[:CAP]
