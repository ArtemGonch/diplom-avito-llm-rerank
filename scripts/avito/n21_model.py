"""Recover a missing model immediately following a known, compatible make."""

import re
from collections import Counter, defaultdict

from n18_model import MAKE, MODEL, OLD, Extended, _key, _parts, read, sp, visual


class Recovery:
    def __init__(self, repair, owners):
        self.repair = repair
        self.owners = owners
        self.names = defaultdict(set)
        for card in repair.cards.values():
            for fn in (sp, visual):
                self.names[fn(card["value_name"])].add(card["value_id"])
        for mapping in (
            repair.catalog._model_terms,
            repair.catalog._v3_terms,
            repair.catalog._v4_terms,
        ):
            for entries in mapping.values():
                for term, values in entries.items():
                    for v in values:
                        if v.attr_id == MODEL:
                            for fn in (sp, visual):
                                self.names[fn(" ".join(term))].add(v.value_id)

        support = Counter()
        for row in read(OLD / "history.jsonl"):
            if row.get("intent") == "parts":
                continue
            for field in row["filters"]:
                if field["attr_id"] != MODEL:
                    continue
                term = sp(field["evidence"])
                vid = field["value_id"]
                if len(term) >= 3 and not term.isdigit() and vid in repair.cards:
                    support[term, vid] += 1
        for (term, vid), count in support.items():
            if count >= 2:
                self.names[term].add(vid)

    def extra(self, query, fields):
        if (
            not fields
            or _parts(query)
            or len(query) > 512
            or re.search(r"\b(или|без|не|кроме|до|после|от)\b", query, re.I)
        ):
            return fields
        makes = [f for f in fields if f["attr_id"] == MAKE]
        if len(makes) != 1 or any(f["attr_id"] == MODEL for f in fields):
            return fields
        make = makes[0]
        candidates = {}
        longest = 0
        for start, end, term in Extended.spans(query):
            if (
                len(term) < 3
                or term.isdigit()
                or any(f["start"] < end and f["end"] > start for f in fields)
                or start < make["end"]
                or query[make["end"] : start].strip(" -")
            ):
                continue
            text = query[start:end]
            ids = {i for fn in (sp, visual) for i in self.names.get(fn(text), ())}
            if ids:
                # Even an ambiguous longer spelling rules out a shorter model.
                longest = max(longest, end)
            if len(ids) != 1:
                continue
            vid = next(iter(ids))
            card = self.repair.cards[vid]
            owner = self.repair.catalog._v4_model_makes.get(_key(card["value_name"]))
            known = {self.owners.get(vid), getattr(owner, "value_id", None)} - {None}
            if known != {make["value_id"]}:
                continue
            candidates[vid] = dict(card, evidence=text, start=start, end=end)
        if len(candidates) == 1:
            result = next(iter(candidates.values()))
            if result["end"] == longest:
                return fields + [result]
        return fields
