"""Last-pass evidence dictionary with a family-level contradiction check."""

from collections import defaultdict

from avito_text2filter.n6 import spelling_key
from avito_text2filter.n8 import close_families
from avito_text2filter.parser import _span, _v4_scopes
from avito_text2filter.study import filter_key

from .extended import Extended
from .pool import MAKE, MODEL, blocked


class Evidence:
    def __init__(self, history, pool):
        self.pool = pool
        seen = defaultdict(set)
        valid = defaultdict(set)
        direct = defaultdict(dict)
        families = close_families({r["query"] for r in history})
        for r in history:
            q = r["query"]
            family = families[q]
            for _, _, t in Extended.spans(q):
                if len(t) < 3 or t.isdigit():
                    continue
                seen[t].add(family)
                for f in r["filters"]:
                    k = filter_key(f)
                    if k[0] not in {MAKE, MODEL, "110003", "110006", "110007", "110008", "633"}:
                        continue
                    valid[t, k].add(family)
                    if spelling_key(f["evidence"]) == t:
                        direct[t][k] = (k[0], k[2])
        self.terms = {
            t: [
                (a, v, len(valid[t, k]) / len(seen[t]))
                for k, (a, v) in pairs.items()
                if len(valid[t, k]) >= 2 and len(valid[t, k]) >= 0.85 * len(seen[t])
            ]
            for t, pairs in direct.items()
        }

    def additions(self, q, b, threshold):
        taken = {f["attr_id"]: f for f in b}
        neg, parts = _v4_scopes(q)
        matches = defaultdict(dict)
        for start, end, t in Extended.spans(q):
            if (
                t not in self.terms
                or blocked(q, start)
                or any(start < f["end"] and end > f["start"] for f in neg + parts)
            ):
                continue
            for a, v, ratio in self.terms[t]:
                if a in taken or ratio < threshold:
                    continue
                f = dict(_span(q, start, end), attr_id=a, value_id=v, value_name=self.pool.names[a, v])
                if a == MODEL and MAKE in taken:
                    owner = self.pool.owner(f)
                    if owner and owner.value_id != taken[MAKE]["value_id"]:
                        continue
                if a == MAKE and MODEL in taken:
                    owner = self.pool.owner(taken[MODEL])
                    if owner and owner.value_id != v:
                        continue
                matches[a][v] = f
        return [next(iter(v.values())) for v in matches.values() if len(v) == 1]
