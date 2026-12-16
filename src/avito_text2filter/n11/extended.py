"""Larger retrieval pool for a second independently trained verifier."""

import re
from collections import Counter, defaultdict
from difflib import SequenceMatcher

from avito_text2filter.n6 import _LAYOUT, spelling_key
from avito_text2filter.n9 import _parts
from avito_text2filter.parser import _edits, _key, _one_edit, _v4_scopes
from avito_text2filter.study import filter_key

from .pool import FAMILIES, MAKE, MODEL, SOURCES, Pool, blocked


def phonetic(t):
    t = t.replace("zh", "j").replace("ya", "a").replace("kh", "h").replace("sh", "s").replace("ch", "c")
    return re.sub(r"(.)\1+", r"\1", t.translate(str.maketrans("ywceq", "ivkik")))


class Extended(Pool):
    def __init__(self, cat, rows, history):
        super().__init__(cat, rows, history)
        self.forms = defaultdict(set)
        self.phon = defaultdict(set)
        self.edit = defaultdict(set)
        self.seen = Counter()
        self.support = Counter()
        self.freq = Counter()
        self.link = defaultdict(set)
        for mapping in (cat._model_terms, cat._v3_terms, cat._v4_terms):
            for entries in mapping.values():
                for term, values in entries.items():
                    key = spelling_key(" ".join(term))
                    if len(key) >= 2:
                        self.forms[key].update(v for v in values if v.attr_id in (MAKE, MODEL))
        for r in history:
            terms = {t for _, _, t in self.spans(r["query"])}
            self.seen.update(terms)
            for key in {filter_key(v) for v in r["filters"]}:
                self.freq[key] += 1
                for t in terms:
                    self.support[t, key] += 1
            makes = {str(v["value_id"]) for v in r["filters"] if v["attr_id"] == MAKE}
            for f in r["filters"]:
                if f["attr_id"] not in (MAKE, MODEL):
                    continue
                card = self.idx.cards.get((f["attr_id"], str(f["value_id"])))
                t = spelling_key(f["evidence"])
                if card and len(t) >= 2:
                    self.forms[t].add(card)
                if f["attr_id"] == MODEL and len(makes) == 1:
                    self.link[str(f["value_id"])].update(makes)
        for t, vs in self.forms.items():
            if not vs or len(t) < 5 or not t.isalpha():
                continue
            self.phon[phonetic(t)].update(vs)
            for deletion in _edits(t):
                self.edit[deletion].add(t)
            self.edit[t].add(t)

    @staticmethod
    def spans(q):
        tokens = list(re.finditer(r"[a-zа-яё0-9\[\]]+", q, re.I))
        for i, m in enumerate(tokens):
            for end in tokens[i : i + 4]:
                t = spelling_key(q[m.start() : end.end()])
                if 2 <= len(t) <= 30:
                    yield m.start(), end.end(), t

    def owner(self, f):
        k = str(f["value_id"])
        official = self.idx.owners.get(_key(self.names.get((MODEL, k), "")))
        if official:
            return official
        links = self.link.get(k, ())
        if len(links) == 1:
            return self.idx.cards.get((MAKE, next(iter(links))))
        return None

    def options(self, q, base, rules):
        if len(q) > 512 or _parts(q):
            return []
        old = super().options(q, base, rules)
        unique = {filter_key(o["field"]): o for o in old}
        more = defaultdict(set)
        present = {str(f["attr_id"]): f for f in base}
        neg, parts = _v4_scopes(q)

        def add(f, src):
            a = f["attr_id"]
            if (
                a in present
                or blocked(q, f["start"])
                or any(f["start"] < u["end"] and f["end"] > u["start"] for u in neg + parts)
            ):
                return
            if a == MODEL and MAKE in present:
                owner = self.owner(f)
                if owner and owner.value_id != present[MAKE]["value_id"]:
                    return
            if a == MAKE and MODEL in present:
                owner = self.owner(present[MODEL])
                if owner and owner.value_id != f["value_id"]:
                    return
            k = filter_key(f)
            more[k].add(src)
            if k not in unique:
                e = spelling_key(f["evidence"])
                name = spelling_key(f["value_name"])
                x = (
                    [float(a == tag) for tag in FAMILIES]
                    + [0] * len(SOURCES)
                    + [
                        len(base) / 4,
                        bool(base),
                        bool({MAKE, MODEL} & present.keys()),
                        MAKE in present,
                        MODEL in present,
                        len(q.split()) / 8,
                        len(e) / 12,
                        e == name,
                        SequenceMatcher(None, e, name).ratio(),
                        e.isdecimal(),
                        e.isalpha(),
                        f["start"] == 0,
                        f["end"] == len(q),
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        len(e) <= 3,
                        0,
                    ]
                )
                unique[k] = dict(field=f, source=src, sources=[src], support=0, x=x)

        for start, end, t in self.spans(q):
            if t.isdecimal() and (len(t) > 4 or 1900 <= int(t) <= 2100):
                continue

            def insert(cards, src, lo=start, hi=end):
                if len(cards) <= 4:
                    for card in sorted(cards):
                        add(card.grounded(q, lo, hi), src)

            insert(self.forms.get(t, ()), "alias")
            flipped = spelling_key(q[start:end].lower().translate(_LAYOUT))
            if len(flipped) >= 4:
                insert(self.forms.get(flipped, ()), "keyboard")
            if len(t) >= 5 and t.isalpha() and not self.forms.get(t):
                insert(self.phon.get(phonetic(t), ()), "phonetic")
                close = {u for d in [t, *_edits(t)] for u in self.edit.get(d, ()) if _one_edit(t, u)}
                insert({v for u in close for v in self.forms[u]}, "edit")
        for f in base + [o["field"] for o in unique.values()]:
            if f["attr_id"] == MODEL:
                owner = self.owner(f)
                if owner:
                    add(owner.grounded(q, f["start"], f["end"]), "owner")
        opts = list(unique.values())
        for k, o in unique.items():
            f = o["field"]
            t = spelling_key(f["evidence"])
            n = self.seen[t]
            pos = self.support[t, k]
            owner = self.owner(f) if f["attr_id"] == MODEL else None
            linked = bool(owner and owner.value_id == present.get(MAKE, {}).get("value_id"))
            overlap = [v for v in base if f["start"] < v["end"] and f["end"] > v["start"]]
            o["x"] += [int(v in more[k]) for v in ("alias", "keyboard", "phonetic", "edit", "owner")] + [
                min(n, 10) / 10,
                min(pos, 10) / 10,
                pos / max(n, 1),
                pos >= 2 and n == pos,
                n > 0 and not pos,
                min(self.freq[k], 20) / 20,
                len(self.forms.get(t, ())) / 5,
                linked,
                bool(owner),
                len(self.link.get(f.get("value_id"), ())) == 1,
                any(v["attr_id"] == MODEL for v in overlap),
                any(v["attr_id"] == MAKE for v in overlap),
                bool(overlap),
                len(opts) / 10,
                len(t) / max(len(spelling_key(q)), 1),
                any(v is not o and v["field"]["attr_id"] == f["attr_id"] for v in opts),
                bool(re.search(r"\b(мотор|двигатель|двс|коробк\w*)\b", q, re.I)),
                bool(re.search(r"\b(куплю|купить|авто|пробег\w*|год\w*)\b", q, re.I)),
            ]
        return opts
