"""Preserve explicit makes, restrict prefix collisions, and recover model spellings."""

import re
from collections import defaultdict
from n17_frame import OLD, ARCHIVE, read
from run_text2filter_n17 import MAKE, MODEL, spelling_key as sp, explicit
from run_text2filter_n10 import catalog_values
from avito_text2filter import Catalog
from avito_text2filter.n11.extended import Extended
from avito_text2filter.n9 import _parts
from avito_text2filter.parser import _key


def visual(t):
    return sp(t.lower().translate(str.maketrans("авекмнорстух", "abekmhopctyx")))


def phonetic(t):
    t = sp(t)
    for a, b in (
        ("zh", "j"),
        ("kh", "h"),
        ("ch", "c"),
        ("sh", "s"),
        ("ts", "c"),
        ("ya", "a"),
        ("iy", "i"),
        ("ph", "f"),
        ("oo", "u"),
        ("w", "v"),
        ("ck", "k"),
        ("ou", "u"),
        ("qu", "kv"),
        ("x", "ks"),
        ("q", "k"),
        ("c", "k"),
        ("y", "i"),
    ):
        t = t.replace(a, b)
    return re.sub(r"([a-z])\1+", r"\1", t)


def digits(s):
    return re.findall(r"\d", s)


class Repair:
    def __init__(self):
        src = catalog_values(ARCHIVE)
        self.catalog = Catalog(src)
        self.aliases = defaultdict(set)
        self.names = defaultdict(set)
        self.cards = {}
        self.fns = [sp, visual, phonetic]
        for r in src:
            vid = r["value_id"]
            if not vid:
                continue
            if r["attribute_id"] == MAKE:
                self.aliases[vid].add(sp(r["value_name"]))
            if r["attribute_id"] != MODEL:
                continue
            self.cards[vid] = dict(
                attr_id=MODEL, value_id=vid, value_name=r["value_name"]
            )
            for fn in self.fns:
                self.names[fn(r["value_name"])].add(vid)
        for mapping in (
            self.catalog._model_terms,
            self.catalog._v3_terms,
            self.catalog._v4_terms,
        ):
            for entries in mapping.values():
                for term, vs in entries.items():
                    for v in vs:
                        if v.attr_id == MAKE:
                            self.aliases[v.value_id].add(sp(" ".join(term)))
        # Count independent evidence only, not a manufacturer copied from a model.
        aliases = defaultdict(set)
        for r in read(OLD / "history.jsonl"):
            models = [v for v in r["filters"] if v["attr_id"] == MODEL]
            for f in r["filters"]:
                if f["attr_id"] == MAKE and not any(
                    g["start"] < f["end"] and g["end"] > f["start"] for g in models
                ):
                    aliases[f["value_id"], sp(f["evidence"])].add(r["family"])
        for (vid, t), hits in aliases.items():
            if len(hits) >= 2 and len(t) >= 2:
                self.aliases[vid].add(t)

    def stated(self, q, m):
        terms = self.aliases[m["value_id"]]
        if m["value_name"] == "ГАЗ" and sp(m["evidence"]).startswith("gazel"):
            return False
        return any(
            s == m["start"] and e <= m["end"] and t in terms
            for s, e, t in Extended.spans(q)
        )

    def restore(self, q, base, proposal):
        prior = explicit(proposal)
        neutral = set(
            "купить куплю покупка продажа продам обмен обменяю авто автомобили автомобиль машину машина машины машин автосалон автосалоны бу б у b y с пробегом ндс новая новую новый новые".split()
        )
        for m in base:
            if m["attr_id"] != MAKE or not m["start"] or m not in proposal:
                continue
            if not any(
                v["attr_id"] == MODEL
                and v["start"] == m["start"]
                and v["end"] >= m["end"]
                for v in base
            ):
                continue
            prefix = list(q[: m["start"]])
            for f in base:
                if f["end"] <= m["start"]:
                    prefix[f["start"] : f["end"]] = " " * (f["end"] - f["start"])
            if set(
                re.findall("[а-яёa-z]+", "".join(prefix).lower())
            ) <= neutral and not self.stated(q, m):
                return [x for x in proposal if x != m]
        if len(proposal) == len(prior):
            return prior
        m = next(v for v in proposal if v not in prior)
        if self.stated(q, m) or (
            m in base and not any(g["attr_id"] == MODEL for g in base)
        ):
            return proposal
        return prior

    def extra(self, q, fields):
        if (
            _parts(q)
            or len(q) > 512
            or re.search(r"\b(или|без|не|кроме|до|после|от)\b", q, re.I)
        ):
            return fields
        make = [v for v in fields if v["attr_id"] == MAKE]
        if (
            len(make) != 1
            or make[0]["start"] != 0
            or any(v["attr_id"] == MODEL for v in fields)
        ):
            return fields
        m = make[0]
        cand = {}
        for s, e, _ in Extended.spans(q):
            if (
                s < m["end"]
                or q[m["end"] : s].strip(" -")
                or any(v["start"] < e and v["end"] > s for v in fields)
            ):
                continue
            t = q[s:e]
            if sp(t).isdecimal() or len(sp(t)) < 4:
                continue
            ids = {i for fn in self.fns for i in self.names.get(fn(t), ())}
            if len(ids) != 1:
                continue
            v = self.cards[next(iter(ids))]
            if digits(t) != digits(v["value_name"]):
                continue
            owner = self.catalog._v4_model_makes.get(_key(v["value_name"]))
            if owner and owner.value_id != m["value_id"]:
                continue
            if "(" in t and q[e : e + 1] == ")":
                e += 1
            cand[v["value_id"]] = dict(v, evidence=q[s:e], start=s, end=e)
        if len(cand) != 1:
            return fields
        b = fields + list(cand.values())
        mask = list(q)
        for v in b:
            mask[v["start"] : v["end"]] = " " * (v["end"] - v["start"])
        if re.search("[a-zа-яё]", "".join(mask), re.I):
            return fields
        return b

    def adjust(self, q, fs, owners):
        mk = [f for f in fs if f["attr_id"] == MAKE]
        models = [f for f in fs if f["attr_id"] == MODEL]
        m = mk[0] if len(mk) == 1 else None
        if m:
            key = sp(m["evidence"])
            suppress = (
                m["value_name"] == "ГАЗ"
                and key in ("gazel", "gazeli")
                and not re.search(r"\b(газ|gaz)\b", q, re.I)
            ) or (
                m["value_name"] == "ВАЗ (LADA)"
                and key == "niva"
                and not re.search(r"\b(ваз|vaz|лада|lada|жигули|автоваз)\b", q, re.I)
            )
            if suppress:
                return [x for x in fs if x != m]
        if len(models) != 1:
            return fs
        v = models[0]
        if any(
            f["attr_id"] == "110003"
            and (f["start"], f["end"]) == (v["start"], v["end"])
            for f in fs
        ) and not any(g["end"] <= v["start"] or g["start"] >= v["end"] for g in mk):
            return [x for x in fs if x not in mk + models]
        if not m:
            return fs
        mn, vn = m["value_name"], v["value_name"]
        if (
            vn.lower().startswith(mn.lower() + " ")
            and v["start"] == m["start"]
            and v["end"] > m["end"]
        ):
            tail = vn[len(mn) :].strip()
            ids = [
                i
                for i in self.names.get(sp(tail), ())
                if self.cards[i]["value_name"].lower() == tail.lower()
            ]
            t = q[m["end"] : v["end"]].lstrip(" -")
            if len(ids) == 1 and t:
                return [
                    dict(x, **self.cards[ids[0]], start=v["end"] - len(t), evidence=t)
                    if x == v
                    else x
                    for x in fs
                ]
        owner = self.catalog._v4_model_makes.get(_key(vn))
        known = {owners.get(v["value_id"]), getattr(owner, "value_id", None)} - {None}
        if len(known) == 1 and m["value_id"] not in known:
            if (
                v["start"] <= m["start"]
                and m["end"] <= v["end"]
                and not self.stated(q, m)
            ):
                return [x for x in fs if x != m]
            if m["end"] <= v["start"]:
                return [x for x in fs if x != v]
        if (
            not known
            and mn in ("BMW", "Mercedes-Benz", "Lexus")
            and re.fullmatch("[0-9]{3}", vn)
        ):
            return [x for x in fs if x != v]
        return fs

    def stages(self, q, b, p, owners):
        a = self.restore(q, b, p)
        e = self.extra(q, a)
        f = self.adjust(q, e, owners)
        return a, e, f
