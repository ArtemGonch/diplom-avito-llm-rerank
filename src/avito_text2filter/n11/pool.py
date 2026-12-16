"""Generate grounded additions to a frozen parser. No reference labels at inference."""

import re
from collections import Counter, defaultdict
from difflib import SequenceMatcher

from avito_text2filter.n6 import proposals_v6, spelling_key
from avito_text2filter.n8_linker import IdentityIndex
from avito_text2filter.n9 import _parts
from avito_text2filter.parser import _key, _span, _Value
from avito_text2filter.study import filter_key

MAKE, MODEL = "110000", "110001"
FAMILIES = (
    MAKE,
    MODEL,
    "110003",
    "110006",
    "110007",
    "110008",
    "price",
    "164669",
    "110012",
    "2687",
    "110011",
    "633",
)
SOURCES = ("qwen_rule", "number", "category", "v6", "search", "exact", "history", "parent", "typo")
CATEGORIES = {
    "110003": {
        "Внедорожник": r"кроссовер(?:а|ы|ов)?|suv",
        "Универсал": r"уневерсал|wagon|sw",
        "Лифтбек": r"лифтб[еэ]к",
        "Минивэн": r"мини[ -]?в[еэ]н(?:ы|ов)?",
        "Пикап": r"pickup|пикапы",
    },
    "110006": {
        "Бензин": r"бензинов[а-я]+",
        "Дизель": r"дизел(?:ьн[а-я]+|ем|я)?|diesel",
        "Гибрид": r"гибрид(?:н[а-я]+|ы)?|p?hev",
        "Электро": r"электричк[аи]|электрокар(?:ы)?",
    },
    "110007": {"Полный": r"полноприводн[а-я]+|[4аa]wd|xdrive|quattro|4wd"},
    "110008": {
        "Робот": r"робот[еа]?|[аa][мm][тt]|dsg",
        "Автомат": r"автомат[еа]?|[аa][тt]|акпп",
        "Механика": r"механик[ае]|[мm][тt]|мкпп?",
        "Вариатор": r"cvt|вариатор[еа]?",
    },
}
NEG = re.compile(r"\b(?:кроме|исключая|не|без|либо|или)\s*$", re.I)
PRICE = re.compile(
    r"\b(до|за|от|не дороже|не более)\s*([1-9]\d{0,2}(?:[ .\u00a0]?\d{3}){1,2}|[1-9]\d{1,3})(?:\s*(тыс\w*|т\.?\s*р\.?|млн|миллион\w*|руб\w*|р|₽))?(?![\w\d])",
    re.I,
)
YEAR = re.compile(
    r"(?<!\w)(?:19[5-9]\d|20[012]\d)(?![\d])|(?<!\w)(?:0\d|1\d|2[0-6]|[789]\d)\s*г(?:од(?:а|у|ов)?)?\b",
    re.I,
)


def blocked(q, i):
    return bool(NEG.search(q[:i]))


def numeric(q, identity):
    if not re.search(r"пробег|\bкм\b|километр|\bkm\b|взнос|плат[её]ж|месяц|\bмес\b|миль|зарплат", q, re.I):
        for m in PRICE.finditer(q):
            if blocked(q, m.start()) or re.match(r"\s*\d", q[m.end() :]):
                continue
            n = int(re.sub(r"\D", "", m[2]))
            u = (m[3] or "").lower()
            if u.startswith("т") and n < 10000:
                n *= 1000
            elif u.startswith("м") and n < 100:
                n *= 1000000
            if 10000 <= n <= 100000000:
                yield dict(
                    _span(q, *m.span()),
                    attr_id="price",
                    min=n if m[1].lower() in ("за", "от") else None,
                    max=n if m[1].lower() != "от" else None,
                )
    years = list(YEAR.finditer(q))
    if (
        identity
        and len(years) == 1
        and not re.search(
            r"peugeot|пежо|(?:до|от|после|ранее|старше|моложе|с)\s*$", q[: years[0].start()], re.I
        )
    ):
        m = years[0]
        if blocked(q, m.start()) or re.match(r"\s*(?:км|руб|см|тыс|млн|куб|лс)\b", q[m.end() :], re.I):
            return
        y = int(re.match(r"\d+", m[0])[0])
        if y < 100:
            y += 2000 if y <= 26 else 1900
        if y <= 2026:
            yield dict(_span(q, *m.span()), attr_id="164669", min=y, max=y)


def choose(opts, scores, threshold, margin=0.05):
    groups = defaultdict(list)
    for o, s in zip(opts, scores, strict=True):
        groups[o["field"]["attr_id"]].append((s, o))
    result = []
    for group in groups.values():
        group.sort(key=lambda t: -t[0])
        s, o = group[0]
        if s >= threshold and (len(group) == 1 or s - group[1][0] >= margin):
            result.append(o["field"])
    return result


class Pool:
    def __init__(self, cat, rows, history):
        self.cat = cat
        self.idx = IdentityIndex(cat, rows)
        self.patterns = []
        self.names = {}
        titles = {}
        for r in rows:
            a, v, s = r["attribute_id"], r["value_id"], r["value_name"]
            if a in FAMILIES and v:
                self.names[a, v] = s
                titles[a, s] = v
        for a, pairs in CATEGORIES.items():
            for name, expr in pairs.items():
                card = _Value(a, cat._names[a], titles[a, name], name)
                self.patterns.append((re.compile(r"(?<!\w)(?:" + expr + r")(?!\w)", re.I), card))
        aliases = defaultdict(Counter)
        owners = defaultdict(Counter)
        for r in history:
            fields = r["filters"]
            makes = [str(v["value_id"]) for v in fields if v["attr_id"] == MAKE]
            for f in fields:
                if f["attr_id"] not in (MAKE, MODEL):
                    continue
                key = (str(f["attr_id"]), str(f["value_id"]))
                term = spelling_key(f["evidence"])
                if key in self.idx.cards and 3 <= len(term) <= 24 and not term.isdigit():
                    aliases[term, key[0]][key] += 1
                if f["attr_id"] == MODEL and len(makes) == 1:
                    owners[key[1]][makes[0]] += 1
        self.aliases = defaultdict(list)
        for (term, a), counts in aliases.items():
            if len(counts) == 1:
                key, n = counts.most_common(1)[0]
                self.aliases[term].append((self.idx.cards[key], n))
        self.owners = {
            model: self.idx.cards[MAKE, next(iter(makes))]
            for model, makes in owners.items()
            if len(makes) == 1 and sum(makes.values()) >= 2 and (MAKE, next(iter(makes))) in self.idx.cards
        }

    def owner(self, f):
        return self.owners.get(str(f["value_id"])) or self.idx.owners.get(
            _key(self.names.get((MODEL, str(f["value_id"])), ""))
        )

    def options(self, q, base, rules):
        if len(q) > 512 or _parts(q):
            return []
        present = {str(f["attr_id"]): f for f in base}
        identity = bool({MAKE, MODEL} & present.keys())
        unique = {}

        def add(f, src, support=0):
            a = str(f["attr_id"])
            if a in present or a not in FAMILIES or blocked(q, f["start"]) or f["evidence"] == "330365":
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
            o = unique.setdefault(k, dict(field=f, source=src, sources=[], support=0))
            if src not in o["sources"]:
                o["sources"].append(src)
            o["support"] = max(support, o["support"])

        for f in rules:
            add(f, "qwen_rule")
        for f in numeric(q, identity):
            add(f, "number")
        for pat, card in self.patterns:
            for m in pat.finditer(q):
                if len(m[0]) == 2 and not identity:
                    continue
                add(card.grounded(q, *m.span()), "category")
        parsed, v6 = proposals_v6(self.cat, q)
        for f in v6:
            add(f, "v6")
        for f in self.idx.proposals(q, parsed, [], fuzzy=True, threshold=0.6):
            add(f, "search")
        tokens = list(re.finditer(r"[a-zа-яё0-9]+", q, re.I))
        for i, m in enumerate(tokens):
            for end in tokens[i : i + 3]:
                span = (m.start(), end.end())
                term = spelling_key(q[slice(*span)])
                if len(term) < 3 or (
                    term.isdecimal() and (len(term) > 4 or not identity or 1900 <= int(term) <= 2100)
                ):
                    continue
                for card, n in self.aliases[term]:
                    add(card.grounded(q, *span), "history", n)
                cards = self.idx.exact.get(term, ())
                if len(cards) == 1:
                    add(next(iter(cards)).grounded(q, *span), "exact")
                elif not cards and end is m and len(term) >= 5:
                    ranked = self.idx.ranked(term, True)
                    if (
                        ranked
                        and ranked[0][0] >= 0.5
                        and (len(ranked) == 1 or ranked[0][0] - ranked[1][0] >= 0.1)
                    ):
                        add(ranked[0][1].grounded(q, *span), "typo")
        for f in base + [o["field"] for o in unique.values() if o["source"] != "typo"]:
            if f["attr_id"] == MODEL:
                owner = self.owner(f)
                if owner:
                    add(owner.grounded(q, f["start"], f["end"]), "parent")
        opts = list(unique.values())
        for o in opts:
            f = o["field"]
            a = f["attr_id"]
            e = spelling_key(f["evidence"])
            name = spelling_key(self.names.get((a, f.get("value_id")), ""))
            owner = self.owner(f) if a == MODEL else None
            linked = (owner is not None and MAKE in present) or (
                a == MAKE and MODEL in present and bool(self.owner(present[MODEL]))
            )
            o["x"] = (
                [float(a == k) for k in FAMILIES]
                + [float(k in o["sources"]) for k in SOURCES]
                + [
                    len(base) / 4,
                    bool(base),
                    identity,
                    MAKE in present,
                    MODEL in present,
                    len(tokens) / 8,
                    len(e) / 12,
                    e == name,
                    SequenceMatcher(None, e, name).ratio(),
                    e.isdecimal(),
                    e.isalpha(),
                    f["start"] == 0,
                    f["end"] == len(q),
                    bool(linked),
                    min(5, o["support"]) / 5,
                    sum(t["field"]["attr_id"] == a for t in opts) > 1,
                    bool(re.search(r"\bили\b|\bкроме\b|\bне\b", q, re.I)),
                    len(o["sources"]) / 5,
                    bool(owner),
                    len(e) <= 3,
                    bool(re.search(r"\b(?:авто|куплю|машин\w*|купить)\b", q, re.I)),
                ]
            )
        return opts
