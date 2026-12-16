"""Compile a small, bounded subset of model-proposed rules. No eval or model at runtime."""

import re
from collections import Counter, defaultdict

import regex

from avito_text2filter.study import filter_key

FLAGS = {"used": r"бу|б/у|с пробегом", "exchange": r"обмен\w*", "damaged": r"бит(ый|ые|ая|ое|ую)|после дтп"}
LIMITS = {
    "164669": (1885, 2027),
    "110011": (1, 2500),
    "price": (1, 1e9),
    "110012": (0.1, 12),
    "2687": (0, 2e6),
}
CAPTURES = (r"([0-9]{1,6})", r"([0-9]{1,2}[.,][0-9])")


def norm(s):
    return s.lower().replace("ё", "е")


def compile_rule(row, catalog):
    text = norm(row["text"]).strip()
    a = row["attr_id"]
    v = row["value"]
    if not text or len(text) > 80 or text == "330365" or row["kind"] not in ("alias", "pattern"):
        raise ValueError("text")
    if a in ("city", "region"):
        ids = catalog.get((a, norm(v)), set())
        if len(ids) != 1:
            raise ValueError("geo")
        out = {"type": a, "value": next(iter(ids))}
    elif a in FLAGS:
        if v != "yes":
            raise ValueError("flag")
        out = {"type": a, "value": v}
    elif a in LIMITS:
        if (
            row["kind"] != "pattern"
            or v != "$1"
            or sum(text.count(c) for c in CAPTURES) != 1
            or row.get("op", "eq") not in ("eq", "min", "max")
            or row.get("scale", 1) not in (1, 1000, 1000000)
        ):
            raise ValueError("numeric")
        out = {"attr_id": a}
    else:
        ids = catalog.get((a, norm(v)), set())
        if len(ids) != 1 or a == "110002":
            raise ValueError("catalog")
        out = {"attr_id": a, "value_id": next(iter(ids)), "value_name": v}
    if row["kind"] == "alias":
        expr = re.escape(text)
    else:
        check = text
        if a in LIMITS:
            for c in CAPTURES:
                check = check.replace(c, "0")
        check = re.sub(r"\[[а-яa-z0-9 -]{1,10}\]", "x", check)
        if (
            not re.fullmatch(r"(?:[а-яa-z0-9 /-]\??)+", check)
            or check.count("?") > 3
            or len(check) <= 2 * check.count("?")
        ):
            raise ValueError("syntax")
        expr = text
    try:
        rx = regex.compile(r"(?<!\w)(?:" + expr + r")(?!\w)")
    except regex.error as e:
        raise ValueError("syntax") from e
    return row, rx, out


def matches(rule, query):
    row, rx, out = rule
    a = row["attr_id"]
    q = norm(query)
    if len(q) > 512:
        return
    if row["kind"] == "alias" and norm(row["text"]).strip() not in q:
        return
    try:
        found = list(rx.finditer(q, timeout=0.01))
    except TimeoutError:
        return
    for m in found:
        lo, hi = m.span()
        if m[0] == "330365" or re.search(r"\b(не|без|кроме|исключая)\s*$", q[:lo]):
            continue
        item = dict(out, start=lo, end=hi, evidence=query[lo:hi])
        if a in LIMITS:
            if a == "110012" and re.match(r"\s*(м|метр\w*|тыс\w*|млн|км)\b", q[hi:]):
                continue
            n = round(float(m[1].replace(",", ".")) * row.get("scale", 1), 5)
            if not LIMITS[a][0] <= n <= LIMITS[a][1]:
                continue
            op = row.get("op", "eq")
            item.update(min=n if op != "max" else None, max=n if op != "min" else None)
        yield item


def key(v):
    return (v["type"], v["value"]) if "type" in v else filter_key(v)


def select(proposals, catalog, history):
    stats = Counter()
    seen = set()
    gold = []
    for r in history:
        targets = set(map(filter_key, r["filters"])) | set(r.get("geo_targets", ()))
        for u in r["unresolved"]:
            for flag, pat in FLAGS.items():
                if re.fullmatch(pat, norm(u["evidence"])):
                    targets.add((flag, "yes"))
        gold.append((r["query"], r["family"], targets))
    for p in proposals:
        stats["proposed"] += 1
        identifier = tuple(sorted((k, v) for k, v in p.items() if k != "evidence"))
        if identifier in seen:
            stats["duplicate"] += 1
            continue
        seen.add(identifier)
        try:
            rule = compile_rule(p, catalog)
        except ValueError as e:
            stats[str(e)] += 1
            continue
        hits = set()
        for q, family, targets in gold:
            found = set(map(key, matches(rule, q)))
            if found - targets:
                stats["conflict"] += 1
                break
            if found:
                hits.add(family)
        else:
            if len(hits) >= 2:
                stats["accepted"] += 1
                yield dict(p, support=len(hits))
            else:
                stats["insufficient"] += 1
    yield {"stats": stats}


class Engine:
    def __init__(self, rules, catalog):
        self.rules = [compile_rule(p, catalog) for p in rules]
        self.fired = Counter()

    def __call__(self, q):
        by_attr = defaultdict(dict)
        for i, rule in enumerate(self.rules):
            for v in matches(rule, q):
                k = key(v)
                by_attr[k[0]][k] = v
                self.fired[i] += 1
        result = {"filters": [], "extra": []}
        for values in by_attr.values():
            if len(values) == 1:
                v = next(iter(values.values()))
                result["extra" if "type" in v else "filters"].append(v)
        return result
