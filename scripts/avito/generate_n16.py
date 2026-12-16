"""Reproduce the Astra-generated expanded rules from private N16 inputs."""

from bisect import bisect_right
from collections import defaultdict, Counter
import csv
from difflib import SequenceMatcher
import io
import json
from pathlib import Path
import re
import sys
from zipfile import ZipFile

homoglyphs = ("aа", "cс", "eе", "oо", "pр", "xх", "yу", "kк", "mм", "tт", "bв", "hн")
fold = {c: f"[{pair}]" for pair in homoglyphs for c in pair}


def flex(t):
    t = re.sub(r"[-\s]+", " ", t)
    t = re.sub(r"(?<=[a-zа-я])(?=\d)|(?<=\d)(?=[a-zа-я])", " ", t)
    words = ["".join(fold.get(c, c) for c in w) for w in t.split()]
    return ("[ -]?" if len(words) <= 4 else "[ -]").join(words)


HERE = Path(__file__).resolve().parents[2] / "reports/text2filter_n16"
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "src"))
from avito_text2filter.n10.rules import (
    compile_rule,
    matches,
    key,
    norm,
    LIMITS,
    CAPTURES,
)

N, D = CAPTURES
MAKE, MODEL, YEAR, VOL, PRICE, KM, HP = (
    "110000",
    "110001",
    "164669",
    "110012",
    "price",
    "2687",
    "110011",
)
MAIN = {
    MAKE,
    MODEL,
    "110003",
    "110005",
    "110006",
    "110007",
    "110008",
    "110010",
    "633",
    *LIMITS,
}


def read(name):
    with (HERE / (name + ".jsonl")).open(encoding="utf-8") as f:
        yield from map(json.loads, f)


def write(name, proposals):
    with (HERE / (name + ".jsonl")).open("w", encoding="utf-8") as out:
        for p in proposals:
            print(json.dumps(p, ensure_ascii=False), file=out)


def catalog():
    names = {}
    lookup = defaultdict(set)
    with ZipFile(REPO / "data/text2filter/text_queries_filters.zip") as archive:
        with archive.open("attribute_values.csv") as raw:
            for r in csv.DictReader(io.TextIOWrapper(raw, encoding="utf-8")):
                a, v, vid = r["attribute_id"], r["value_name"], r["value_id"]
                if a in MAIN and a not in LIMITS:
                    names[a, vid] = v
                    lookup[a, norm(v)].add(vid)
    return names, lookup


def difference(left, right):
    """Combine close transliterations or inflections of an observed name."""
    if min(len(left), len(right)) < 3 or abs(len(left) - len(right)) > 2:
        return
    if not re.fullmatch("[a-zа-я0-9 -]+", left + right):
        return
    pieces, edits = [], 0
    for how, i, j, k, l in SequenceMatcher(
        None, left, right, autojunk=False
    ).get_opcodes():
        x, y = left[i:j], right[k:l]
        if how == "equal":
            pieces.append(x)
            continue
        if max(len(x), len(y)) > 1 or any(c.isdigit() for c in x + y):
            return
        edits += 1
        if not (x and y):
            pieces.append((x or y) + "?")
        elif "-" not in x + y:
            pieces.append("[" + "".join(sorted(x + y)) + "]")
        else:
            pieces.append("[ -]")
    if edits == 1 or (edits == 2 and max(len(left), len(right)) >= 5):
        return "".join(pieces)


def numeric(a, k):
    """Use only the original span or simple unit-aware rewrites."""
    t = norm(k["evidence"]).strip(" .")
    lo, hi = k.get("min"), k.get("max")
    if lo is None and hi is None or lo and hi and lo != hi:
        return
    op = "max" if lo is None else "min" if hi is None else "eq"
    val = float(hi if lo is None else lo)
    for m in re.finditer(r"\d+[.,]\d|\d+", t):
        amount = float(m[0].replace(",", "."))
        cap = D if not amount.is_integer() or "." in m[0] or "," in m[0] else N
        before, after = t[: m.start()], t[m.end() :]
        for scale in (1, 1000, 1000000):
            if round(amount * scale, 4) == val and (
                before or after or a in {YEAR, VOL}
            ):
                yield before + cap + after, scale, op
        if a == PRICE and amount == val and m[0].endswith("000"):
            yield before + N + "000" + after, 1000, op


def word_shapes(word):
    """Neighbouring model codes, model names, generations or years."""
    if re.fullmatch(r"19\d\d|20[0-2]\d", word):
        yield "[12][90][0-9][0-9]"
        return
    if word.isdigit():
        if 1 <= len(word) <= 5:
            yield "[0-9]" * len(word)
        if re.fullmatch(r"21\d\d\d?", word):
            yield "21[0-9][0-9][0-9]?"
        return
    if len(word) <= 8:
        shape = "".join(
            "[a-z]"
            if c.isascii() and c.isalpha()
            else "[а-я]"
            if "а" <= c <= "я"
            else "[0-9]"
            if c.isdigit()
            else c
            for c in word
        )
        yield shape
        if re.fullmatch(r"[a-zа-я]{1,3}\d+[a-zа-я]?", word):
            yield re.sub("[0-9]", "[0-9]", word)
        if len(word) >= 4 and word.isalpha():
            # Distinct model series sharing the initial, e.g. BMW X or Audi Q.
            yield word[:1] + shape[len("[a-z]") :]
    yield word


def neighbours(q, k):
    left, right = q[: k["start"]], q[k["end"] :]
    prev = re.search(r"(?<!\w)([a-zа-я0-9]+)([ -])$", left)
    nxt = re.match(r"([ -])([a-zа-я0-9]+)(?!\w)", right)
    if prev:
        for shape in word_shapes(prev[1]):
            yield shape + prev[2], ""
    if nxt:
        for shape in word_shapes(nxt[2]):
            yield "", nxt[1] + shape


def teachers(names, lexemes):
    """Use only train predictions to prioritize plausible variants of known aliases."""
    votes = defaultdict(Counter)
    pairs = [
        ("train_qwen", "filters"),
        ("train_predictions", "filters"),
        ("train_cpu", "combined"),
        ("train_base", "current"),
    ]
    for filename, col in pairs:
        for row in read(filename):
            preds = row[col] if col != "combined" else row[col]["filters"]
            for f in preds:
                a = f["attr_id"]
                v = names.get((a, f.get("value_id")))
                t = norm(f.get("evidence", "")).strip()
                if (a, v) in lexemes and 3 <= len(t) <= 32 and not t.isdigit():
                    votes[a, v, t][filename] += 1
    for (a, v, t), counts in votes.items():
        if len(counts) >= 2 and max(counts.values()) >= 2:
            yield a, v, t


def generate(history, names):
    proposals = {}
    evidence = defaultdict(dict)
    contexts = defaultdict(set)
    extras = []

    def add(a, v, t, i, scale=1, op="eq", kind=None):
        t = norm(t).strip()
        if not 2 <= len(t) <= 80 or t == "330365":
            return
        if kind is None:
            kind = "pattern" if a in LIMITS or "[" in t or "?" in t else "alias"
        proposals.setdefault(
            (kind, t, a, v, scale, op),
            dict(kind=kind, text=t, attr_id=a, value=v, scale=scale, op=op, evidence=i),
        )

    for i, r in enumerate(history):
        q = norm(r["query"])
        for k in r["filters"]:
            a = k["attr_id"]
            if a in LIMITS:
                parts = list(numeric(a, k))
                v = "$1"
            else:
                v = names.get((a, k.get("value_id")))
                if not v:
                    continue
                t = norm(k["evidence"]).strip()
                if len(t) < 2 or t.isdigit() and len(t) < 3:
                    continue
                evidence[a, v].setdefault(t, i)
                parts = [(t, 1, "eq")]
            for t, scale, op in parts:
                add(a, v, t, i, scale, op)
                if a in LIMITS and t not in CAPTURES:
                    if " " in t:
                        add(a, v, t.replace(" ", " ?"), i, scale, op)
                    continue
                if len(t) > 26:
                    continue
                for pre, post in neighbours(q, k):
                    contexts[a, v, pre + t + post, scale, op].add(i)

    for (a, v, t, scale, op), ids in contexts.items():
        if len(ids) >= 2:
            add(a, v, t, min(ids), scale, op)

    for p in read("astra"):
        a, v = p["attr_id"], p["value"]
        if a not in MAIN:
            extras.append(p)
        elif a in LIMITS or (a, v) in evidence:
            add(a, v, p["text"], p["evidence"], p["scale"], p["op"], p["kind"])
    vocab = defaultdict(set)
    for a, v, t in teachers(names, evidence):
        vocab[a, v].add(t)
    for (a, v), ts in evidence.items():
        for t, i in ts.items():
            add(a, v, flex(t), i)
            for s in sorted(set(ts) | vocab[a, v] | {norm(v)}):
                if s != t:
                    new = difference(t, s)
                    if new:
                        add(a, v, new, i)
    return list(proposals.values()), extras


class MatchIndex:
    """Search one train-only buffer, then replay each hit with the actual validator."""

    def __init__(self, history):
        self.history = history
        self.gold = [{key(v) for v in r["filters"]} for r in history]
        self.starts, lines, offset = [], [], 0
        for r in history:
            q = norm(r["query"])
            self.starts.append(offset)
            lines.append(q)
            offset += len(q) + 1
        self.text = "\n".join(lines)

    def evaluate(self, rule):
        row, rx, out = rule
        found = {
            bisect_right(self.starts, m.start()) - 1 for m in rx.finditer(self.text)
        }
        tp, fp, families = set(), set(), set()
        for i in found:
            r = self.history[i]
            for k in set(map(key, matches(rule, r["query"]))):
                if k in self.gold[i]:
                    families.add(r["family"])
                    tp.add((i, k))
                else:
                    fp.add((i, k))
        return len(families), tp, fp


def evaluate():
    names, values = catalog()
    h = list(read("history"))
    proposed, extras = generate(h, names)
    print("Generated", len(proposed), flush=True)
    stats = Counter()
    ix = MatchIndex(h)
    for p in proposed:
        try:
            rule = compile_rule(p, values)
        except ValueError as exc:
            stats[str(exc)] += 1
            continue
        support, tp, fp = ix.evaluate(rule)
        if support < 2:
            stats["insufficient"] += 1
            continue
        yield p, support, tp, fp
    print("Discarded", stats)


def compact(entries):
    # Keep one representative for equivalent histories. Prefer small spelling
    # families to an exact alias, and a short local cue to a long memorized span.
    def score(p):
        t = p["text"]
        generic = sum(t.count(c) for c in ("[a-z]", "[а-я]", "[0-9]"))
        return (generic, t.count(" "), -min(t.count("[") + t.count("?"), 3), len(t), t)

    best = {}
    for p, support, tp, fp in entries:
        k = frozenset(tp), frozenset(fp)
        if k not in best or score(p) < score(best[k][0]):
            best[k] = (p, support, tp, fp)
    return list(best.values())


def report(entries):
    hit, miss = set(), set()
    for p, support, tp, fp in entries:
        hit.update(tp)
        miss.update(fp)
    print(
        "Rules",
        len(entries),
        "train TP,FP",
        len(hit),
        len(miss),
        "by attr",
        Counter(k[0] for i, k in hit),
    )


def acceptable(p, support, tp, fp):
    if support < 3 or len(tp) * 100 < 92 * (len(tp) + len(fp)):
        return False
    if p["value"] == "$1":
        return p["text"] not in CAPTURES
    return len(p["text"]) > 1


def run():
    import os

    os.umask(0o077)
    pool = list(evaluate())
    fixed = compact(x for x in pool if not x[3])
    relaxed = compact(x for x in pool if acceptable(*x))
    for name, rows in [
        (
            "expanded",
            [p for p, *_ in fixed]
            + [p for p in read("astra") if p["attr_id"] not in MAIN],
        ),
        ("relaxed_accepted", [dict(p, support=s) for p, s, _, _ in relaxed]),
    ]:
        path = HERE / (name + ".jsonl")
        if path.exists():
            if list(read(name)) != rows:
                raise ValueError("Mismatch: " + name)
        else:
            write(name, rows)
        print(name, len(rows))


if __name__ == "__main__":
    run()
