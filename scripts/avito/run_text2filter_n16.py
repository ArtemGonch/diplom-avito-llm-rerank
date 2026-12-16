"""Frozen offline Astra vs Qwen rule-generation comparison for Text2Filter."""

import os, sys, random
from bisect import bisect_right
from collections import defaultdict, Counter
from pathlib import Path
from time import perf_counter
from prepare_n16 import (
    D,
    P,
    ARCHIVE,
    read,
    atomic_rows,
    fingerprint,
    write_json,
    train_rows,
    SEED,
    read_frequencies,
    close_families,
)
from run_text2filter_n10 import read_json, filter_key, catalog_values, Engine, norm
from avito_text2filter.n10.rules import compile_rule, matches
from avito_text2filter.study import latency_summary


def merge(base, extra):
    present = {v["attr_id"] for v in base}
    return base + [f for f in extra if f["attr_id"] not in present]


def validate_split(history, holdout):
    if {r["family"] for r in history} & set(holdout):
        raise ValueError("family overlap")


def strict(rows, catalog, history):
    # Prefilter matches across newline-separated queries, validate hits with original engine.
    starts = []
    parts = []
    length = 0
    gold = []
    for r in history:
        starts.append(length)
        s = norm(r["query"]) + "\n"
        parts.append(s)
        length += len(s)
        gold.append(set(map(filter_key, r["filters"])))
    text = "".join(parts)
    stats = Counter()
    seen = set()
    accepted = []
    for p in rows:
        stats["proposed"] += 1
        identifier = tuple(sorted((k, v) for k, v in p.items() if k != "evidence"))
        if identifier in seen:
            stats["duplicate"] += 1
            continue
        seen.add(identifier)
        try:
            rule = compile_rule(p, catalog)
        except ValueError as exc:
            stats[str(exc)] += 1
            continue
        hits = set()
        for i in sorted(
            {bisect_right(starts, m.start()) - 1 for m in rule[1].finditer(text)}
        ):
            r = history[i]
            found = set(map(filter_key, matches(rule, r["query"])))
            if found - gold[i]:
                stats["conflict"] += 1
                break
            if found:
                hits.add(r["family"])
        else:
            if len(hits) >= 2:
                accepted.append(dict(p, support=len(hits)))
                stats["accepted"] += 1
            else:
                stats["insufficient"] += 1
    return accepted + [dict(stats=stats)]


def catalog():
    cat = defaultdict(set)
    for r in catalog_values(ARCHIVE):
        if r["value_id"]:
            cat[r["attribute_id"], norm(r["value_name"])].add(r["value_id"])
    return cat


def main_fields(path):
    return [v for v in read(path) if v["attr_id"].isdigit() or v["attr_id"] == "price"]


def fit(name):
    if (D / f"{name}_seal.json").exists():
        raise ValueError("already frozen")
    design = read_json(D / "design.json")
    if any(fingerprint(D / k) != v for k, v in design["hashes"].items()):
        raise ValueError("panel")
    hist = list(read(D / "history.jsonl")) if name == "expanded" else train_rows(P)
    manifest = list(read(D / "test_manifest.jsonl"))
    families = close_families(
        set(read_frequencies(ARCHIVE)) | {r["query"] for r in hist}
    )
    validate_split(
        [dict(family=families[r["query"]]) for r in hist],
        [families[r["query"]] for r in manifest],
    )
    source = P / "rules_qwen.jsonl" if name == "qwen" else D / f"{name}.jsonl"
    proposals = main_fields(source)
    chosen = strict(proposals, catalog(), hist)
    stats = chosen.pop()["stats"]
    if name == "qwen" and chosen != main_fields(P / "accepted.jsonl"):
        raise ValueError("N10 mismatch")
    dest = D / f"{name}_accepted.jsonl"
    atomic_rows(dest, chosen)
    state = dict(
        rows=len(hist),
        stats=stats,
        counts=Counter(r["kind"] for r in chosen),
        source=fingerprint(source),
        accepted=fingerprint(dest),
        design=fingerprint(D / "design.json"),
    )
    write_json(D / f"{name}_seal.json", state)
    print(name, state, flush=True)


def engines(name, cat):
    rows = list(read(D / f"{name}_accepted.jsonl"))
    return {
        k: Engine([r for r in rows if k == "both" or r["kind"] == k], cat)
        for k in ("alias", "pattern", "both")
    }


def predict(name):
    from predict_n14 import Final

    seal = read_json(D / f"{name}_seal.json")
    if seal["accepted"] != fingerprint(D / f"{name}_accepted.jsonl"):
        raise ValueError("changed rules")
    if (D / f"{name}_fixed.json").exists():
        raise ValueError("predictions already fixed")
    variants = engines(name, catalog())
    queries = list(read(D / "test_manifest.jsonl"))
    seen = {r["query"] for r in queries}
    base = {r["query"]: r for r in read(P / "base.jsonl") if r["query"] in seen}
    old = (
        {r["query"]: r for r in read(P / "cpu.jsonl") if r["query"] in seen}
        if name == "qwen"
        else {}
    )
    runtime = Final()
    runtime.candidate.rt.rules = variants["both"]

    def predict_row(q):
        b = base[q]
        rules = {k: fn(q)["filters"] for k, fn in variants.items()}
        if name == "qwen":
            for k, ref in [
                ("alias", "dictionary"),
                ("pattern", "patterns"),
                ("both", "combined"),
            ]:
                assert set(map(filter_key, rules[k])) == set(
                    map(filter_key, old[q][ref]["filters"])
                )
        out = dict(v3=b["v3"], current=b["current"], **rules)
        for src in ("v3", "current"):
            for k, v in rules.items():
                out[src + "_" + k] = merge(b[src], v)
        out["cascade"] = runtime.predict(q)
        return out

    path = D / f"{name}_pred.jsonl"
    atomic_rows(
        path,
        (
            dict(id=r["id"], query=r["query"], pred=predict_row(r["query"]))
            for r in queries
        ),
    )
    counts = read_frequencies(ARCHIVE)
    qs = random.Random(SEED).choices(
        list(counts), weights=list(counts.values()), k=1100
    )
    times = defaultdict(list)
    for i, q in enumerate(qs):
        funcs = [("both", variants["both"]), ("cascade", runtime.predict)]
        for k, fn in funcs[:: 1 if i % 2 else -1]:
            start = perf_counter()
            fn(q)
            ms = (perf_counter() - start) * 1000
            if i >= 100:
                times[k].append(ms)
    stats = {
        k: dict(latency_summary(v), n=len(v), over40=sum(t > 40 for t in v))
        for k, v in times.items()
    }
    write_json(
        D / f"{name}_fixed.json",
        dict(
            timing=stats,
            pred=fingerprint(path),
            seal=fingerprint(D / f"{name}_seal.json"),
            code=fingerprint(Path(__file__)),
        ),
    )
    print(name, stats)


if __name__ == "__main__":
    os.umask(0o077)
    {"fit": fit, "predict": predict}[sys.argv[1]](sys.argv[2])
