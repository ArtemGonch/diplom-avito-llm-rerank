"""Reproducible Text2Filter comparison for the December meeting."""

import argparse
import random
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path

from audit_text2filter_population import read_frequencies
from n10_qwen import REVISION, read
from run_text2filter_n7 import ROOT, catalog_values, fingerprint, work_packet
from run_text2filter_n9 import exclusions, read_json, read_rows, write_json
from text2filter_n6_reference import atomic_rows
from text2filter_n7_audit import (
    canonicalize,
    catalog_ids,
    filter_key,
    index,
    validated,
    years_from_catalog,
)

from avito_text2filter.n8 import close_families
from avito_text2filter.n9_eval import make_panel, sample_panel
from avito_text2filter.n10.baseline import benchmark
from avito_text2filter.n10.geo import Gazetteer
from avito_text2filter.n10.metrics import decision, paired, quality
from avito_text2filter.n10.rules import Engine, norm, select

SEED = 261216
ARCHIVE = ROOT / "data/text2filter/text_queries_filters.zip"


def allocate(sizes, total):
    quota = {k: min(20, n) for k, n in sizes.items()}
    if not sum(quota.values()) <= total <= sum(sizes.values()):
        raise ValueError("Impossible allocation")
    target = {k: total * n / sum(sizes.values()) for k, n in sizes.items()}
    for _ in range(total - sum(quota.values())):
        choice = max((k for k in sizes if quota[k] < sizes[k]), key=lambda k: (target[k] - quota[k], k))
        quota[choice] += 1
    return quota


def cohort(row):
    if row["intent"] == "parts":
        return "parts"
    if row["filters"]:
        return "mixed" if row["extra"] or row["unresolved"] or row["intent"] != "car" else "supported"
    return row["intent"]


def prepare(run):
    if (run / "design.json").exists():
        raise ValueError("Already prepared")
    run.mkdir(exist_ok=True, parents=True, mode=0o700)
    n9 = run.parent / "text2filter_n9"
    excluded = exclusions(argparse.Namespace(run=n9), test=True)
    for path in [*n9.rglob("*manifest.jsonl"), run.parent / "text2filter_iterations/test_manifest.jsonl"]:
        excluded.update(r["query"] for r in read_rows(path) if r.get("query"))
    counts = read_frequencies(ARCHIVE)
    panel = make_panel(counts, excluded, seed=SEED)
    design = {
        "archive": fingerprint(ARCHIVE),
        "seed": SEED,
        "families": len(panel),
        "events": sum(r["study"]["family_count"] for r in panel),
    }
    rng = random.Random(SEED)
    for split, size in [("test", 800), ("dev", 200), ("audit", 320)]:
        if split == "audit":
            panel = []
            for i, (q, n) in enumerate(sorted(counts.items(), key=lambda p: (-p[1], p[0]))):
                group = "head" if i < 400 else "torso" if i < 4000 else "tail" if n > 1 else "single"
                panel.append(
                    {"id": f"audit-{i}", "query": q, "study": {"stratum": group, "family_count": n}}
                )
        sizes = Counter(r["study"]["stratum"] for r in panel)
        quota = allocate(sizes, size) if split != "audit" else dict.fromkeys(sizes, 80)
        strata = {k: {"families": n, "test": quota[k]} for k, n in sizes.items()}
        picked = sample_panel(panel, strata, seed=SEED + size)
        ids = {r["id"] for r in picked}
        panel = [r for r in panel if r["id"] not in ids]
        packets = defaultdict(list)
        for k in sizes:
            group = [r for r in picked if r["study"]["stratum"] == k]
            for i, r in enumerate(group):
                r["split"] = split
                r["study"]["spelling_probability"] = counts[r["query"]] / r["study"]["family_count"]
                packets["ab"[i % 2]].append(r)
            for r in rng.sample(group, round(len(group) * 0.2)):
                packets["b" if r in packets["a"] else "a"].append(r)
        atomic_rows(run / f"{split}_manifest.jsonl", picked)
        for key, rows in packets.items():
            rng.shuffle(rows)
            atomic_rows(run / f"{split}_{key}_blind.jsonl", work_packet(rows))
        design[split] = strata
    design["checksums"] = {
        p.name: fingerprint(p)
        for p in run.glob("*_*.jsonl")
        if p.name.endswith(("_manifest.jsonl", "_blind.jsonl"))
    }
    write_json(run / "design.json", design)


def signature(row):
    return [
        set(map(filter_key, row["filters"])),
        row["intent"],
        {(v["start"], v["end"], v["reason"], v.get("type")) for v in row["unresolved"]},
        {(v["type"], v["value"], v["evidence"]) for v in row["extra"]},
        {(filter_key(v), v["start"], v["end"]) for v in row["filters"]},
    ]


def reconcile(run, split):
    manifest = index(run / f"{split}_manifest.jsonl")
    allowed = catalog_ids(ARCHIVE)
    years = years_from_catalog(ARCHIVE)

    def packet(key):
        prefix = f"{split}_{key}"
        assignment = index(run / f"{prefix}_blind.jsonl")
        rows = validated(run, prefix + "_labels", assignment, allowed)
        for k, r in rows.items():
            if manifest[k]["query"] != r["query"] or any(
                not v["evidence"] or v["evidence"] not in r["query"] for v in r["extra"]
            ):
                raise ValueError("invalid label")
        return {k: canonicalize(r, years) for k, r in rows.items()}

    a, b = packet("a"), packet("b")
    if a.keys() | b.keys() != manifest.keys():
        raise ValueError("coverage")
    overlap = sorted(a.keys() & b.keys())
    diff = []
    counts = Counter()
    for k in overlap:
        x, y = signature(a[k]), signature(b[k])
        if x != y:
            diff.append(manifest[k])
        for name, u, v in zip(["filters", "intent", "unresolved", "extra", "spans"], x, y):
            counts[name] += int(u == v)
    stats = dict(counts, n=len(overlap), arbitration=len(diff))
    print(split, stats)
    write_json(run / f"{split}_agreement.json", stats)
    if diff:
        atomic_rows(run / f"{split}_arb_blind.jsonl", work_packet(diff))
        if not (run / f"{split}_arb_labels.jsonl").exists():
            return
    merged = a | b | (packet("arb") if diff else {})
    atomic_rows(run / f"{split}_labels.jsonl", [{**merged[k], **m} for k, m in manifest.items()])


ARMS = ["catalog", "v3", "current", "dictionary", "patterns", "combined", "qwen"]
VARIANTS = ARMS[3:6]


def validate_design(run):
    design = read_json(run / "design.json")
    if fingerprint(ARCHIVE) != design["archive"] or any(
        fingerprint(run / k) != v for k, v in design["checksums"].items()
    ):
        raise ValueError("Frozen files changed")
    dev, test = [index(run / f"{s}_manifest.jsonl") for s in ("dev", "test")]
    if dev.keys() & test.keys():
        raise ValueError("Overlap")


def train_rows(run):
    years = years_from_catalog(ARCHIVE)
    rows = []
    for folder in ("text2filter_n6", "text2filter_n7", "text2filter_n8", "text2filter_iterations"):
        for stem in ("train_reference", "dev_labels", "sealed/test_labels", "test_labels"):
            p = run.parent / folder / (stem + ".jsonl")
            if p.exists():
                rows.extend(canonicalize(r, years) for r in read(p))
    holdout = {r["query"] for s in ("test", "dev") for r in read(run / f"{s}_manifest.jsonl")}
    families = close_families(set(read_frequencies(ARCHIVE)) | {r["query"] for r in rows})
    disallowed = {families[q] for q in holdout}
    if any(families[r["query"]] in disallowed for r in rows):
        raise ValueError("Training leakage")
    return [dict(r, family=families[r["query"]]) for r in rows]


def fit(run):
    validate_design(run)
    catalog = defaultdict(set)
    for r in catalog_values(ARCHIVE):
        if r["value_id"]:
            catalog[r["attribute_id"], norm(r["value_name"])].add(r["value_id"])
    geo = Gazetteer(run / "geo.zip")
    for kind, name in geo.aliases.values():
        catalog[kind, norm(name)].add(name)
    history = train_rows(run)
    for r in history:
        r["geo_targets"] = {(v["type"], v["value"]) for u in r["unresolved"] for v in geo(u["evidence"])}
    accepted = list(select(read(run / "rules_qwen.jsonl"), catalog, history))
    stats = accepted.pop()["stats"]
    print(stats, flush=True)
    atomic_rows(run / "accepted.jsonl", accepted)
    engines = {
        k: Engine([r for r in accepted if kind in (None, r["kind"])], catalog)
        for k, kind in zip(VARIANTS, ["alias", "pattern", None])
    }
    counts = read_frequencies(ARCHIVE)

    def predict(q):
        return dict(query=q, geo=geo(q), **{k: e(q) for k, e in engines.items()})

    atomic_rows(run / "cpu.jsonl", (predict(q) for q in counts))
    write_json(
        run / "rules_stats.json",
        dict(
            stats,
            geo_names=len(geo.aliases),
            activated=len(engines["combined"].fired),
            hits=engines["combined"].fired,
        ),
    )
    write_json(run / "time_cpu.json", {k: benchmark(e, counts) for k, e in dict(engines, geo=geo).items()})


def keyed(path, expected):
    rows = {}
    for r in read(path):
        q = r["query"]
        if q in rows:
            raise ValueError("Duplicate prediction")
        rows[q] = r
    if rows.keys() != expected.keys():
        raise ValueError(f"Incomplete {path.name}")
    return rows


def predictions(run, full):
    counts = read_frequencies(ARCHIVE)
    out = {}
    for q, r in keyed(run / "base.jsonl", counts).items():
        out[q] = {k: {"filters": r[k], "extra": []} for k in ARMS[:3]}
    for q, r in keyed(run / "cpu.jsonl", counts).items():
        out[q].update({k: r[k] for k in VARIANTS}, geo={"filters": [], "extra": r["geo"]})
    if full:
        for q, r in keyed(run / "qwen.jsonl", counts).items():
            if r["status"] not in ("ok", "model_error", "partial"):
                raise ValueError("status")
            out[q]["qwen"] = r
    return out


def weights(rows, traffic=False):
    return [(r["study"]["family_count"] if traffic else 1) / r["study"]["probability"] for r in rows]


def values(r, field="filters", spans=False):
    if field == "filters":
        return {filter_key(v) + ((v["start"], v["end"]) if spans else ()) for v in r["filters"]}
    return {
        (v["type"], norm(v["value"])) + ((norm(v["evidence"]),) if spans else ())
        for v in r["extra"]
        if field in ("extra", v["type"])
    }


def score(rows, outputs, arms, traffic=False, field="filters", spans=False):
    w = weights(rows, traffic)
    ref = [values(r, field, spans) for r in rows]
    return {k: quality(ref, [values(outputs[r["query"]][k], field, spans) for r in rows], w) for k in arms}


def contrast(rows, out, arm):
    def responses(k):
        return [values(out[r["query"]][k]) for r in rows]

    return paired(
        [values(r) for r in rows],
        responses("current"),
        responses(arm),
        weights(rows),
        [r["study"]["stratum"] for r in rows],
    )


def hashes(run):
    files = [
        "base.jsonl",
        "cpu.jsonl",
        "time_base.json",
        "time_cpu.json",
        "rules_qwen.jsonl",
        "accepted.jsonl",
        "dev_labels.jsonl",
        "geo.zip",
        "design.json",
        "rules_stats.json",
    ]
    files += [
        f"{s}_{suffix}.jsonl"
        for s in ("dev", "test", "audit")
        for suffix in ("labels", "a_labels", "b_labels", "arb_labels")
        if (run / f"{s}_{suffix}.jsonl").exists()
    ]
    files += [f"{s}_agreement.json" for s in ("dev", "test", "audit")]
    files += ["qwen_work/full.jsonl", "qwen_work/rules.jsonl", "qwen_work/pilot.jsonl"]
    code = [
        Path(__file__),
        Path(__file__).with_name("n10_qwen.py"),
        *(ROOT / "src/avito_text2filter/n10").glob("*.py"),
    ]
    history = [
        run.parent / folder / (stem + ".jsonl")
        for folder in ("text2filter_n6", "text2filter_n7", "text2filter_n8", "text2filter_iterations")
        for stem in ("train_reference", "dev_labels", "sealed/test_labels", "test_labels")
    ]
    return (
        {k: fingerprint(run / k) for k in files}
        | {str(p.relative_to(ROOT)): fingerprint(p) for p in code if p.name != "report.py"}
        | {str(p.relative_to(run.parent)): fingerprint(p) for p in history if p.exists()}
    )


def freeze(run):
    validate_design(run)
    if (run / "freeze.json").exists():
        raise ValueError("Already frozen")
    out = predictions(run, False)
    rows = [r for r in read(run / "dev_labels.jsonl") if cohort(r) != "parts"]
    dev = score(rows, out, ARMS[:-1])
    c = dev["current"]
    times = read_json(run / "time_cpu.json")
    eligible = [
        k
        for k in VARIANTS
        if dev[k]["recall"] > c["recall"]
        and all(dev[k][m] is not None and dev[k][m] >= c[m] - 0.01 for m in ["precision", "exact"])
        and dev[k]["false_apply"] <= c["false_apply"] + 0.01
    ]
    best = min(eligible or VARIANTS, key=lambda k: (-dev[k]["recall"], times[k]["p95"], k))
    se = contrast(rows, out, best)["recall"]["se"]
    plan = {
        "dev": dev,
        "eligible": eligible,
        "arm": best,
        "approx_mde": 2.8 * se * (len(rows) / 800) ** 0.5,
        "inputs": hashes(run),
    }
    write_json(run / "freeze.json", plan)
    print(best, eligible, dev[best], c)


def population(counts, out):
    summary = {}
    for k in ARMS + ["geo"]:
        sums = defaultdict(Counter)
        for q, n in counts.items():
            r = out[q][k]
            flags = ["total", r.get("status", "ok")]
            if r["filters"]:
                flags.append("filters")
            if r["extra"]:
                flags.append("extra")
            if r["extra"] or r["filters"]:
                flags.append("either")
            for name in flags:
                sums[name]["texts"] += 1
                sums[name]["events"] += n
        summary[k] = sums
    return summary


def describe(rows, out):
    stats = {}
    for mode in ("units", "traffic"):
        w = weights(rows, mode == "traffic")

        def proportion(fn, w=w):
            return sum(n for n, r in zip(w, rows) if fn(r)) / sum(w)

        stats[mode] = {
            "effective_n": sum(w) ** 2 / sum(n * n for n in w),
            "applicable": proportion(lambda r: bool(r["filters"])),
            "expanded": proportion(lambda r: bool(r["filters"] or r["extra"])),
            "by_class": {
                k: proportion(lambda r, k=k: cohort(r) == k) for k in sorted(set(map(cohort, rows)))
            },
        }
    return dict(
        stats,
        n=len(rows),
        classes=Counter(map(cohort, rows)),
        empty={k: Counter(cohort(r) for r in rows if not out[r["query"]][k]["filters"]) for k in ARMS},
        residual=Counter(u.get("type", u["reason"]) for r in rows for u in r["unresolved"]),
    )


def summary(run, out, plan):
    rows = read_rows(run / "test_labels.jsonl")
    audit = read_rows(run / "audit_labels.jsonl")
    clean = [r for r in rows if cohort(r) != "parts"]
    pairs = contrast(clean, out, plan["arm"])
    slices = {
        "all": rows,
        "clean": clean,
        "supported": [r for r in rows if cohort(r) == "supported"],
        "mixed": [r for r in rows if cohort(r) == "mixed"],
        "audit": audit,
    }
    metrics = {
        k: {mode: score(rs, out, ARMS, mode == "traffic") for mode in ["units", "traffic"]}
        for k, rs in slices.items()
    }
    new = {
        s: {
            key: score(rs, out, ["combined", "geo", "qwen"], field=key)
            for key in ["exchange", "damaged", "used", "city", "region", "extra"]
        }
        for s, rs in [("clean", clean), ("audit", audit)]
    }
    extra_spans = score(clean, out, ["combined", "geo", "qwen"], field="extra", spans=True)
    stats = read_json(run / "rules_stats.json")
    stats.pop("hits")
    agreement = {s: read_json(run / f"{s}_agreement.json") for s in ("dev", "test", "audit")}
    latency = read_json(run / "time_base.json") | read_json(run / "time_cpu.json")
    pilot = read_json(run / "timing_pilot_1.json")
    latency["qwen"] = dict(pilot["batch_ms"], n=pilot["n"])
    seconds = [
        r["batch_secs"]
        for p in (run / "qwen_work").glob("pilot_*/1-*.jsonl")
        for r in read(p)
        if r["signature"] == pilot.get("signature")
    ]
    if len(seconds) == pilot["n"]:
        latency["qwen"]["over40"] = sum(t > 0.04 for t in seconds) / len(seconds)
    by_attribute = {}
    for a in sorted({str(v["attr_id"]) for r in clean for v in r["filters"]}):

        def subset(r, a=a):
            return {v for v in values(r) if v[0] == a}

        by_attribute[a] = {
            k: quality(
                [subset(r) for r in clean], [subset(out[r["query"]][k]) for r in clean], weights(clean)
            )
            for k in ARMS
        }
    return {
        "metrics": metrics,
        "extras": new,
        "extra_spans": extra_spans,
        "by_attribute": by_attribute,
        "spans": score(clean, out, ARMS, spans=True),
        "rules": stats,
        "agreement": agreement,
        "distribution": {k: describe(slices[k], out) for k in ("all", "audit")},
        "selected": plan["arm"],
        "eligible": plan["eligible"],
        "dev": plan["dev"],
        "approx_mde": plan["approx_mde"],
        "paired": pairs,
        "decision": decision(pairs, plan["eligible"]),
        "latency": latency,
        "population": population(read_frequencies(ARCHIVE), out),
        "bert_parameters": 29194394,
        "frame": {k: read_json(run / "design.json")[k] for k in ("families", "events", "seed")},
    }


def verify_gpu(run):
    for mode, n in [
        ("full", 70323),
        ("pilot", 256),
        ("rules", len(read_rows(run / "qwen_work/rules.jsonl"))),
    ]:
        signature = sha256(
            Path(__file__).with_name("n10_qwen.py").read_bytes()
            + (run / f"qwen_work/{mode}.jsonl").read_bytes()
            + REVISION.encode()
        ).hexdigest()
        paths = list(run.glob(f"timing_{mode}_*.json"))
        if not paths:
            raise ValueError("Missing GPU timing")
        for path in paths:
            t = read_json(path)
            if t["signature"] != signature or t["n"] != n or t["revision"] != REVISION:
                raise ValueError("Mismatched GPU run")
    provenance = {
        p.name: fingerprint(p)
        for p in [run / "qwen.jsonl", run / "freeze.json", *run.glob("timing_*.json")]
    }
    path = run / "evaluation.json"
    if path.exists() and read_json(path) != provenance:
        raise ValueError("Prediction files changed since initial evaluation")
    if not path.exists():
        write_json(path, provenance)


def report(run):
    validate_design(run)
    plan = read_json(run / "freeze.json")
    if plan["inputs"] != hashes(run):
        raise ValueError("Frozen inputs changed")
    for s in ("test", "audit", "dev"):
        ref = index(run / f"{s}_labels.jsonl")
        manifest = index(run / f"{s}_manifest.jsonl")
        if ref.keys() != manifest.keys() or any(
            any(ref[k].get(field) != value for field, value in m.items()) for k, m in manifest.items()
        ):
            raise ValueError("Incomplete gold")
    verify_gpu(run)
    out = predictions(run, True)
    result = summary(run, out, plan)
    write_json(run / "metrics.json", result)
    from avito_text2filter.n10.report import build

    build(run, result, out, cohort, values)
    print(result["decision"], result["metrics"]["clean"]["units"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("stage")
    cli.add_argument("--split", default="dev")
    cli.add_argument("--run", type=Path, default=ROOT / "reports/text2filter_n10")
    args = cli.parse_args()
    run = args.run.resolve()
    import os

    os.umask(0o077)
    if args.stage == "prepare":
        prepare(run)
    elif args.stage == "labels":
        reconcile(run, args.split)
    elif args.stage == "base":
        from avito_text2filter.n10.baseline import run_baselines

        run_baselines(run, ARCHIVE, read_frequencies(ARCHIVE))
    elif args.stage in ("fit", "freeze", "report"):
        globals()[args.stage](run)
    else:
        cli.error("Unknown stage")
