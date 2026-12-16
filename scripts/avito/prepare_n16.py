"""Create fresh family-matched blind evaluation and separate historical inputs."""

import os, random
from collections import Counter
from run_text2filter_n10 import (
    ROOT,
    ARCHIVE,
    train_rows,
    read,
    read_frequencies,
    close_families,
    allocate,
    sample_panel,
    atomic_rows,
    work_packet,
    write_json,
    fingerprint,
)
from run_text2filter_n11 import SEED as OLD_SEED

R = ROOT / "reports"
P = R / "text2filter_n10"
D = R / "text2filter_n16"
SEED = 26121616


def historical():
    rows = {r["query"]: r for r in train_rows(P)}
    paths = [
        R / "text2filter_n6/discovery_labels.jsonl",
        R / "text2filter_n7/sealed/challenge_labels.jsonl",
        R / "text2filter_n8/teacher_audit_labels.jsonl",
        R / "text2filter_n9/selection_gold.jsonl",
        *sorted((R / "text2filter_n9").glob("train_*/train_labels.jsonl")),
    ]
    for i in range(10, 16):
        for s in ("audit", "dev", "test"):
            p = R / f"text2filter_n{i}/{s}_labels.jsonl"
            if p.exists():
                paths.append(p)
    for p in paths:
        for r in read(p):
            if "filters" in r and "query" in r:
                rows[r["query"]] = {
                    k: r[k]
                    for k in ("query", "intent", "filters", "unresolved", "extra")
                    if k in r
                }
    return rows


def build():
    if (D / "design.json").exists():
        raise ValueError("frozen")
    D.mkdir(mode=0o700, exist_ok=True)
    counts = read_frequencies(ARCHIVE)
    families = close_families(set(counts))
    hist = historical()
    block = {families[r["query"]] for r in train_rows(P)}
    for folder in (P, R / "text2filter_n11"):
        for p in folder.glob("*_manifest.jsonl"):
            block.update(families[r["query"]] for r in read(p))
    available = []
    for q in sorted(counts, key=lambda q: (-counts[q], q)):
        if families[q] not in block:
            available.append(q)
            block.add(families[q])
    weak = random.Random(OLD_SEED).sample(available, 14000)
    fam = close_families(set(counts) | set(hist))
    banned = {fam[q] for q in list(hist) + weak}
    for i in range(12, 16):
        banned.update(
            fam[r["query"]] for r in read(R / f"text2filter_n{i}/test_manifest.jsonl")
        )
    panel = [
        {k: r[k] for k in ("query", "study", "near", "id", "family_key", "split")}
        for r in read(R / "text2filter_n12/panel.jsonl")
        if fam[r["query"]] not in banned
    ]
    sizes = Counter(r["study"]["stratum"] for r in panel)
    quota = allocate(sizes, 800)
    design = {k: dict(families=n, test=quota[k]) for k, n in sizes.items()}
    chosen = sample_panel(panel, design, seed=SEED)
    excluded = {fam[r["query"]] for r in chosen}
    assert len(excluded) == 800 and not excluded & banned
    atomic_rows(D / "test_manifest.jsonl", chosen)
    packets = [[], []]
    rng = random.Random(SEED + 1)
    for k in sorted(sizes):
        group = [r for r in chosen if r["study"]["stratum"] == k]
        for i, r in enumerate(group):
            packets[i % 2].append(r)
            if i % 5 == 0:
                packets[1 - i % 2].append(r)
    for k, rows in zip("ab", packets):
        rng.shuffle(rows)
        atomic_rows(D / f"test_{k}_blind.jsonl", work_packet(rows))
    fs = {q: n for q, n in counts.items() if fam[q] not in excluded}
    atomic_rows(D / "history.jsonl", (dict(v, family=fam[q]) for q, v in hist.items()))
    atomic_rows(
        D / "frequencies.jsonl", (dict(query=q, count=n) for q, n in fs.items())
    )
    for p in [
        P / "base.jsonl",
        P / "qwen.jsonl",
        P / "cpu.jsonl",
        R / "text2filter_n11/predictions.jsonl",
    ]:
        atomic_rows(D / ("train_" + p.name), (r for r in read(p) if r["query"] in fs))
    meta = dict(
        panel=len(panel),
        seed=SEED,
        strata=design,
        history=len(hist),
        texts=len(fs),
        events=sum(fs.values()),
        packets=list(map(len, packets)),
        hashes={
            p.name: fingerprint(p)
            for p in D.glob("*.jsonl")
            if p.name.startswith(("test_", "train_", "frequencies", "history"))
        },
    )
    write_json(D / "design.json", meta)
    print(meta)


if __name__ == "__main__":
    os.umask(0o077)
    build()
