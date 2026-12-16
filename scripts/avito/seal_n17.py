"""One fixed combination. Sample after computing all arm differences."""

from pathlib import Path
import random, os
from collections import defaultdict
from n17_frame import SEED, atomic_rows, D, OLD, read
from prepare_n16 import work_packet, fingerprint, write_json
from run_text2filter_n17 import apply, make_index, explicit
from run_text2filter_n10 import read_json
from run_text2filter_n10 import filter_key


def key(v):
    return set(map(filter_key, v))


def seal():
    if (D / "design.json").exists():
        raise ValueError("sealed")
    cfg = read_json(D / "dev.json")["selected"]
    owners = make_index(read(OLD / "history.jsonl"))
    groups = defaultdict(list)
    for r in read(D / "frame.jsonl"):
        o = r["base"]
        p = apply(r, cfg, owners)
        e = explicit(o)
        f = explicit(p)
        k = (
            "same"
            if key(f) == key(o) and key(e) == key(o) and key(p) == key(o)
            else "unlock"
            if not o
            else "both"
            if p != o and (f != p or e != o)
            else "add"
            if p != o
            else "implicit"
        )
        if k != "unlock" and bool(f) != bool(o):
            raise ValueError("unexpected activation")
        groups[k].append(
            dict(
                id=r["id"],
                query=r["query"],
                base=o,
                rules=p,
                explicit=e,
                combined=f,
                group=k,
                study=r["study"],
            )
        )
    rng = random.Random(SEED)
    manifest = []
    packets = [[], []]
    sizes = {}
    for k, n in [
        ("same", 520),
        ("unlock", 99999),
        ("implicit", 220),
        ("add", 260),
        ("both", 99999),
    ]:
        group = groups[k]
        batch = rng.sample(group, min(n, len(group)))
        sizes[k] = [len(group), len(batch)]
        for i, r in enumerate(batch):
            manifest.append(r)
            packets[i % 2].append(r)
            if i % 5 == 0:
                packets[1 - i % 2].append(r)
    atomic_rows(D / "test_manifest.jsonl", manifest)
    for k, rows in zip("ab", packets):
        rng.shuffle(rows)
        atomic_rows(D / f"test_{k}_blind.jsonl", work_packet(rows))
    print(sizes, list(map(len, packets)))
    hashes = {
        p.name: fingerprint(p)
        for p in [
            D / "test_manifest.jsonl",
            D / "frame.jsonl",
            D / "dev.json",
            D / "test_a_blind.jsonl",
            D / "test_b_blind.jsonl",
        ]
    }
    code = {p.name: fingerprint(p) for p in Path(__file__).parent.glob("*n17.py")}
    write_json(
        D / "design.json",
        dict(
            groups=sizes,
            seed=SEED,
            config=cfg,
            hashes=hashes,
            code=code,
            criteria="combined vs N14: paired stratified bootstrap 95% F1 lower >0; recall, precision and exact lower >= -1pp; new false count over lower same empty <=1pp; p95 <=40ms. Other arms diagnostic.",
        ),
    )


if __name__ == "__main__":
    os.umask(0o077)
    seal()
