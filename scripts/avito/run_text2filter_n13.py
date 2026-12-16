"""Catalog refinement after N11 or N12. No changes in activation or filter count."""

from collections import defaultdict, Counter
from hashlib import blake2b
from pathlib import Path
import os, random, sys, re
import numpy as np
from run_text2filter_n12 import (
    D,
    ARCHIVE,
    catalog_values,
    MODEL,
    spelling_key,
    read,
    atomic_rows,
    fingerprint,
    work_packet,
    write_json,
    cascade,
)

OUT = D.parent / "text2filter_n13"


def phrases(q, fields):
    models = [f for f in fields if f["attr_id"] == MODEL]
    if len(models) != 1:
        return
    f = models[0]
    if len(spelling_key(f["value_name"])) < 3:
        return
    tail = q[f["end"] :]
    for t in list(re.finditer(r"[A-Za-zА-Яа-яЁё0-9]+|\+", tail))[:2]:
        s = t.group().lower()
        if s.isdecimal() or len(s) < 2 and s != "+":
            continue
        if s in ("крос", "кросс", "kross", "cros"):
            s = "cross"
        if s == "+":
            s = "plus"
        if re.search(r"\b(или|не|кроме|без)\b|[/,;]", tail[: t.start()], re.I):
            continue
        yield spelling_key(f["value_name"] + " " + s), f["end"] + t.end()


def catalog():
    return [
        v
        for v in catalog_values(ARCHIVE)
        if v["attribute_id"] == MODEL and v["value_id"]
    ]


def build():
    OUT.mkdir(mode=0o700, exist_ok=False)
    salt = os.urandom(16)

    def key(s):
        return int.from_bytes(
            blake2b(s.encode(), key=salt, digest_size=8).digest(), "little", signed=True
        )

    exclude = {r["id"] for r in read(D / "test_manifest.jsonl")}
    scores = []
    for v in ["v2", "v6"]:
        mask = np.load(D / v / "features.npz")["split"] == 3
        scores.append(np.load(D / v / "scores.npz")["deep"][mask])
    candidates = []
    keys = []
    for r in read(D / "panel.jsonl"):
        if r["id"] in exclude:
            continue
        b = r["base"]
        full = b + r["unlock"] + cascade(r["opts"], scores)
        for version, fields in [("locked", b), ("combined", full)]:
            opts = []
            for text, end in phrases(r["query"], fields):
                opts.append([len(keys), end])
                keys.append(key(text))
            if opts:
                candidates.append(
                    dict(
                        id=r["id"],
                        query=r["query"],
                        old=fields,
                        version=version,
                        opts=opts,
                    )
                )
    atomic_rows(OUT / "options.jsonl", candidates)
    np.savez(
        OUT / "keys.npz",
        phrases=np.asarray(keys, np.int64),
        catalog=np.array(
            [key(spelling_key(r["value_name"])) for r in catalog()], np.int64
        ),
    )
    print(len(keys))


def glued(q):
    from avito_text2filter.n9 import _parts

    ms = list(
        re.finditer(
            r"(?<!\w)([a-zа-яё]{3,})(19[5-9]\d|20[012]\d)(?:г(?:од(?:а)?)?)?\b", q, re.I
        )
    )
    if (
        len(ms) != 1
        or int(ms[0][2]) > 2026
        or _parts(q)
        or re.search(r"\b(или|без|не|кроме|до|после|от)\b", q, re.I)
        or len(re.findall(r"(?:19|20)\d\d", q)) != 1
    ):
        return
    return ms[0]


def finalize():
    from run_text2filter_n12 import MAKE, Extended, Catalog, train_rows, RUN
    from avito_text2filter.n11.pool import numeric

    if (OUT / "design.json").exists():
        raise ValueError("sealed")
    cat = catalog()
    idx = defaultdict(list)
    for i, r in enumerate(cat):
        idx[spelling_key(r["value_name"])].append(i)
    matches = np.load(OUT / "matches.npy")
    changes = {}

    def change(r, new, kind):
        info = changes.setdefault(r["id"], dict(query=r["query"], id=r["id"], arms={}))
        info["arms"].setdefault(
            r["version"], dict(old=r["old"], new=r["old"], kinds=[])
        )
        a = info["arms"][r["version"]]
        a["new"] = new
        a["kinds"].append(kind)

    for r in read(OUT / "options.jsonl"):
        hit = []
        for (i, end), (s, j) in zip(
            r["opts"], phrases(r["query"], r["old"]), strict=True
        ):
            assert end == j and matches[i] == (idx[s][0] if len(idx[s]) == 1 else -1)
            if matches[i] >= 0:
                v = cat[matches[i]]
                hit.append(
                    [
                        dict(
                            f,
                            value_name=v["value_name"],
                            value_id=v["value_id"],
                            end=end,
                            evidence=r["query"][f["start"] : end],
                        )
                        if f["attr_id"] == MODEL
                        else f
                        for f in r["old"]
                    ]
                )
        if len(hit) == 1:
            change(r, hit[0], "suffix")
    src = catalog_values(ARCHIVE)
    pool = Extended(Catalog(src), src, train_rows(RUN.parent / "text2filter_n10"))
    exclude = {r["id"] for r in read(D / "test_manifest.jsonl")}
    scores = []
    for v in ["v2", "v6"]:
        mask = np.load(D / v / "features.npz")["split"] == 3
        scores.append(np.load(D / v / "scores.npz")["deep"][mask])
    for r in read(D / "panel.jsonl"):
        q = r["query"]
        if r["id"] in exclude or not any(c.isdigit() for c in q):
            continue
        m = glued(q)
        if not m:
            continue
        for version, old in [
            ("locked", r["base"]),
            ("combined", r["base"] + r["unlock"] + cascade(r["opts"], scores)),
        ]:
            makes = {f["value_id"] for f in old if f["attr_id"] == MAKE}
            if len(makes) != 1 or any(f["attr_id"] == "164669" for f in old):
                continue
            i = m.start(2)
            fields = [
                v
                for v in numeric(q[:i] + " " + q[i:], True)
                if v["attr_id"] == "164669" and v["min"] == int(m[2])
            ]
            if len(fields) != 1:
                continue
            f = fields[0]
            f.update(start=i, end=m.end(2), evidence=m[2])
            if not any(v["attr_id"] == MODEL for v in old):
                candidates = []
                for card in pool.forms.get(spelling_key(m[1]), ()):
                    if card.attr_id != MODEL:
                        continue
                    field = card.grounded(q, m.start(1), i)
                    owner = pool.owner(field)
                    if owner and owner.value_id in makes:
                        candidates.append(field)
                if len(candidates) == 1:
                    fields += candidates
            prev = (
                changes.get(r["id"], {})
                .get("arms", {})
                .get(version, {})
                .get("new", old)
            )
            change(dict(r, old=old, version=version), prev + fields, "year")
    print(
        Counter(
            (a, k)
            for r in changes.values()
            for a, t in r["arms"].items()
            for k in t["kinds"]
        )
    )
    rows = list(changes.values())
    random.Random(26121613).shuffle(rows)
    atomic_rows(OUT / "test_manifest.jsonl", rows)
    for k in "ab":
        atomic_rows(OUT / f"test_{k}_blind.jsonl", work_packet(rows))
    write_json(
        OUT / "design.json",
        dict(
            criteria="vs previous passing policy: positive net TP, one-sided exact paired sign test p<.025 per hypothesis, no extra false activations",
            code=fingerprint(Path(__file__)),
            manifest=fingerprint(OUT / "test_manifest.jsonl"),
        ),
    )


if __name__ == "__main__":
    os.umask(0o077)
    {"build": build, "finalize": finalize}[sys.argv[1]]()
