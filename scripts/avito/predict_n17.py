"""Indexed bounded Astra rules and reproducible full pipeline benchmark."""

import argparse, os, json, re, random
from collections import defaultdict
from time import perf_counter
from n17_frame import (
    D,
    OLD,
    SEED,
    ARCHIVE,
    read_frequencies,
    read,
    Engine,
    catalog,
    norm,
    matches,
    filter_key,
)
from run_text2filter_n17 import make_index, apply, explicit
from run_text2filter_n10 import read_json, write_json
from avito_text2filter.n10.rules import CAPTURES
from avito_text2filter.study import latency_summary


def anchor(p):
    t = norm(p["text"]).strip()
    if p["kind"] == "pattern":
        for c in CAPTURES:
            t = t.replace(c, "|")
        t = re.sub(r"\[[^\]]+\]\??", "|", t)
        t = re.sub(r".\?", "|", t)
    return max(t.split("|"), key=len)[:3]


class Indexed:
    def __init__(self, engine):
        self.rules = engine.rules
        self.index = defaultdict(list)
        for i, (p, _, _) in enumerate(engine.rules):
            self.index[anchor(p)].append(i)

    def __call__(self, q):
        if len(q) > 512:
            return []
        t = norm(q)
        probes = {t[i : i + n] for n in (1, 2, 3) for i in range(len(t) - n + 1)}
        probes.add("")
        chosen = sorted(i for k in probes for i in self.index.get(k, ()))
        out = defaultdict(dict)
        for i in chosen:
            for v in matches(self.rules[i], q):
                out[v["attr_id"]][filter_key(v)] = v
        return [next(iter(v.values())) for v in out.values() if len(v) == 1]


class System:
    def __init__(self):
        from predict_n14 import Final

        self.model = Final()
        self.cfg = read_json(D / "design.json")["config"]
        self.owners = make_index(read(OLD / "history.jsonl"))
        cat = catalog()
        self.rules = {
            a: Indexed(Engine(list(read(OLD / f"{a}_accepted.jsonl")), cat))
            for a in self.cfg["keys"]
        }

    def predict(self, q):
        base = self.model.predict(q)
        row = dict(query=q, base=base, **{a: fn(q) for a, fn in self.rules.items()})
        proposed = apply(row, self.cfg, self.owners)
        filtered = explicit(proposed)
        return dict(
            base=base,
            rules=proposed,
            explicit=explicit(base),
            combined=filtered,
            inferred=[f for f in proposed if f not in filtered],
        )


def replay():
    model = System()
    for i, r in enumerate(read(D / "frame.jsonl")):
        for a, fn in model.rules.items():
            if fn(r["query"]) != r[a]:
                raise ValueError(("index", a, i))
    print("verified indexed rules", i + 1, flush=True)
    for j, r in enumerate(read(D / "test_manifest.jsonl")):
        got = model.predict(r["query"])
        for k in ("base", "rules", "explicit", "combined"):
            if set(map(filter_key, got[k])) != set(map(filter_key, r[k])):
                raise ValueError(("runtime", k, j))
    print("replay", j + 1, flush=True)
    counts = read_frequencies(ARCHIVE)
    qs = random.Random(SEED).choices(
        list(counts), weights=list(counts.values()), k=2100
    )
    times = defaultdict(list)
    for rep in range(3):
        for pos, q in enumerate(qs[0 if rep == 0 else 100 :]):
            for k, fn in [("base", model.model.predict), ("combined", model.predict)][
                :: 1 if (pos + rep) % 2 else -1
            ]:
                start = perf_counter()
                fn(q)
                ms = (perf_counter() - start) * 1000
                if rep or pos >= 100:
                    times[k].append(ms)
    stats = {
        k: dict(
            latency_summary(v),
            n=len(v),
            p99=sorted(v)[5939],
            over40=sum(t > 40 for t in v),
        )
        for k, v in times.items()
    }
    result = dict(timing=stats, indexed=i + 1, replayed=j + 1)
    write_json(D / "latency.json", result)
    print(result)


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser()
    cli.add_argument("query", nargs="?")
    args = cli.parse_args()
    if args.query:
        print(json.dumps(System().predict(args.query), ensure_ascii=False, indent=2))
    else:
        replay()
