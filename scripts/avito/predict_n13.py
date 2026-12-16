"""Portable CPU serving path after evaluating the two local refinements."""

from collections import defaultdict
import argparse
import json
from benchmark_n12 import (
    Candidate,
    base_runner,
    setup,
    add_aliases,
    add_displacement,
    V3_THRESHOLD,
)
from run_text2filter_n12 import RUN, ARCHIVE, MAKE, MODEL, spelling_key, read
from run_text2filter_n13 import OUT, glued, catalog, phrases
from run_text2filter_n10 import read_json, filter_key
from avito_text2filter.n11.pool import numeric


class Parser:
    def __init__(self):
        import torch

        self.candidate = Candidate()
        old = RUN.parent / "text2filter_iterations"
        self.cat, idx, _ = setup(argparse.Namespace(run=old, archive=ARCHIVE))
        self.candidate_idx = idx
        self.fn = base_runner(self.cat)
        torch.set_num_threads(1)
        self.aliases = {
            k: idx.cards[tuple(v)]
            for k, v in read_json(old / "candidate.json")["aliases"].items()
        }
        self.names = defaultdict(list)
        for v in catalog():
            self.names[spelling_key(v["value_name"])].append(v)
        m = read_json(OUT / "aggregate.json")
        self.version = m["version"]
        self.enabled = {k for k, v in m["results"].items() if v["passes"]}

    def predict(self, q):
        return self.refine(q, self.parse_base(q))

    def parse_base(self, q):
        current = add_aliases(
            add_displacement(dict(self.fn(q, at=V3_THRESHOLD), query=q)),
            self.cat,
            self.candidate_idx,
            self.aliases,
        )["filters"]
        if self.version == "combined":
            fields = self.candidate.infer(q, current)
        else:
            fields = (
                self.candidate.rt.infer(q, current, **self.candidate.cfg)
                if current
                else []
            )
        return fields

    def refine(self, q, fields):
        if "suffix" in self.enabled:
            hits = [
                (self.names[k][0], j)
                for k, j in phrases(q, fields)
                if len(self.names.get(k, ())) == 1
            ]
            if len(hits) == 1:
                h, j = hits[0]
                fields = [
                    dict(
                        v,
                        value_name=h["value_name"],
                        value_id=h["value_id"],
                        end=j,
                        evidence=q[v["start"] : j],
                    )
                    if v["attr_id"] == MODEL
                    else v
                    for v in fields
                ]
        if "year" not in self.enabled:
            return fields
        m = glued(q)
        makes = {f["value_id"] for f in fields if f["attr_id"] == MAKE}
        if not m or len(makes) != 1 or any(v["attr_id"] == "164669" for v in fields):
            return fields
        i = m.start(2)
        years = [
            v
            for v in numeric(q[:i] + " " + q[i:], True)
            if v["attr_id"] == "164669" and v["min"] == int(m[2])
        ]
        if len(years) != 1:
            return fields
        years[0].update(start=i, end=m.end(2), evidence=m[2])
        if not any(v["attr_id"] == MODEL for v in fields):
            pool = self.candidate.pool
            opts = []
            for card in pool.forms.get(spelling_key(m[1]), ()):
                if card.attr_id == MODEL:
                    f = card.grounded(q, m.start(1), i)
                    owner = pool.owner(f)
                    if owner and owner.value_id in makes:
                        opts.append(f)
            if len(opts) == 1:
                years += opts
        return fields + years


def replay(parser):
    count = 0
    for r in read(OUT / "test_manifest.jsonl"):
        a = r["arms"].get(parser.version)
        if not a:
            continue
        want = a["new"] if parser.enabled.intersection(a["kinds"]) else a["old"]
        actual = parser.predict(r["query"])
        if set(map(filter_key, actual)) != set(map(filter_key, want)):
            raise ValueError("replay mismatch")
        count += 1
    print("verified", count)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("query", nargs="?")
    args = cli.parse_args()
    parser = Parser()
    if args.query:
        print(json.dumps(parser.predict(args.query), ensure_ascii=False, indent=2))
    else:
        replay(parser)
