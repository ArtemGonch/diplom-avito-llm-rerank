"""Audit N20 on top of selected N18, with the N19 audit stratum kept intact."""

from collections import Counter
import os, json, argparse
from evaluate_n19 import sign
import numpy as np
from seal_n20 import D, P, index, read_json, write_json, fingerprint, nested
from evaluate_n18 import load, key, quality
from predict_n18 import Final


def count(rows, labels):
    c = Counter()
    for i, r in rows.items():
        x = labels[i]
        if x["query"] != r["query"]:
            raise ValueError("query")
        if x["intent"] == "parts":
            c["parts"] += 1
            continue
        y = key(x["filters"])
        a, b = [len(key(r[k]) ^ y) for k in ("combined", "restricted")]
        c["wins" if a > b else "losses" if b > a else "ties"] += 1
    return c


def initial():
    _, rows = load()
    prior = {r["id"]: r for r in rows} | index(P / "test_labels.jsonl")
    for i in index(P / "audit.jsonl"):
        prior[i]["group"] = "audit"
    return read_json(P / "aggregate.json"), prior


def evaluate(n=20, full=False):
    folder = D.parent / f"text2filter_n{n}"
    prev, prior = initial() if n == 20 else evaluate(n - 1, True)
    if n > 20:
        for r in prior.values():
            if prev["choice"] == f"N{n - 1}":
                r["combined"] = r["restricted"]
    return step(folder, n, prev, prior, full)


def component(fields):
    return (
        "farmer"
        if any(
            f.get("value_name") == "ГАЗель 33023"
            and f["evidence"].casefold() == "газель фермер"
            for f in fields
        )
        else "volume"
    )


def step(D, n, prev, prior, full):
    protocol = read_json(D / "design.json")
    if any(fingerprint(D / k) != v for k, v in protocol["hashes"].items()):
        raise ValueError("seal")
    from copy import deepcopy

    groups = deepcopy(prev["groups"])
    if protocol.get("control", {20: "N18", 23: "N22"}.get(n)) != prev["choice"]:
        raise ValueError("control")
    name = f"audit{n}"
    audit = index(D / "audit.jsonl")
    new = index(D / "test_labels.jsonl")
    if set(audit) - set(prior) != set(new):
        raise ValueError("overlap")
    for i, r in audit.items():
        if i in new:
            if r["previous"] not in ("same", "add", "implicit"):
                raise ValueError("stratum")
            groups[r["previous"]][0] -= 1
        else:
            g = prior[i]["group"]
            groups[g][0] -= 1
            groups[g][1] -= 1
    groups[name] = [len(audit)] * 2
    merged = prior | new
    for i, r in merged.items():
        if i in audit:
            if key(r["combined"]) != key(audit[i]["combined"]):
                raise ValueError("alignment")
            r["group"] = name
            r["restricted"] = audit[i]["restricted"]
        else:
            r["restricted"] = r["combined"]
    if (
        Counter(r["group"] for r in merged.values())
        != {k: s for k, (_, s) in groups.items()}
        or sum(v[0] for v in groups.values()) != 36975
    ):
        raise ValueError("sampling")
    clean = [r for r in merged.values() if r["intent"] != "parts"]
    w = np.array([groups[r["group"]][0] / groups[r["group"]][1] for r in clean])
    y = [key(r["filters"]) for r in clean]
    scores = {
        k: quality(y, [key(r[k]) for r in clean], w)
        for k in ("base", "combined", "restricted")
    }
    counts = {k: count(new, index(D / f"test_{k}_labels.jsonl")) for k in "ab"}
    counts.update(fresh=count(new, new), all=count(audit, merged))
    a, b = scores["combined"], scores["restricted"]
    ok = (
        all(v["wins"] > v["losses"] for v in counts.values())
        and b["f1"] > a["f1"]
        and b["exact"] >= a["exact"]
    )
    latency = read_json(D / "latency.json")
    p = sign(counts["fresh"]["wins"], counts["fresh"]["losses"])
    if n >= 21:
        ok = ok and p < 0.05 and latency["p95"] <= 40
    studies = {}
    if n == 22:
        keep = []
        for tag in ("volume", "farmer"):
            sub = {i: r for i, r in new.items() if component(r["combined"]) == tag}
            votes = {k: count(sub, index(D / f"test_{k}_labels.jsonl")) for k in "ab"}
            votes["fresh"] = count(sub, sub)
            pv = sign(votes["fresh"]["wins"], votes["fresh"]["losses"])
            arm = quality(
                y,
                [
                    key(
                        r["restricted"]
                        if component(r["combined"]) == tag
                        else r["combined"]
                    )
                    for r in clean
                ],
                w,
            )
            accept = (
                pv < 0.05
                and all(c["wins"] > c["losses"] for c in votes.values())
                and arm["f1"] > a["f1"]
                and arm["exact"] >= a["exact"]
                and latency["p95"] <= 40
            )
            studies[tag] = dict(counts=votes, p=pv, metrics=arm, accepted=accept)
            if accept:
                keep.append(tag)
        for r in merged.values():
            if component(r["combined"]) not in keep:
                r["restricted"] = r["combined"]
        scores["both"] = b
        scores["restricted"] = quality(y, [key(r["restricted"]) for r in clean], w)
        ok = bool(keep)
    result = dict(
        components=studies,
        sign_p=p,
        latency=latency,
        control=prev["choice"],
        clean=scores,
        counts=counts,
        groups=groups,
        choice=f"N{n}" if ok else prev["choice"],
        agreement=read_json(D / "test_agreement.json"),
    )
    write_json(D / "aggregate.json", result)
    if full:
        return result, merged
    print(result)
    return result, [merged[i] for i in audit]


class Selected(Final):
    def __init__(self, n=20):
        super().__init__()
        from n21_model import Recovery

        self.rec = Recovery(self.repair, self.owners)
        self.active = {
            read_json(D.parent / f"text2filter_n{i}" / "aggregate.json")["choice"]
            for i in range(20, n + 1)
        }
        if n >= 22:
            self.components = read_json(
                D.parent / "text2filter_n22" / "aggregate.json"
            )["components"]
        self.version = read_json(D.parent / f"text2filter_n{n}" / "aggregate.json")[
            "choice"
        ]

    def parse(self, q):
        fields = self.predict(q)["combined"]
        if "N20" in self.active:
            fields = nested(fields, self.repair, self.owners)
        if "N21" in self.active:
            fields = self.rec.extra(q, fields)
        if "N22" in self.active:
            from n22_model import refine

            if self.components[component(fields)]["accepted"]:
                fields = refine(q, fields)
        if "N23" in self.active:
            from n23_model import refine as suffix

            fields = suffix(q, fields)
        return fields


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser()
    cli.add_argument("query", nargs="?")
    cli.add_argument("--round", type=int, default=20)
    args = cli.parse_args()
    if args.query:
        model = Selected(args.round)
        print(
            json.dumps(
                dict(version=model.version, filters=model.parse(args.query)),
                ensure_ascii=False,
            )
        )
    else:
        evaluate(args.round)
