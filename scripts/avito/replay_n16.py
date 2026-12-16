"""Old N12 panel, only for the two generators restricted to N10 inputs."""

import os
import numpy as np
from run_text2filter_n16 import (
    D,
    P,
    catalog,
    engines,
    read,
    read_json,
    filter_key,
    write_json,
    merge,
)
from run_text2filter_n10 import quality


def run():
    old = D.parent / "text2filter_n12"
    rows = [r for r in read(old / "test_labels.jsonl") if r["intent"] != "parts"]
    groups = read_json(old / "design.json")["groups"]
    w = np.array([groups[r["group"]][0] / groups[r["group"]][1] for r in rows])
    qs = {r["query"] for r in rows}
    prior = {r["query"]: r for r in read(P / "base.jsonl") if r["query"] in qs}
    y = [set(map(filter_key, r["filters"])) for r in rows]
    prev = read_json(old / "ablation.json")["clean"]
    out = {}
    for name in ["qwen", "astra"]:
        out[name] = {}
        for kind, engine in engines(name, catalog()).items():
            rules = [engine(r["query"])["filters"] for r in rows]
            for base in ["", "v3", "current"]:
                p = [
                    set(
                        map(
                            filter_key,
                            merge(prior[r["query"]][base] if base else [], extra),
                        )
                    )
                    for r, extra in zip(rows, rules)
                ]
                v = quality(y, p, w)
                k = base + "_" if base else ""
                if name == "qwen":
                    assert (
                        abs(
                            v["f1"]
                            - prev[
                                k
                                + {
                                    "both": "combined",
                                    "pattern": "patterns",
                                    "alias": "dictionary",
                                }[kind]
                            ]["f1"]
                        )
                        < 1e-10
                    )
                out[name][k + kind] = v
        print(name, {k: round(v["f1"] * 100, 3) for k, v in out[name].items()})
    write_json(D / "replay.json", out)


if __name__ == "__main__":
    os.umask(0o077)
    run()
