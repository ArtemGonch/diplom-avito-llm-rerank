"""Recompute the entire finite frame with the live model and validate sampling coverage."""

from collections import Counter
import os
from predict_n18 import Final
from seal_n18 import D, PREV, read, index, key, write_json, read_json


def check():
    m = Final()
    panel = index(D / "panel.jsonl")
    count = Counter()
    for i, r in enumerate(read(PREV / "frame.jsonl")):
        x = m.predict(r["query"])
        b = r["base"]
        if key(x["base"]) != key(b):
            raise ValueError(("base", i))
        if not b and x["combined"]:
            count["activations"] += 1
        if key(x["combined"]) != key(x["rules"]):
            count["delta"] += 1
        if r["id"] not in panel:
            if len(
                {
                    frozenset(key(x[k]))
                    for k in ("rules", "restored", "explicit", "combined")
                }
            ) != 1 or (not b and x["combined"]):
                raise ValueError(("missing change", i))
        elif any(
            key(x[k]) != key(panel[r["id"]][k])
            for k in ("base", "rules", "restored", "explicit", "combined")
        ):
            raise ValueError(("panel", i))
        count["frame"] += 1
        if (i + 1) % 5000 == 0:
            print(i + 1, flush=True)
    if count["frame"] != sum(
        v[0] for v in read_json(D / "design.json")["groups"].values()
    ):
        raise ValueError("frame size")
    print(count)
    write_json(D / "runtime_check.json", dict(count))


if __name__ == "__main__":
    os.umask(0o077)
    check()
