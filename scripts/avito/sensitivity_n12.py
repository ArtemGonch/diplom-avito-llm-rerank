"""Post-hoc sensitivity: omit make from both references and predictions."""

import numpy as np
from run_text2filter_n12 import D, MAKE, read
from run_text2filter_n10 import read_json, filter_key, quality


def sensitivity():
    groups = read_json(D / "design.json")["groups"]
    rows = [r for r in read(D / "test_labels.jsonl") if r["intent"] != "parts"]
    w = np.array([groups[r["group"]][0] / groups[r["group"]][1] for r in rows])

    def subset(keys):
        return [
            {filter_key(v) for k in keys for v in r[k] if v["attr_id"] != MAKE}
            for r in rows
        ]

    return {
        k: quality(subset(["filters"]), subset(columns), w)
        for k, columns in [
            ("locked", ["base"]),
            ("combined", ["base", "model", "unlock"]),
        ]
    }


if __name__ == "__main__":
    print(sensitivity())
