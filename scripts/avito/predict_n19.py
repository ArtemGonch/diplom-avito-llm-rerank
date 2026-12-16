"""Use the most recent accepted version. No per-query LLM or network calls."""

import argparse, json
from predict_n18 import Final
from seal_n19 import D, read_json, restrict


class Selected:
    def __init__(self):
        self.version = read_json(D / "aggregate.json")["choice"]
        self.system = Final()

    def predict(self, q):
        out = self.system.predict(q)
        current = out[
            {"N14": "base", "N17": "rules", "N18": "combined", "N19": "combined"}[
                self.version
            ]
        ]
        return restrict(out["base"], current) if self.version == "N19" else current


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("query")
    args = cli.parse_args()
    m = Selected()
    print(
        json.dumps(
            dict(version=m.version, filters=m.predict(args.query)),
            ensure_ascii=False,
            indent=2,
        )
    )
