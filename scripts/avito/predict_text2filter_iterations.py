#!/usr/bin/env python3
"""Compare v3 with the independently confirmed Text2Filter iteration."""

import argparse
import json
from pathlib import Path

from run_text2filter_iterations import ROOT, V3_THRESHOLD, base_runner, fingerprint, read_json, seal, setup, transform


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query", help="UsedCars query in free text")
    parser.add_argument("--archive", type=Path, default=ROOT / "data/text2filter/text_queries_filters.zip")
    parser.add_argument("--run", type=Path, default=ROOT / "reports/text2filter_iterations")
    args = parser.parse_args()
    args.run = args.run.resolve()
    args.archive = args.archive.resolve()

    if seal(args) != read_json(args.run / "seal.json"):
        raise ValueError("Frozen experiment inputs differ")
    config = read_json(args.run / "candidate.json")
    metrics = args.run / "metrics.json"
    confirmed = ROOT / "results/current/metrics/avito_text2filter_iterations_20261209.json"
    if fingerprint(metrics) != fingerprint(confirmed):
        raise ValueError("Local metrics differ from the independently checked result")
    fresh = read_json(metrics)["fresh"]
    accepted = []
    for step in fresh["rounds"]:
        if not step["accepted"]:
            break
        accepted.append(step["step"])
    if accepted != config["chain"][:len(accepted)] or fresh["accepted"] != (accepted or ["v3"])[-1]:
        raise ValueError("Accepted stages do not match the frozen chain")

    catalog, index, linkers = setup(args)
    aliases = {term: index.cards[tuple(key)] for term, key in config["aliases"].items()}
    output = {"query": args.query, **base_runner(catalog)(args.query, at=V3_THRESHOLD)}
    opts = linkers["exact_guarded"](catalog, args.query)[1] if "verifier" in accepted else ()
    arms = {"v3": output}
    for step in accepted:
        output = transform(step, output, opts, catalog, index, config, aliases)
        arms[step] = output
    print(json.dumps({"confirmed": fresh["accepted"], "parses": arms}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
