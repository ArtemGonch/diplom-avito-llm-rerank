"""Score the independent confirmation of catalog relations on the N7 challenge."""

import argparse
from collections import Counter
import json
from pathlib import Path

from run_text2filter_n7 import ROOT, write_json
from text2filter_n6_reference import index
from text2filter_n7_experiment import retrieval


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=ROOT / "reports/text2filter_n7")
    parser.add_argument("--archive", type=Path, default=ROOT / "data/text2filter/text_queries_filters.zip")
    args = parser.parse_args()
    sealed = args.run / "sealed"
    ref = index(sealed / "generation_reference.jsonl")
    manifest = index(sealed / "challenge_manifest.jsonl")
    expected = {key: r["query"] for key, r in manifest.items() if r["group"] == "generation_hint"}
    if {key: r["query"] for key, r in ref.items()} != expected:
        raise ValueError("Generation audit must cover every frozen generation-hint query")
    cards = json.loads((args.run / "generation_cards.json").read_text())
    values = {row["value_id"]: row["name"] for row in cards}
    rows = []
    for row in ref.values():
        query, value, evidence = row["query"], row["generation_id"], row["evidence"]
        if row["status"] == "confirmed":
            if value not in values or not evidence or query.count(evidence) != 1:
                raise ValueError("Confirmed generation needs a valid value and unique query evidence")
            start = query.index(evidence)
            filters = [{"attr_id": "110005", "attr_name": "Поколение", "value_id": value, "value_name": values[value],
                        "start": start, "end": start + len(evidence), "evidence": evidence}]
        else:
            if value is not None:
                raise ValueError("Unconfirmed annotations cannot contain target ids")
            filters = []
        rows.append({"id": row["id"], "query": query, "intent": "unassigned", "filters": filters, "unresolved": []})
    _, diagnostics, _ = retrieval(args, rows, ("sparse_direct", "dense_direct", "hybrid_direct"))
    write_json(args.run / "generation_reference_metrics.json", {
        **diagnostics, "reference_status": Counter(row["status"] for row in ref.values()),
    })


if __name__ == "__main__":
    main()
