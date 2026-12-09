"""Verify Astra assignments and report paired N6 replay."""

from collections import Counter
import csv
import io
import json
from zipfile import ZipFile

from text2filter_n6_reference import atomic_rows, catalog_ids, index, semantic_sets, validated
from avito_text2filter.n7 import INTENTS, classify_intent
from avito_text2filter.n7_eval import compare, mask_audit
from avito_text2filter.study import filter_key


def years_from_catalog(archive):
    with ZipFile(archive) as source, io.TextIOWrapper(source.open("attribute_values.csv"), encoding="utf-8") as file:
        return {r["value_id"]: int(r["value_name"]) for r in csv.DictReader(file)
                if r["attribute_id"] == "110002" and r["value_name"].isdigit()}


def canonicalize(row, years):
    filters = []
    for item in row["filters"]:
        if str(item["attr_id"]) == "110002" and str(item.get("value_id")) in years:
            year = years[str(item["value_id"])]
            converted = {key: value for key, value in item.items() if key not in {"value_id", "value_name"}}
            filters.append({**converted, "attr_id": "164669", "min": year, "max": year,
                            "min_inclusive": True, "max_inclusive": True})
        else:
            filters.append(item)
    return {**row, "filters": filters}


def check_intent(labels, packet):
    if labels.keys() != packet.keys():
        raise ValueError("Intent labels must cover their assignment exactly")
    for uid, row in labels.items():
        if (row["query"] != packet[uid]["query"] or row["intent"] not in INTENTS
                or not row.get("intent_reason")):
            raise ValueError("Invalid intent label")


def n6_replay(run, archive):
    old = run.parent / "text2filter_n6"
    sealed = old / "sealed"
    scope = index(run / "n6_intent.jsonl")
    check_intent(scope, index(sealed / "test_blind.jsonl"))
    gold = list(index(sealed / "test_labels.jsonl").values())
    manifest = [r for r in index(sealed / "manifest.jsonl").values() if r["split"] == "test"]
    names = ("v3", "n6_frozen", "n6_control", "n6_qwen", "n6_control_fixed", "n6_qwen_fixed")
    arms = {name: list(index(old / f"pred_{name}.jsonl").values()) for name in names}
    full = compare(gold, arms, manifest, draws=1000)
    old_metrics = json.loads((old / "metrics.json").read_text())
    for name in names:
        for metric in ("filter_precision", "filter_recall", "exact_filters"):
            obtained = full["models"][name]["families"][metric]
            if abs(obtained - old_metrics["metrics"][name]["families"][metric]) > 1e-10:
                raise ValueError(f"N6 replay mismatch: {name}, {metric}")
    clean = [row for row in gold if scope[row["id"]]["intent"] != "parts"]
    manual_mask = list(index_mask(run / "parts_mask.jsonl"))
    mask, errors = mask_audit(list(scope.values()), manual_mask, manifest)
    atomic_rows(run / "n6_mask_errors.jsonl", errors)
    return {"scope": Counter(r["intent"] for r in scope.values()), "original": full,
            "clean": compare(clean, arms, manifest, draws=1000), "mask_audit": mask,
            "automatic_clean": compare(
                [r for r in gold if classify_intent(r["query"])[0] != "parts"], arms, manifest, draws=1000)}


def index_mask(path):
    with path.open() as file:
        for line in file:
            yield json.loads(line)


def signature(row):
    return (*semantic_sets(row), row["intent"])


def reconcile_n7(run, archive, split, *, directory=None):
    if directory is None:
        directory = run if split == "dev" else run / "sealed"
    allowed = catalog_ids(archive)
    years = years_from_catalog(archive)
    manifest = index(directory / f"{split}_manifest.jsonl")
    primary = {group: index(directory / f"{split}_{group}_blind.jsonl") for group in ("a", "b")}
    labels = {}
    overlap = {}
    if primary["a"].keys() & primary["b"].keys() or (
        primary["a"].keys() | primary["b"].keys()
    ) != manifest.keys():
        raise ValueError(f"{split}: primary packets do not partition frozen assignment")
    for group, other in (("a", "b"), ("b", "a")):
        for second in ("", "_overlap"):
            prefix = f"{split}_{group}{second}"
            packet = index(directory / f"{prefix}_blind.jsonl")
            if second and (not packet.keys() <= primary[other].keys()
                           or len(packet) < (len(primary[other])+4)//5):
                raise ValueError(f"{split}: invalid independent overlap packet")
            if any(row["query"] != manifest[uid]["query"] for uid, row in packet.items()):
                raise ValueError(f"{split}: assignment text differs from frozen manifest")
            rows = validated(directory, f"{prefix}_labels", packet, allowed)
            check_intent(rows, packet)
            (overlap if second else labels).update({uid: canonicalize(row, years) for uid, row in rows.items()})
    disagreements = [uid for uid in overlap if signature(labels[uid]) != signature(overlap[uid])]
    assignment = {uid: {"id": uid, "query": labels[uid]["query"]} for uid in disagreements}
    atomic_rows(directory / f"{split}_arb_blind.jsonl", assignment.values())
    arb_name = f"{split}_arb_labels"
    resolved = not assignment or (directory / f"{arb_name}.jsonl").is_file()
    if resolved and assignment:
        arbitration = validated(directory, arb_name, assignment, allowed)
        check_intent(arbitration, assignment)
        labels.update({uid: canonicalize(row, years) for uid, row in arbitration.items()})
    if resolved:
        atomic_rows(directory / f"{split}_labels.jsonl", labels.values())
    return {"primary": len(labels), "overlap": len(overlap), "disagreed": len(disagreements),
            "complete": resolved}


def n6_quality(run, archive):
    allowed = catalog_ids(archive)
    years = years_from_catalog(archive)
    packet = index(run / "n6_audit_blind.jsonl")
    labels = {group: validated(run, f"n6_audit_{group}_labels", packet, allowed) for group in ("a", "b")}
    for rows in labels.values():
        check_intent(rows, packet)
    a, b = ({uid: canonicalize(row, years) for uid, row in arm.items()} for arm in labels.values())
    disagreements = [uid for uid in a if signature(a[uid]) != signature(b[uid])]
    assignment = {uid: packet[uid] for uid in disagreements}
    atomic_rows(run / "n6_arb_blind.jsonl", assignment.values())
    resolved = not assignment or (run / "n6_arb_labels.jsonl").exists()
    arb = validated(run, "n6_arb_labels", assignment, allowed) if resolved and assignment else {}
    if arb:
        check_intent(arb, assignment)
        arb = {uid: canonicalize(row, years) for uid, row in arb.items()}
    olddir = run.parent / "text2filter_n6" / "sealed"
    historical = index(olddir / "test_labels.jsonl")
    intent = index(run / "n6_intent.jsonl")
    source = index(olddir / "manifest.jsonl")
    audits = index(run / "n6_audit_manifest.jsonl")
    totals, attributes, historical_matches, intent_matrix = Counter(), {}, Counter(), Counter()
    examples = []
    for uid in packet:
        w = 1 / (audits[uid]["audit_probability"] * source[uid]["study"]["probability"])
        sa, sb = signature(a[uid]), signature(b[uid])
        totals.update(weight=w, filter_set_matches=w*(sa[0] == sb[0]),
                      hidden_matches=w*(sa[1] == sb[1]), intent_matches=w*(sa[2] == sb[2]))
        intent_matrix[f"{sa[2]}|{sb[2]}"] += w
        final = arb.get(uid, a[uid] if uid not in disagreements else None)
        if uid in disagreements:
            examples.append({"query": packet[uid]["query"], "a": a[uid], "b": b[uid], "arbiter": final})
        if final:
            ref_filters, ref_hidden, ref_intent = signature(final)
            old_filters, old_hidden = semantic_sets(historical[uid])
            historical_matches.update(weight=w, filter_set_matches=w*(ref_filters == old_filters),
                                      hidden_matches=w*(ref_hidden == old_hidden),
                                      intent_matches=w*(ref_intent == intent[uid]["intent"]))
            for key, name in [(key, "tp") for key in ref_filters & old_filters] + [
                (key, "fn") for key in ref_filters - old_filters
            ] + [(key, "fp") for key in old_filters - ref_filters]:
                attributes.setdefault(key[0], Counter())[name] += w
    atomic_rows(run / "n6_audit_examples.jsonl", examples)
    known = index(run / "n6_known_disputes_blind.jsonl")
    names = [name for name in ("a", "b") if (run / f"n6_known_disputes_{name}_labels.jsonl").exists()]
    verified = [validated(run, f"n6_known_disputes_{name}_labels", known, allowed) for name in names]
    if len(verified) == 2:
        atomic_rows(run / "n6_known_dispute_examples.jsonl", [
            {"query": row["query"], "a": verified[0][uid], "b": verified[1][uid], "arbiter": historical[uid]}
            for uid, row in known.items()
        ])
    return {"n": len(packet), "disagreed": len(disagreements), "complete": resolved, "weighted": totals,
            "known_cases": len(known), "known_rechecks": len(verified),
            "historical_vs_reaudit": historical_matches, "historical_by_attribute": attributes,
            "intent_matrix": intent_matrix}
