#!/usr/bin/env python3
"""Train and evaluate BX controls, matched Qwen student, and direct Qwen pilot."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import file_digest
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from avito_bx_baseline import PRIMARY_LABEL, TARGETS
from avito_bx_experiment import (
    BTC_SCOPES, FOLLOWUP_SCOPES, PILOT, QWEN_WEIGHTS, SCOPES, cluster_ci,
    row_events, row_features, short_orders, train_students,
)
from avito_bx_rerank import ndcg_delta, norm_scores, rerank_top, stable_key, TOP_K
from bx_qwen_local import fact_lines, profiles, sample_groups, write_json


def from_cache(path, key):
    if not path.exists():
        return {}, {}
    data = json.loads(path.read_text())
    mode = "teacher" if key else "pilot"
    if data["protocol"] != "bx-notext-dec02-v1":
        raise ValueError(f"{path.name} protocol differs from the frozen cohort")
    if Path(data["weights"]).name != "4dcb3d101c2a062e5c1d4bb173588c54ea6c4d25":
        raise ValueError(f"{path.name} has an unexpected model revision")
    cache_keys = [r["serp_x"] for r in data["results"]]
    if len(set(cache_keys)) != len(cache_keys) or len(cache_keys) != data["n"]:
        raise ValueError(f"{path.name} is incomplete or contains duplicate groups")
    expected, strata = sample_groups(path.parent, mode, data["n"])
    if [r["serp_x"] for r in expected] != cache_keys:
        raise ValueError(f"{path.name} keys/order differ from the frozen cohort")
    if strata is not None:
        stored = json.loads((path.parent / "pilot-selection.json").read_text())
        if {s["serp_x"]: s for s in strata} != {s["serp_x"]: s for s in stored}:
            raise ValueError("Stored pilot strata differ from the frozen cohort")
    if mode == "teacher":
        copies = 0
        for input_row, result in zip(expected, data["results"], strict=True):
            order = result.get(key)
            n = len(input_row["candidates"])
            if order is not None:
                if sorted(order) != list(range(n)):
                    raise ValueError("Invalid cached teacher permutation")
                prompt_order = sorted(range(n), key=lambda i: stable_key(f'{result["serp_x"]}:{i}', "prompt"))
                copies += order == prompt_order
        data["prompt_order_copies"] = copies
    else:
        for input_row, result in zip(expected, data["results"], strict=True):
            menu, template = profiles(input_row)
            chosen = result["llm_facts"]
            if result["template_facts"] != [menu[i] for i in template]:
                raise ValueError("Cached template facts differ from their source")
            if len(chosen) > 3 or len({f["field"] for f in chosen}) != len(chosen) or any(
                f not in menu for f in chosen
            ):
                raise ValueError("Cached Qwen facts differ from their source")
    rows = {r["serp_x"]: (r[key] if key else r) for r in data["results"]
            if not key or r.get(key) is not None}
    return rows, data


def fit(db, work, supervised_only, followup_source=None):
    source = followup_source or work
    teacher_path = source / "teacher.json"
    teacher, data = ({}, {}) if supervised_only else from_cache(teacher_path, "teacher")
    train = db.from_parquet(str(source / "train-groups.parquet"))
    if followup_source:
        if not teacher:
            raise ValueError("The follow-up requires the validated frozen teacher cache")
        train.create_view("train_groups")
        db.from_parquet(str(work / "btc-activity.parquet")).create_view("activity")
        train = db.sql("""
            SELECT g.*, a.btc_activity FROM train_groups g
            LEFT JOIN activity a ON a.split = 'train' AND a.serp_x = g.serp_x
        """)
    fit_rows = train.filter("search_at < TIMESTAMP '2026-10-22'").arrow(2048)
    models, counts = train_students((row for b in fit_rows for row in b.to_pylist()), teacher, followup=bool(followup_source))
    dev = train.filter("search_at >= TIMESTAMP '2026-10-22' AND search_at < TIMESTAMP '2026-10-23'")
    cutoff = (train.project("candidates[1].baseline-candidates[2].baseline AS margin")
              .aggregate("quantile_cont(margin,0.25)").fetchall()[0][0])
    alphas = (0., .25, .5, 1., 2.)
    dev_totals = defaultdict(Counter)
    dev_support = 0
    for b in dev.arrow(2048):
        for row in b.to_pylist():
            g = row["gains"]
            if len(set(y for y in g if y is not None)) <= 1:
                continue
            dev_support += 1
            base = list(range(len(g)))
            features = {}
            for name, coefficient in models.items():
                scope = FOLLOWUP_SCOPES[name]
                if not row_events(row, scope) and scope != "none":
                    continue
                if scope not in features:
                    features[scope] = row_features(row, scope)
                x = features[scope]
                raw_score = norm_scores(x @ coefficient)
                for alpha in alphas[1:]:
                    order = rerank_top(x[:, 0] + alpha * raw_score, len(g))
                    if order != base:
                        _, delta, ok, _ = ndcg_delta(g, order)
                        if ok:
                            dev_totals[name][alpha] += delta
    blend = {method: max(alphas, key=lambda a: (dev_totals[method][a], -a)) for method in models}
    if "student_qwen" in models:
        # Keep the BX blend identical to the matched supervised student.
        blend["student_qwen"] = blend["student_history"]
    selection = {}
    if followup_source:
        control = "student_history"
        for name in QWEN_WEIGHTS:
            blend[name] = blend[control]
        qwen_grid = {control: 0., **QWEN_WEIGHTS}
        qwen_chosen = max(qwen_grid, key=lambda n: (dev_totals[n][blend[n]], -qwen_grid[n]))
        btc_chosen = max(BTC_SCOPES, key=lambda n: dev_totals[n][blend[n]])
        with teacher_path.open("rb") as handle:
            teacher_sha256 = file_digest(handle, "sha256").hexdigest()
        selection = {
            "btc_selected": btc_chosen, "qwen_selected": qwen_chosen,
            "qwen_weight": qwen_grid[qwen_chosen], "qwen_grid": qwen_grid,
            "teacher_sha256": teacher_sha256,
        }
    dev_summary = {name: {a: dev_totals[name][a] / dev_support for a in alphas} for name in models}
    if followup_source:
        chosen = set(SCOPES) | {"student_btc_control", btc_chosen, qwen_chosen}
        models = {n: models[n] for n in models if n in chosen}
    path = work / ("models-supervised.json" if supervised_only else "models.json")
    write_json(path, {"coefficients": models, "training_counts": counts,
                      "teacher_valid": len(teacher), "teacher_requested": data.get("n", 0), "gate": cutoff,
                      "teacher_prompt_order_copies": data.get("prompt_order_copies", 0),
                      "blend": blend, "followup_selection": selection,
                      "dev_shortlist_only": {"eligible": dev_support, "delta": dev_summary}})
    print(f"Fitted {len(models)} compact controls; valid teacher groups={len(teacher)}", flush=True)


def init_method():
    return {"delta": 0., "wins": 0, "losses": 0, "reordered_gains": 0}



def profile_case(row, decision, orders):
    candidates = row["candidates"]
    choice = decision["llm_facts"]
    evidence = []
    for fact in choice:
        field = fact["field"]
        observations = [event for event in row["events"] if event.get(field) is not None]
        if not isinstance(fact["value"], list):
            observations = [event for event in observations if event[field] == fact["value"]]
        evidence.append({
            "field": field, "count": fact["support"],
            "support_days_before_search": [round(event["days"], 1) for event in observations[:3]],
        })
    profile_order = orders["qwen_listwise_profile"]
    return {
        "history_items": len(row["events"]),
        "template_facts": fact_lines(decision["template_facts"], range(len(decision["template_facts"]))),
        "llm_facts": fact_lines(choice, range(len(choice))),
        "evidence": evidence,
        "candidates": [{
            "from": i+1, "to": profile_order.index(i)+1,
            **{name: candidate.get(name) for name in ("brand", "model", "price", "year", "mileage")},
        } for i, candidate in enumerate(candidates)],
        "listwise_positions": [i+1 for i in profile_order],
        "match_positions": [i+1 for i in orders["match_profile"]],
    }


def evaluate(db, work, mode, supervised_only, followup_source=None):
    source = followup_source or work
    model_path = work / ("models-supervised.json" if supervised_only else "models.json")
    model = json.loads(model_path.read_text())
    decisions, pilot = ({}, {}) if mode == "full" else from_cache(work / "pilot.json", None)
    if mode == "pilot" and not decisions:
        raise ValueError("Completed pilot required")
    selection = model.get("followup_selection", {})
    if bool(selection) != bool(followup_source):
        raise ValueError("The model selection and invocation must use the same follow-up protocol")
    counts = Counter()
    weights = Counter()
    base_sum = Counter()
    clusters = defaultdict(lambda: defaultdict(lambda: [0., 0.]))
    metrics = defaultdict(lambda: defaultdict(init_method))
    positions = []
    cases = []
    columns = ["previous_item", "top_brand", *model["coefficients"]]
    if mode == "pilot":
        columns += list(PILOT)
    db.from_parquet(str(source / "test-groups.parquet")).create_view("shortlists")
    db.from_parquet(str(source / "test-ranked.parquet")).create_view("ranked")
    where = ""
    if mode == "pilot":
        pilot_selection = json.loads((work / "pilot-selection.json").read_text())
        if set(decisions) != {r["serp_x"] for r in pilot_selection}:
            raise ValueError("Pilot score keys differ from the frozen cohort")
        strata_n = Counter(r["suitable"] for r in pilot_selection)
        row_weights = {r["serp_x"]: r["population"] / strata_n[r["suitable"]] for r in pilot_selection}
        import pyarrow as pa
        db.register("pilot_keys", pa.table({"serp_x": list(decisions)}))
        where = "WHERE serp_x IN (SELECT serp_x FROM pilot_keys)"
    else:
        row_weights = {}
    columns_sql = ", ".join(f"list({label} ORDER BY pos) AS {label}" for label in TARGETS)
    db.execute(f"""CREATE TEMP TABLE gains AS
        SELECT serp_x, {columns_sql}, list(source_row_index ORDER BY pos) AS keys
        FROM ranked {where} GROUP BY serp_x""")
    n_rows = n_groups = 0
    valid = Counter()
    db.from_parquet(str(source / "test-btc.parquet")).create_view("btc")
    inputs = "FROM shortlists JOIN gains USING (serp_x) LEFT JOIN btc USING (serp_x)"
    projection = "*"
    if selection:
        db.from_parquet(str(work / "btc-activity.parquet")).create_view("activity")
        projection = "shortlists.*, gains.* EXCLUDE (serp_x), btc.btc_events, a.btc_activity"
        inputs += " LEFT JOIN activity a ON a.split = 'test' AND shortlists.serp_x = a.serp_x"
    for batch in db.sql(f"SELECT {projection} {inputs}").arrow(1024):
        for row in batch.to_pylist():
            n_groups += 1
            keys = row["keys"]
            n_rows += len(keys)
            serp = row["serp_x"]
            w = row_weights.get(serp, 1)
            decision = decisions.get(serp)
            orders = short_orders(row, model["coefficients"], decision, model["gate"], model["blend"])
            if orders.keys() != set(columns):
                raise ValueError("Prediction missing a configured method")
            short = min(TOP_K, len(keys))
            if keys[:short] != [c["source_row_index"] for c in row["candidates"]]:
                raise ValueError("Candidate positions do not match frozen source")
            bx = list(range(short))
            for name, order in orders.items():
                valid[f"{name}_changed"] += order != bx
            profile_availability = {}
            if decision:
                for key in ("pointwise", "listwise_plain", "listwise_template", "listwise_llm",
                            "template_facts", "llm_facts"):
                    valid[key] += bool(decision.get(key))
                template_k = len(decision.get("template_facts", []))
                llm_k = len(decision.get("llm_facts", []))
                profile_availability = {
                    "direct_profile_vs_template": bool(decision.get("listwise_template")
                                                       and decision.get("listwise_llm")),
                    "match_profile_vs_template": bool(template_k and llm_k),
                }
                for name, available in profile_availability.items():
                    valid[f"{name}_common"] += available
                    valid[f"{name}_same_k"] += available and template_k == llm_k
            top = [{name: -order.index(i)-1 for name, order in orders.items()} for i in bx]
            positions.extend({"source_row_index": keys[i], **top[i]} for i in bx)
            user_key = row["user_id"] if row["user_id"] and row["user_id"] > 0 else serp
            for label in TARGETS:
                g = row[label]
                baseline, _, ok, _ = ndcg_delta(g, bx)
                if not ok:
                    continue
                counts[label] += 1
                weights[label] += w
                base_sum[label] += w * baseline
                primary = {}
                for name, order in orders.items():
                    delta, reordered = 0., False
                    if order != bx:
                        _, delta, _, reordered = ndcg_delta(g, order)
                    item = metrics[label][name]
                    item["delta"] += w * delta
                    item["wins"] += delta > 1e-14
                    item["losses"] += delta < -1e-14
                    item["reordered_gains"] += reordered
                    if label == PRIMARY_LABEL:
                        primary[name] = delta
                if label == PRIMARY_LABEL:
                    if "student_qwen" in primary:
                        primary["teacher_over_control"] = primary["student_qwen"] - primary["student_history"]
                    if selection:
                        primary["btc_selected_over_control"] = (
                            primary[selection["btc_selected"]] - primary["student_btc_control"]
                        )
                        primary["qwen_selected_over_control"] = (
                            primary[selection["qwen_selected"]] - primary["student_history"]
                        )
                    if decision:
                        pairs = {
                            "direct_profile_vs_template": ("qwen_listwise_profile", "qwen_listwise_template"),
                            "match_profile_vs_template": ("match_profile", "match_template"),
                        }
                        for name, (left, right) in pairs.items():
                            delta = primary[left] - primary[right]
                            primary[name] = delta
                            if profile_availability[name]:
                                valid[f"{name}_primary_common"] += 1
                                primary[f"{name}_common"] = delta
                                if template_k == llm_k:
                                    valid[f"{name}_primary_same_k"] += 1
                                    primary[f"{name}_same_k"] = delta
                    for name, delta in primary.items():
                        record = clusters[name][user_key]
                        record[0] += w * delta
                        record[1] += w
            if decision and decision.get("llm_facts") and orders["qwen_listwise_profile"] != bx:
                cases.append((serp, profile_case(row, decision, orders)))
            if n_groups % 25000 == 0:
                print(f"{mode}: evaluated {n_groups} groups", flush=True)
    import pyarrow as pa
    db.register("position_scores", pa.Table.from_pylist(positions))
    artifact = f"{mode}-supervised" if supervised_only else mode
    path = work / f"{artifact}-scores.parquet"
    temporary = path.with_suffix(".tmp")
    db.execute(f"""COPY (SELECT r.source_row_index,
        {", ".join(f"coalesce(p.{col},-r.pos) AS {col}" for col in columns)}
        FROM ranked r LEFT JOIN position_scores p USING(source_row_index)
        {"WHERE r.serp_x IN (SELECT serp_x FROM pilot_keys)" if mode == "pilot" else ""}
        ) TO ? (FORMAT PARQUET, COMPRESSION ZSTD)""", [str(temporary)])
    temporary.chmod(0o600)
    temporary.replace(path)
    output = {
        "protocol": {
            "rerank_top_k": TOP_K, "fit_dates": ["2026-10-18", "2026-10-21"],
            "dev_date": "2026-10-22", "test_dates": ["2026-10-23", "2026-10-25"],
            "train_label_timestamp": "not provided", "claim_scope": "offline retrospective",
            "strict_history": "BTC/contact only before the query, strict known load time for price",
            "retrospective_history": "adds attributes effective by event/query; ingestion time unverified",
            "pilot_strata": ("Primary eligible/other, inverse inclusion weighting" if pilot else None),
            "history_windows_days": {"profiles": 30, "BTC_controls": 7},
            "profile_max_items": 40,
        },
        "groups": n_groups, "candidates": n_rows, "teacher_valid": model["teacher_valid"],
        "teacher_requested": model["teacher_requested"], "training_counts": model["training_counts"],
        "teacher_prompt_order_copies": model.get("teacher_prompt_order_copies", 0),
        "score_coverage": dict(valid), "primary_label": PRIMARY_LABEL, "metrics": {},
        "teacher_over_control_ci": cluster_ci(clusters["teacher_over_control"]),
        "blend": model["blend"],
    }
    for label in TARGETS:
        baseline = base_sum[label] / weights[label] if weights[label] else None
        variants = {}
        for name in columns:
            u = metrics[label][name]
            delta = u["delta"] / weights[label] if weights[label] else None
            variants[name] = {**u, "delta": delta, "ndcg": baseline + delta if baseline is not None else None}
            if label == PRIMARY_LABEL:
                variants[name]["ci95"] = cluster_ci(clusters[name])
        output["metrics"][label] = {"eligible": counts[label], "baseline": baseline, "variants": variants}
    if selection:
        output["protocol"]["claim_scope"] = "exploratory replay on a previously examined test"
        output["protocol"]["btc_followup"] = "BTC only, before search_at, maximum 40 distinct items"
        output["followup_selection"] = selection
        output["followup_paired"] = {
            name: {"delta": sum(d for d, _ in clusters[name].values()) /
                            sum(n for _, n in clusters[name].values()),
                   "ci95": cluster_ci(clusters[name]), "eligible": counts[PRIMARY_LABEL]}
            for name in ("btc_selected_over_control", "qwen_selected_over_control")
        }
    if pilot:
        output["qwen"] = {"seconds": pilot["seconds"], "stats": pilot["stats"],
                          "requested": pilot["n"], "model_revision": Path(pilot["weights"]).name}
        output["profile_paired"] = {}
        for name in ("direct_profile_vs_template", "match_profile_vs_template"):
            output["profile_paired"][name] = {}
            for scope, support in (("all", counts[PRIMARY_LABEL]), ("common", valid[f"{name}_primary_common"]),
                                   ("same_k", valid[f"{name}_primary_same_k"])):
                source = name if scope == "all" else f"{name}_{scope}"
                values = clusters[source]
                population_weight = sum(n for _, n in values.values())
                output["profile_paired"][name][scope] = {
                    "delta": sum(d for d, _ in values.values()) / population_weight if population_weight else None,
                    "ci95": cluster_ci(values), "eligible": support,
                }
        write_json(work / "profile-cases.json", [c for _, c in sorted(cases)[:3]])
    write_json(work / f"{artifact}-metrics.json", output)
    print(f"{mode}: completed {n_groups} groups and {n_rows} candidates", flush=True)


def main():
    import duckdb

    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--supervised-only", action="store_true")
    parser.add_argument("--followup-source", type=Path, help="Frozen prior shortlist and Qwen cache directory")
    parser.add_argument("mode", choices=("fit", "full", "pilot"))
    args = parser.parse_args()
    if args.followup_source and (args.supervised_only or args.mode == "pilot" or
                                 args.followup_source.resolve() == args.work.resolve()):
        parser.error("Use a separate work directory and fit/full mode for the follow-up")
    with duckdb.connect(config={"threads": 4, "memory_limit": "4GB"}) as db:
        if args.mode == "fit":
            fit(db, args.work, args.supervised_only, args.followup_source)
        else:
            evaluate(db, args.work, args.mode, args.supervised_only, args.followup_source)


if __name__ == "__main__":
    main()
