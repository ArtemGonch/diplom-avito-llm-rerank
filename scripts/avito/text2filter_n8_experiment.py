"""Measure N8 proposals, freeze a development winner, and replay the report."""

from collections import Counter, defaultdict
import json
from statistics import NormalDist, median, quantiles, variance
from time import perf_counter

from avito_text2filter import Catalog
from avito_text2filter.n6 import proposals_v6, spelling_key
from avito_text2filter.n7_eval import compare, decision
from avito_text2filter.n8 import select_candidate
from avito_text2filter.n8_linker import IDENTITY, IdentityIndex
from avito_text2filter.study import assemble, evaluate as summarize, filter_key
from build_meeting_report import render
from run_text2filter_n5 import V3_THRESHOLD
from run_text2filter_n6 import batch_predictions
from run_text2filter_n7 import ROOT, catalog_values, fingerprint, write_json
from text2filter import proposals_v3, read_rows
from text2filter_n6_reference import atomic_rows
from text2filter_n7_report import METRIC_NAMES, display_metric_table, filters, pct, pp, table


V3 = ROOT / "checkpoints/text2filter_v3_verified_qwen_20261126"
STEPS = 300
ARMS = {
    "v3": ("v3", V3_THRESHOLD), "n6_frozen": ("v6", V3_THRESHOLD),
    "n8_exact": ("exact", V3_THRESHOLD), "n8_search": ("search", V3_THRESHOLD),
    "n8_exact_guarded": ("exact_guarded", V3_THRESHOLD),
    "n8_search_98": ("search", .98), "n8_search_95": ("search", .95),
}
TITLE = {"v3": "BERT v3", "n6_frozen": "N6 и замороженный v3",
         "n8_exact_guarded": "N8, точный поиск с проверкой контекста",
         "n8_exact": "N8, точные совпадения", "n8_search": "N8, поиск вариантов",
         "n8_search_98": "N8, поиск при пороге 0,98", "n8_search_95": "N8, поиск при пороге 0,95",
         "n8_control": "N8, обученный BERT", "n8_silver": "N8, BERT с метками Qwen",
         "json": "Qwen, JSON", "logits": "Qwen, решение по вероятностям",
         "logits_listings": "Qwen, вероятности и объявления"}


def setup(args):
    source = catalog_values(args.archive)
    catalog = Catalog(source)
    history = args.run.parent / "text2filter_n6/train_reference.jsonl"
    search = IdentityIndex(catalog, source, read_rows(history))

    def variants(fuzzy, guarded=False):
        def propose(cat, query):
            baseline, options = proposals_v3(cat, query)
            return baseline, search.proposals(query, baseline, options, fuzzy=fuzzy, guarded=guarded)
        return propose

    return catalog, search, {"v3": proposals_v3, "v6": proposals_v6,
                             "exact": variants(False), "search": variants(True),
                             "exact_guarded": variants(False, guarded=True)}


def diagnose(args):
    catalog, search, linkers = setup(args)
    n6 = args.run.parent / "text2filter_n6"
    n7 = args.run.parent / "text2filter_n7/sealed"
    n6_intent = {r["id"]: r["intent"] for r in read_rows(args.run.parent / "text2filter_n7/n6_intent.jsonl")}
    n6_pred = {r["id"]: r["filters"] for r in read_rows(n6 / "pred_v3.jsonl")}
    n6_cases = [{"query": r["query"], "intent": n6_intent[r["id"]], "gold": r["filters"],
                 "prediction": {"v3": n6_pred[r["id"]]}} for r in read_rows(n6 / "sealed/test_labels.jsonl")]
    totals = {}
    detail = []
    for split, rows in (("N6", n6_cases), ("N7", read_rows(n7 / "test_examples.jsonl"))):
        counts = Counter()
        for row in rows:
            if row["intent"] == "parts":
                continue
            query = row["query"]
            baseline, original = proposals_v3(catalog, query)
            output = set(map(filter_key, row["prediction"]["v3"]))
            proposals = set(map(filter_key, original))
            exact = set(map(filter_key, linkers["exact"](catalog, query)[1]))
            fuzzy = set(map(filter_key, linkers["search"](catalog, query)[1]))
            v6 = set(map(filter_key, linkers["v6"](catalog, query)[1]))
            for gold in row["gold"]:
                key = filter_key(gold)
                if key in output:
                    continue
                counts["misses"] += 1
                reason = "selection" if key in proposals else "proposal"
                counts[reason] += 1
                if reason != "proposal" or key[0] not in IDENTITY:
                    continue
                trace = Counter()
                search.proposals(query, baseline, original, fuzzy=True, trace=trace)
                counts["identity_missing"] += 1
                card = search.cards.get((key[0], key[2]))
                canonical = card is not None and spelling_key(card.value_name) == spelling_key(gold["evidence"])
                counts["canonical_missing"] += canonical
                counts["in_catalog"] += card is not None
                counts["recovered_v6"] += key in v6
                counts["recovered_exact"] += key in exact
                counts["recovered_search"] += key in fuzzy
                detail.append({"sample": split, "query": query, "gold": gold, "canonical": canonical,
                               "recovered_exact": key in exact, "recovered_search": key in fuzzy, "trace": trace})
        totals[split] = counts
    write_json(args.run / "diagnostic.json", totals)
    atomic_rows(args.run / "diagnostic_cases.jsonl", detail)
    print(json.dumps(totals))


def prediction_runs(args, manifest, arms):
    from avito_text2filter.student import student_runner

    catalog, search, linkers = setup(args)
    results, runtime, proposals = {}, {}, {}
    checkpoints = {name: args.run / name if name in {"n8_control", "n8_silver"} else V3 for name in arms}
    by_proposal = {}
    for name in arms:
        method, threshold = (ARMS | {"n8_control": ("search", V3_THRESHOLD),
                                     "n8_silver": ("search", V3_THRESHOLD)})[name]
        propose = linkers[method]
        if method not in by_proposal:
            by_proposal[method] = {row["id"]: propose(catalog, row["query"])[1] for row in manifest}
        proposals[name] = by_proposal[method]
        infer = student_runner(catalog, checkpoints[name], propose, assemble, allow_linked=True)
        results[name] = batch_predictions(infer, manifest, threshold)
        infer(manifest[0]["query"], at=threshold)
        timings = []
        for row in manifest[:100]:
            start = perf_counter()
            infer(row["query"], at=threshold)
            timings.append(1000 * (perf_counter() - start))
        runtime[name] = {"median": median(timings), "p95": quantiles(timings, n=20, method="inclusive")[-1]}
        print(f"N8 {name}: {len(results[name])} queries", flush=True)
    return results, runtime, proposals, search, catalog


def candidate_metrics(gold, options, catalog_ids):
    total = Counter({key: 0 for key in ("gold", "catalogued", "in_budget", "hit_1", "hit_5", "hit_10")})
    for row in gold:
        ranked = [filter_key(value) for value in options[row["id"]] if value["attr_id"] in IDENTITY]
        unique = list(dict.fromkeys(ranked))
        for field in row["filters"]:
            key = filter_key(field)
            if key[0] not in IDENTITY:
                continue
            total["gold"] += 1
            total["catalogued"] += (key[0], key[2]) in catalog_ids
            total["in_budget"] += key in unique
            for k in (1, 5, 10):
                total[f"hit_{k}"] += key in unique[:k]
    return dict(total) | {"recall_after_budget": total["in_budget"] / total["gold"] if total["gold"] else None,
                          "recall_catalogued": total["in_budget"] / total["catalogued"] if total["catalogued"] else None}


def genuine_shortlist(gold, search, catalog):
    total = Counter()
    for row in gold:
        query = row["query"]
        base, original = proposals_v3(catalog, query)
        ranks = []
        search.proposals(query, base, original, fuzzy=True, ranked_spans=ranks)
        keys = [[filter_key(field) for field in ranked] for ranked in ranks]
        for field in row["filters"]:
            key = filter_key(field)
            if key[0] not in IDENTITY:
                continue
            total["gold"] += 1
            total["catalogued"] += (key[0], key[2]) in search.cards
            for k in (1, 5, 10):
                total[f"hit_{k}"] += any(key in ranked[:k] for ranked in keys)
    return dict(total)


def read_gold(directory, split):
    manifest = read_rows(directory / f"{split}_manifest.jsonl")
    gold = read_rows(directory / f"{split}_labels.jsonl")
    if len(gold) != len(manifest) or {r["id"]: r["query"] for r in gold} != {
        r["id"]: r["query"] for r in manifest
    }:
        raise ValueError(f"{split} gold must match every assigned query")
    return manifest, gold


def freeze_inputs(args, candidate):
    paths = [args.archive, args.run / "design.json", args.run / "dev_manifest.jsonl",
             args.run / "dev_labels.jsonl", args.run / "sealed/test_manifest.jsonl",
             args.run.parent / "text2filter_n6/train_reference.jsonl", args.run / "teacher_audit_metrics.json"]
    if candidate != "v3":
        paths.append(args.run / "sealed/test_labels.jsonl")
    paths += [p for p in V3.iterdir() if p.suffix in {".json", ".safetensors"}]
    if candidate in {"n8_control", "n8_silver"}:
        paths += [p for p in (args.run / candidate).iterdir() if p.suffix in {".json", ".safetensors"}]
    paths += list((ROOT / "src/avito_text2filter").glob("*.py"))
    paths += list((ROOT / "scripts/avito").glob("*text2filter_n8*.py"))
    paths += [ROOT / "scripts/avito" / name for name in (
        "text2filter.py", "run_text2filter_n5.py", "run_text2filter_n6.py", "run_text2filter_n7.py",
    )]
    return {str(path.resolve().relative_to(ROOT) if path.resolve().is_relative_to(ROOT) else path.resolve()):
            fingerprint(path) for path in sorted(set(paths))}


def verified_freeze(args):
    frozen = json.loads((args.run / "frozen.json").read_text())
    if freeze_inputs(args, frozen["candidate"]) != frozen["inputs"]:
        raise ValueError("Frozen experiment inputs differ")
    return frozen


def projected_recall_power(manifest, gold, predictions, candidate, strata):
    """Project the paired recall standard error from development discordance."""
    base, new = (
        {r["id"]: set(map(filter_key, r["filters"])) for r in predictions[arm]}
        for arm in ("v3", candidate)
    )
    by_id = {r["id"]: r for r in manifest}
    grouped = defaultdict(list)
    for row in gold:
        expected = set(map(filter_key, row["filters"]))
        key = row["id"]
        stratum = by_id[key]["study"]["stratum"]
        grouped[stratum].append((len(expected & new[key]) - len(expected & base[key]), len(expected)))
    denominator = sum(strata[h]["families"] * sum(n for _, n in block) / len(block)
                      for h, block in grouped.items())
    if not denominator:
        return {}
    results = {}
    normal = NormalDist()
    for size in (800, 1200):
        sampled = sum(min(4, frame["families"]) for h, frame in strata.items() if h not in grouped)
        scale = (size - sampled) / max(1, sum(strata[h]["test"] for h in grouped))
        var = 0.
        for h, block in grouped.items():
            n_h = max(1, min(strata[h]["families"], round(strata[h]["test"] * scale)))
            count = strata[h]["families"]
            residual = [delta - .03 * n for delta, n in block]
            var += (count**2 * (1 - n_h/count) * variance(residual) / n_h) if len(block) > 1 else 0
        se = var**.5 / denominator
        results[str(size)] = {"se": se, "power_at_3pp": normal.cdf(.03/se - 1.96) if se else None,
                              "minimum_delta_for_80pct_power": se * (1.96 + normal.inv_cdf(.8)) if se else None}
    return results


def develop(args):
    if (args.run / "frozen.json").exists():
        print(f"Already frozen: {verified_freeze(args)['candidate']}")
        return
    manifest, gold = read_gold(args.run, "dev")
    audit_file = args.run / "teacher_audit_metrics.json"
    teacher = json.loads(audit_file.read_text()) if audit_file.is_file() else None
    trained = [name for name in ("n8_control", "n8_silver")
               if (args.run / name / "model.safetensors").is_file()]
    if not args.preview and (teacher is None or "n8_control" not in trained
                             or (teacher["passed"] and "n8_silver" not in trained)):
        raise ValueError("Finish the teacher audit and required student runs before freezing")
    arms = [*ARMS, *(name for name in trained if name == "n8_control" or (teacher and teacher["passed"]))]
    predictions, runtime, proposals, search, catalog = prediction_runs(args, manifest, arms)
    clean = [row for row in gold if row["intent"] != "parts"]
    ids = {row["id"] for row in clean}
    eligible = [{**row, "split": "test"} for row in manifest if row["id"] in ids]
    metrics = {arm: summarize(clean, [r for r in predictions[arm] if r["id"] in ids], eligible) for arm in arms}
    candidate = select_candidate({arm: row["families"] for arm, row in metrics.items()},
                                 {arm: v["p95"] for arm, v in runtime.items()})
    retrieval = {arm: candidate_metrics(clean, proposals[arm], search.cards) for arm in arms}
    retrieval["n8_shortlist"] = genuine_shortlist(clean, search, catalog)
    for arm in arms:
        atomic_rows(args.run / f"dev_pred_{arm}.jsonl", predictions[arm])
        atomic_rows(args.run / f"dev_candidates_{arm}.jsonl",
                    ({"id": uid, "candidates": rows} for uid, rows in proposals[arm].items()))
    write_json(args.run / "development.json", {"models": metrics, "support": len(clean),
                                               "candidate": candidate, "runtime_ms": runtime, "retrieval": retrieval,
                                               "power_projection": projected_recall_power(
                                                   manifest, clean, predictions, candidate,
                                                   json.loads((args.run / "design.json").read_text())["strata"]
                                               ) if candidate != "v3" else {}})
    if not args.preview:
        with (args.run / "frozen.json").open("x", encoding="utf-8") as file:
            json.dump({"candidate": candidate, "inputs": freeze_inputs(args, candidate)}, file, indent=2)
            file.write("\n")
    print(f"Development choice: {candidate}")


def evaluate(args):
    run = args.run
    candidate = verified_freeze(args)["candidate"]
    if candidate == "v3":
        print("No challenger passed the dev gate. The test stays sealed.")
        return
    if (run / "sealed/test_output_sha256.json").is_file():
        report(args)
        return
    manifest, _ = read_gold(run / "sealed", "test")
    predictions, runtime, proposals, _, _ = prediction_runs(args, manifest, ("v3", candidate))
    for arm, rows in predictions.items():
        atomic_rows(run / "sealed" / f"test_pred_{arm}.jsonl", rows)
        atomic_rows(run / "sealed" / f"test_candidates_{arm}.jsonl",
                    ({"id": uid, "candidates": values} for uid, values in proposals[arm].items()))
    write_json(run / "sealed/test_runtime.json", runtime)
    paths = ["test_runtime.json", "test_manifest.jsonl", "test_labels.jsonl", *(
        f"test_{kind}_{arm}.jsonl" for arm in predictions for kind in ("pred", "candidates"))]
    write_json(run / "sealed/test_output_sha256.json", {p: fingerprint(run / "sealed" / p) for p in paths})
    report(args)


def stored_run(args, directory, split, arms):
    manifest, gold = read_gold(directory, split)
    clean = [r for r in gold if r["intent"] != "parts"]
    predictions = {arm: read_rows(directory / f"{split}_pred_{arm}.jsonl") for arm in arms}
    proposals = {arm: {r["id"]: r["candidates"] for r in read_rows(directory / f"{split}_candidates_{arm}.jsonl")}
                 for arm in arms}
    ids = {(row["attribute_id"], row["value_id"]) for row in read_rows(args.run / "catalog.jsonl")}
    scopes = {name: compare(rows, predictions, manifest, draws=2000 if split == "test" else 1000, metric_support=True)
              for name, rows in (("original", gold), ("clean", clean))}
    scopes["retrieval"] = {arm: candidate_metrics(clean, proposals[arm], ids) for arm in arms}
    cohorts = {row["id"]: row["study"]["stratum"] for row in manifest}
    scopes["by_stratum"] = {}
    for stratum in sorted(set(cohorts.values())):
        labels = [r for r in clean if cohorts[r["id"]] == stratum]
        selected = {r["id"] for r in labels}
        if selected:
            eligible = [{**r, "split": "test"} for r in manifest if r["id"] in selected]
            scopes["by_stratum"][stratum] = {"support": len(labels), "models": {
                arm: summarize(labels, [r for r in rows if r["id"] in selected], eligible)
                for arm, rows in predictions.items()}}
    scope = {r["id"] for r in gold if r["intent"] == "parts"}
    scopes["parts"] = {"support": len(scope), "queries_with_filters": {
        arm: sum(bool(r["filters"]) for r in rows if r["id"] in scope) for arm, rows in predictions.items()}}
    return scopes, clean, predictions, proposals


def example_rows(gold, predictions, proposals, candidate):
    examples = []
    lookup = {name: {r["id"]: r for r in rows} for name, rows in predictions.items()}
    for row in gold:
        uid = row["id"]
        original, improved = (lookup[arm][uid]["filters"] for arm in ("v3", candidate))
        expected = set(map(filter_key, row["filters"]))
        base, new = set(map(filter_key, original)), set(map(filter_key, improved))
        kinds = []
        if (new & expected) - base or (base - expected) - new:
            kinds.append("fixed")
        if (base & expected) - new or (new - expected) - base:
            kinds.append("regression")
        if expected - new:
            kinds.append("miss")
        if kinds:
            examples.append({"kinds": kinds, "cells": [row["query"], filters(original), filters(improved),
                             filters(row["filters"]), "Кандидаты"],
                             "details": filters(proposals[candidate][uid])})
    return examples


def report_scope(scope, weight="families"):
    return {**scope, "models": {TITLE.get(arm, arm): {**result, "families": result[weight]}
                               for arm, result in scope["models"].items()}}


def report(args, *, render_page=True):
    run = args.run
    design = json.loads((run / "design.json").read_text())
    dev_path = run / "development.json"
    development = json.loads(dev_path.read_text()) if dev_path.is_file() else None
    candidate = development["candidate"] if development else None
    metrics = {"frame": design["strata"], "archive_events": design["events"], "development": development}
    tables = []
    examples = []
    metrics["annotation"] = {}
    for split in ("dev", "test"):
        path = run / f"annotation_{split}.json"
        if path.is_file():
            metrics["annotation"][split] = json.loads(path.read_text())
    if metrics["annotation"]:
        tables.append(table("Слепая разметка Astra", ["Набор", "Семейств", "Размечено дважды", "Разобрано арбитром"],
                            [[split, audit["primary"], audit["overlap"], audit["disagreed"] if audit["complete"] else 0]
                             for split, audit in metrics["annotation"].items()]))
    summary = "Готовится независимая разметка N8. Контрольные примеры взяты из прежнего N7."
    if development:
        tables.append(display_metric_table("Разработка N8", [("Без запчастей по Astra", report_scope(development))]))
        tables.append(table("Кандидаты и задержка на разработке", ["Вариант", "Эталонных марок и моделей",
                            "Есть в каталоге", "После лимита BERT", "p95, мс"],
                            [[TITLE.get(arm, arm), counts["gold"], counts["catalogued"], counts["in_budget"],
                              round(development["runtime_ms"][arm]["p95"], 2)]
                             for arm, counts in development["retrieval"].items() if arm != "n8_shortlist"]))
        ranks = development["retrieval"]["n8_shortlist"]
        tables.append(table("Ранги поиска марок и моделей", ["Эталонных значений", "Top-1", "Top-5", "Top-10"],
                            [[ranks.get("gold", 0), *[ranks.get(f"hit_{k}", 0) for k in (1, 5, 10)]]]))
        summary = (f"На разработке выбран {TITLE.get(candidate, candidate)}. "
                   "Оценка на закрытой выборке ожидается." if candidate != "v3" else
                   "На разработке ни один вариант не выполнил критерии. Закрытая выборка сохранена.")
    teacher = run / "teacher_metrics.json"
    if teacher.is_file():
        metrics["teacher"] = json.loads(teacher.read_text())
        tables.append(display_metric_table("Пилот учителя Qwen", [("Разработка N7", report_scope(metrics["teacher"]["comparison"]))]))
    for name in ("diagnostic", "teacher_audit_metrics", "training"):
        path = run / f"{name}.json"
        if path.is_file():
            metrics[name] = json.loads(path.read_text())
    if "teacher_audit_metrics" in metrics:
        audit = metrics["teacher_audit_metrics"]
        tables.append(table("Независимый аудит меток Qwen", ["Решение Qwen", "Верных", "Проверено", "Точность"],
                            [[name, arm["correct"], arm["n"], pct(arm["accuracy"])]
                             for name, arm in (("Подтверждён", audit["audit"]["1"]),
                                               ("Отклонён", audit["audit"]["0"]))]))
        tables.append(table("Допуск меток к обучению", ["Пар", "Принято", "Доля", "Решение"],
                            [[audit["pairs"], audit["accepted"], pct(audit["coverage"]),
                              "Допущены" if audit["passed"] else "Отклонены"]]))
    if "diagnostic" in metrics:
        tables.append(table("Пропуски v3 на прежних наборах",
                            ["Набор", "Пропуски", "Без кандидата", "Марка / модель", "Точное написание",
                             "Восстановлены точным поиском", "Восстановлены расширенным поиском"],
                            [[name, *(values.get(k, 0) for k in ("misses", "proposal", "identity_missing", "canonical_missing",
                                "recovered_exact", "recovered_search"))] for name, values in metrics["diagnostic"].items()]))
    sealed = run / "sealed"
    if (sealed / "test_output_sha256.json").is_file():
        frozen = json.loads((run / "frozen.json").read_text())
        checksums = json.loads((sealed / "test_output_sha256.json").read_text())
        if any(fingerprint(sealed / name) != checksum for name, checksum in checksums.items()):
            raise ValueError("Closed report inputs changed")
        if candidate != frozen["candidate"] or candidate == "v3":
            raise ValueError("Closed predictions must match the development freeze")
        scopes, gold, predictions, proposals = stored_run(args, sealed, "test", ("v3", candidate))
        deltas = scopes["clean"]["deltas_vs_v3"][candidate]["families"]
        verdict = decision(deltas)
        test = scopes | {"decision": verdict, "runtime_ms": json.loads((sealed / "test_runtime.json").read_text())}
        metrics["test"] = test
        summary = {"passed": "Кандидат N8 прошёл закрытую проверку.",
                   "insufficient_support": "На закрытой выборке недостаточно доказательств для замены v3.",
                   "gate_failed": "На закрытой выборке N8 не прошёл критерии замены v3."}[verdict["reason"]]
        tables.append(display_metric_table("Закрытая оценка N8", [(label, report_scope(scopes[key])) for label, key in
                                              (("Все запросы", "original"), ("Без запчастей по Astra", "clean"))]))
        tables.append(display_metric_table("Закрытая оценка с весами поисковых событий",
                                           [("Без запчастей по Astra", report_scope(scopes["clean"], "traffic"))]))
        tables.append(display_metric_table("Закрытая оценка по частоте · описательные срезы",
                                           [(key, report_scope(scope)) for key, scope in scopes["by_stratum"].items()]))
        tables.append(table("Закрытый тест · кандидаты и задержка",
                            ["Модель", "Найдено эталонных марок и моделей", "Всего в эталоне", "p95, мс"],
                            [[TITLE.get(arm, arm), counts["in_budget"], counts["gold"],
                              round(test["runtime_ms"][arm]["p95"], 2)]
                             for arm, counts in test["retrieval"].items()]))
        tables.append(table("Парные разницы на закрытом тесте", ["Метрика", "Δ", "95% интервал", "Опора"],
                            [[label, pp(deltas[key]["delta"]), " … ".join(map(pp, deltas[key]["ci95"] or (None,))),
                              deltas[key]["support"]]
                             for key, label in METRIC_NAMES.items()]))
        examples = example_rows(gold, predictions, proposals, candidate)
    elif development:
        scope = candidate if candidate != "v3" else "n8_exact"
        _, gold = read_gold(run, "dev")
        gold = [r for r in gold if r["intent"] != "parts"]
        predictions = {arm: read_rows(run / f"dev_pred_{arm}.jsonl") for arm in ("v3", scope)}
        proposals = {scope: {r["id"]: r["candidates"] for r in read_rows(run / f"dev_candidates_{scope}.jsonl")}}
        examples = example_rows(gold, predictions, proposals, scope)
    elif (run / "diagnostic_cases.jsonl").is_file():
        for row in read_rows(run / "diagnostic_cases.jsonl"):
            kind = "candidate" if row["recovered_search"] else "miss"
            examples.append({"kinds": [kind], "cells": [row["query"], "Значение вне кандидатов", "Кандидат появился" if
                             row["recovered_search"] else "Кандидат отсутствует", filters([row["gold"]]), row["sample"]]})
    counts = Counter(kind for row in examples for kind in row["kinds"])
    metrics["examples_total"] = dict(counts)
    if development:
        tables.append(table("Изменения разборов на " + ("закрытом тесте" if "test" in metrics else "разработке"),
                            ["Есть исправление", "Есть регрессия", "Остался пропуск"],
                            [[counts["fixed"], counts["regression"], counts["miss"]]]))
    if render_page:
        write_json(run / "metrics.json", metrics)
    section = {"summary": summary, "tables": tables,
               "notes": [f"Рамка N8 включает {sum(x['families'] for x in design['strata'].values()):,} семейств "
                         f"и {sum(x['events'] for x in design['strata'].values()):,} событий."],
               "errors": {"options": [("", "Все"), ("fixed", "Исправили"), ("regression", "Стало хуже"),
                                      ("candidate", "Появился кандидат"),
                                      ("miss", "По-прежнему пропускаем")],
                          "label": "Изменение", "caption": "Запросы и фрагменты, на которых основаны фильтры",
                          "columns": ["Запрос", "v3", "N8", "Эталон Astra", "Кандидаты или набор"],
                          "rows": examples}}
    prior = json.loads((run / "meeting_reference.json").read_text())
    prior["updated"] = "09.12.2026"
    prior["sections"]["n8-recall"] = section
    if not render_page:
        return prior
    view = run / "view"
    view.mkdir(exist_ok=True, mode=0o700)
    (view / "index.html").write_text(render(prior), encoding="utf-8")
    print(view / "index.html")
