"""Freeze an N9 comparison, independently reconcile labels, and replay HTML."""
from collections import Counter
import os
from argparse import Namespace
from pathlib import Path
from statistics import median, quantiles
from time import perf_counter
from tempfile import TemporaryDirectory

from run_text2filter_n9 import (ROOT, SEED, alias_scores, assign_labels, baseline_scores, development_hashes,
                               exclusions, fingerprint, make_baseline_runners, predict, read_frequencies, read_json,
                               read_rows, write_json)
from text2filter_n8_experiment import report as n8_report, setup
from avito_text2filter.n9_eval import allocate_panel, assign_strata, compare, make_panel, power_projection, sample_panel
from avito_text2filter.study import filter_key
from avito_text2filter.n7_eval import compare as original_protocol
from run_text2filter_n9 import compare_dev
from build_meeting_report import render
from text2filter_n6_reference import atomic_rows
from text2filter_n7_audit import reconcile_n7
from text2filter_n7_report import METRIC_NAMES, display_metric_table, filters, pp, table

LABELS = {"v3": "BERT v3", "n8": "N8", "n9": "N9", "control": "Только сохранение v3",
          "rules": "Правила", "gate": "Правила и проверка", "aliases": "Проверка и словарь"}
REASONS = {"existing_attribute": "Атрибут уже есть в ответе v3", "span_conflict": "Пересечение фрагментов",
           "gate": "Недостаточно уверенности", "accepted": "Принят", "parent_conflict": "Другая марка",
           "competing_addition": "Конкурирующие фильтры", "blocked_scope": "Неподходящий контекст",
           "occupied_attribute": "Атрибут уже есть в ответе v3",
           "occupied_evidence": "Фрагмент уже использован",
           "overlap_with_v3": "Пересечение с фрагментом v3", "low_confidence": "Недостаточно уверенности",
           "parts_scope": "Запрос о запчастях", "ordinary_word": "Общеупотребительное слово",
           "bare_numeric": "Неоднозначное число", "short_code_without_parent": "Индекс без марки",
           "short_code": "Короткий индекс", "invalid_evidence": "Некорректный фрагмент"}


def freeze(args):
    run = args.run
    sealed = run / "sealed"
    if sealed.exists():
        raise ValueError("This test was already frozen")
    if read_json(run / "development_sha256.json") != development_hashes(run):
        raise ValueError("Development artifacts changed; rerun development before freezing")
    artifact = read_json(run / "candidate.json")
    if artifact["selected"] != read_json(run / "development.json")["selected"]:
        raise ValueError("Development selection and candidate differ")
    if artifact["selected"] == "v3":
        raise ValueError("No candidate passed development; keep the panel unopened")
    catalog, index, _ = setup(args)
    aliases = {term: index.cards[tuple(key)] for term, key in artifact["aliases"].items()}
    frequencies = read_frequencies(args.archive)
    panel = make_panel(frequencies, exclusions(args, test=True), seed=SEED)
    estimates, validation_latency = {}, []
    runners = make_baseline_runners(args)
    proposals = {}
    traces = {}
    for start in range(0, len(panel), 1024):
        rows = panel[start:start+1024]
        left, right, candidates = baseline_scores(args, rows, runners=runners)
        expanded, available = alias_scores(args, rows, aliases, right, candidates)
        params = artifact["selected"], artifact["gate"], artifact["threshold"]
        predictions = []
        for a, b in zip(left, expanded, strict=True):
            tick = perf_counter()
            result, log = predict(params, a, b, available[b["id"]], catalog, aliases=aliases)
            validation_latency.append(1000 * (perf_counter() - tick))
            traces[b["id"]] = log
            predictions.append(result)
        for name, result in zip(("v3", "n8", "n9"), (left, right, predictions), strict=True):
            estimates.setdefault(name, []).extend(result)
        proposals.update(available)
        if start % 4096 == 0:
            print(f"Frozen candidate predictions {start + len(rows)}/{len(panel)}", flush=True)
    panel = assign_strata(panel, estimates)
    ret_gold = read_rows(run / "selection_gold.jsonl")
    ret_manifest = read_rows(run / "selection_manifest.jsonl")
    ret_arms = {name: read_rows(run / f"selection_{name}.jsonl") for name in ("v3", "n8")}
    ret_arms["n9"] = read_rows(run / f"selection_{artifact['selected']}.jsonl")
    sizes = {n: allocate_panel(panel, n) for n in (1600, 2400)}
    powers = {n: power_projection(ret_gold, ret_arms, ret_manifest, sizes[n]) for n in sizes}
    # The statistical module records the joint gate probability of the +2 p.p. scenario.
    chosen = next((n for n in sizes if (powers[n].get("joint_pass") or 0) >= .8), 2400)
    design = sizes[chosen]
    manifest = sample_panel(panel, design, seed=SEED + 1)
    ids = {row["id"] for row in manifest}
    with TemporaryDirectory(prefix=".freeze-", dir=run) as folder:
        staged = Path(folder) / "sealed"
        staged.mkdir(mode=0o700)
        for name, data in estimates.items():
            atomic_rows(staged / f"test_{name}.jsonl", (r for r in data if r["id"] in ids))
        atomic_rows(staged / "test_candidates.jsonl", (
            {"id": uid, "candidates": options} for uid, options in proposals.items() if uid in ids))
        write_json(staged / "test_traces.json", {uid: log for uid, log in traces.items() if uid in ids})
        assign_labels(staged, "test", manifest)
        write_json(staged / "design.json", {
            "strata": design, "chosen_size": chosen, "power": powers,
            "exploratory_power": (powers[chosen].get("joint_pass") or 0) < .8,
            "frame_events": sum(row["study"]["family_count"] for row in panel),
            "archive_events": sum(frequencies.values()), "frame_families": len(panel),
            "archive_texts": len(frequencies), "archive_sha256": fingerprint(args.archive),
            "seed": SEED, "selection_seed": SEED + 1,
            "n9_validation_p95_ms": quantiles(validation_latency, n=20, method="inclusive")[-1],
            "n9_validation_median_ms": median(validation_latency),
        })
        code = [*sorted((ROOT / "src/avito_text2filter").glob("*.py")),
                *(ROOT / f"scripts/avito/{name}.py" for name in (
                    "run_text2filter_n9", "text2filter_n9_closed", "text2filter_n8_experiment",
                    "run_text2filter_n7", "text2filter_n7_audit", "text2filter", "run_text2filter_n5",
                    "run_text2filter_n6", "audit_text2filter_population", "text2filter_n6_reference"))]
        checkpoint = ROOT / "checkpoints/text2filter_v3_verified_qwen_20261126"
        inputs = [*code, *sorted(p for p in checkpoint.iterdir() if p.is_file()), args.archive,
                  run / "candidate.json", run / "development.json", run / "development_sha256.json",
                  *sorted(p for p in staged.iterdir() if p.is_file())]
        def key(path):
            location = run / "sealed" / path.name if path.parent == staged else path
            return os.path.relpath(location, run)
        write_json(staged / "freeze.json", {key(p): fingerprint(p) for p in inputs})
        staged.rename(sealed)
    print(f"Frozen {chosen} families for Astra at {sealed}", flush=True)


def verify_seal(run):
    sealed = run / "sealed"
    checksums = read_json(sealed / "freeze.json")
    for path, digest in checksums.items():
        if fingerprint(run / path) != digest:
            raise ValueError(f"Sealed N9 input changed: {path}")


def require_gold(sealed):
    marker = read_json(sealed / "gold_sha256.json")
    labels = sealed / "test_labels.jsonl"
    annotation = sealed / "annotation.json"
    if (fingerprint(labels) != marker[labels.name] or fingerprint(annotation) != marker[annotation.name]
            or not read_json(annotation)["complete"]):
        raise ValueError("Reconciled closed labels or audit metadata have changed")
    return labels


def reconcile_test(args):
    verify_seal(args.run)
    sealed = args.run / "sealed"
    marker = sealed / "gold_sha256.json"
    if marker.is_file():
        require_gold(sealed)
        print(read_json(sealed / "annotation.json"), flush=True)
        return
    result = reconcile_n7(args.run, args.archive, "test")
    write_json(sealed / "annotation.json", result)
    if result["complete"]:
        write_json(marker, {name: fingerprint(sealed / name)
                            for name in ("test_labels.jsonl", "annotation.json")})
    print(result, flush=True)


def named_metrics(model_map, support=None):
    if support is None:
        support = next(iter(model_map.values()))["queries"] if model_map else 0
    return {"support": support, "models": {LABELS.get(name, name): value for name, value in model_map.items()}}


def errors_for(gold, arms, options, traces):
    mappings = {name: {r["id"]: r["filters"] for r in data} for name, data in arms.items()}
    for row in gold:
        uid = row["id"]
        left, middle, right = (mappings[name][uid] for name in ("v3", "n8", "n9"))
        a, prev, b, known, choices = [set(map(filter_key, f)) for f in
                                      (left, middle, right, row["filters"], options.get(uid, []))]
        kinds = []
        if (b - a) & known or (prev - b) - known:
            kinds.append("fixed")
        if (b - a) - known:
            kinds.append("extra")
        if known - b:
            kinds.append("miss")
        history = traces.get(uid, [])
        trace = []
        for event in history:
            candidate = event.get("candidate", event.get("filter", {}))
            reason = event.get("reason", "")
            trace.append(f"{filters([candidate]) if candidate else ''} — {REASONS.get(reason, reason)}")
            if reason != "accepted":
                kinds.append("abstained")
        if kinds:
            missing = known - b
            record = [f"Есть в списке: {filters([x for x in row['filters'] if filter_key(x) in missing & choices])}",
                      f"Вне списка: {filters([x for x in row['filters'] if filter_key(x) in missing - choices])}"]
            yield {"kinds": sorted(set(kinds)), "cells": [row["query"], filters(left), filters(middle),
                     filters(right), filters(row["filters"]), "Фрагменты и решения"],
                   "details": "\n".join(filter(None, (*trace, *record)))}


def delta_table(label, model):
    return table(label, ["Метрика", "Δ, п.п.", "95% интервал, п.п.", "Пар с разницей"],
                 [[METRIC_NAMES.get(metric, metric), pp(entry.get("delta")),
                   " … ".join(pp(x) for x in entry["ci95"]) if entry.get("ci95") else "—",
                   entry.get("discordant")] for metric, entry in model.items()])


def report(args):
    run = args.run
    dev = read_json(run / "development.json")
    selected = dev["selected"]
    metrics = {"development": dev}
    tables = [display_metric_table("Разработка на прежнем тесте N8",
                                    [("Без запчастей", named_metrics(dev["selection"]))])]
    training = dev["training"]
    labels = training["additional_annotation"]
    tables.append(table("Разметка для обучения", ["Семейств для обучения", "Новых", "Проверено дважды",
                        "Арбитраж", "С верным дополнением", "С ошибочным дополнением"],
                        [[training["fit_families"], labels["primary"], labels["overlap"], labels["disagreed"],
                          training["gate_support"]["1"], training["gate_support"]["0"]]]))
    if dev.get("runtime_ms"):
        tables.append(table("Один запрос на CPU", ["Модель", "Запросов", "Медиана, мс", "p95, мс"],
                            [[LABELS[name], data["queries"], round(data["median"], 3), round(data["p95"], 3)]
                             for name, data in dev["runtime_ms"].items()]))
    summary = ("На разработке ни один вариант не выполнил критерии. v3 остаётся основным."
               if selected == "v3" else f"Для закрытого теста выбран вариант «{LABELS[selected]}».")
    examples = []
    development_artifact = run / "selection_gold.jsonl"
    if development_artifact.is_file():
        development_gold = read_rows(development_artifact)
        development_manifest = read_rows(run / "selection_manifest.jsonl")
        for arm, expected in dev["selection"].items():
            replayed = compare_dev(development_manifest, development_gold, read_rows(run / f"selection_{arm}.jsonl"))
            if replayed != expected:
                raise ValueError(f"Replayed N9 development scores differ for {arm}")
        preview = selected if selected != "v3" else "rules"
        examples = list(errors_for(development_gold,
                        {name: read_rows(run / f"selection_{arm}.jsonl") for name, arm in
                          (("v3", "v3"), ("n8", "n8"), ("n9", preview))},
                        {row["id"]: row["candidates"] for row in read_rows(run / "selection_candidates.jsonl")},
                        read_json(run / "selection_traces.json").get(preview, {})))
    sealed = run / "sealed"
    if (sealed / "design.json").is_file():
        design = read_json(sealed / "design.json")
        metrics["design"] = design
        tables.append(table("Закрытая выборка", ["Страта", "Семейств в рамке", "Семейств в тесте", "Событий"],
                            [[name, size["families"], size["test"], size["events"]]
                             for name, size in design["strata"].items()]))
    if (sealed / "gold_sha256.json").is_file():
        verify_seal(run)
        labels = require_gold(sealed)
        gold = read_rows(labels)
        arms = {name: read_rows(sealed / f"test_{name}.jsonl") for name in ("v3", "n8", "n9")}
        manifest = read_rows(sealed / "test_manifest.jsonl")
        scores = compare(gold, arms, manifest, design["strata"])
        metrics["test"] = scores | {"annotation": read_json(sealed / "annotation.json")}
        clean = scores["clean"]
        legacy_gold = [r for r in gold if r["intent"] != "parts"]
        legacy = original_protocol(legacy_gold, arms, manifest, metric_support=True)
        metrics["test"]["legacy_false_apply"] = legacy["deltas_vs_v3"]["n9"]["families"]["false_apply_on_empty"]
        summary = ("N9 прошёл закрытые критерии замены v3." if clean["decision"]["winner"] in ("n9", "challenger")
                   else "После закрытой проверки основным остаётся BERT v3.")
        tables.extend([
            display_metric_table("Закрытый тест · веса семейств",
                                 [(title, named_metrics(scores[scope]["models"])) for title, scope in
                                  (("Все запросы", "original"), ("Без запчастей", "clean"))]),
            display_metric_table("Закрытый тест · веса поисковых событий",
                                 [("Без запчастей", named_metrics({name: {**values, "families": values["traffic"]}
                                    for name, values in clean["models"].items()}))]),
            delta_table("Разница N8 и BERT v3 · без запчастей", clean["deltas_vs_v3"]["n8"]["families"]),
            delta_table("Разница N9 и BERT v3 · без запчастей", clean["deltas_vs_v3"]["n9"]["families"]),
            delta_table("Разница N9 и N8 · без запчастей", clean["deltas_vs_n8"]["n9"]["families"]),
        ])
        tables.append(table("Проверка критериев", ["Верхняя граница роста ложных применений",
                            "Точнее N8 при допуске по полноте", "Статус"],
                            [[pp(clean["false_apply_upper"]), "Да" if clean["better_than_n8"] else "Нет",
                              clean["decision"]["reason"]]]))
        examples = list(errors_for(gold, arms,
                        {r["id"]: r["candidates"] for r in read_rows(sealed / "test_candidates.jsonl")},
                        read_json(sealed / "test_traces.json")))
    cohort = scores["clean"] if "test" in metrics else None
    if cohort:
        frac = design["frame_events"] / design["archive_events"]
        notes = [f"Рамка теста — {design['frame_families']:,} семейств и {frac:.1%} событий архива.",
                 f"Из {scores['original']['support']:,} размеченных семейств {cohort['support']:,} "
                 "осталось после исключения запросов о запчастях."]
    else:
        notes = ["Примеры взяты из прежнего N8, использованного для разработки."]
    payload = n8_report(Namespace(run=run.parent / "text2filter_n8"), render_page=False)
    payload["updated"] = "09.12.2026"
    payload["sections"]["n9-compare"] = {
        "summary": summary, "tables": tables,
        "notes": notes,
        "errors": {"options": [("", "Все"), ("fixed", "Есть исправление v3 или N8"), ("extra", "Добавили лишнее к v3"),
                               ("miss", "Есть пропуск"), ("abstained", "Есть отказ")],
                   "columns": ["Запрос", "v3", "N8", "N9" if selected != "v3" else "N9 · правила",
                               "Эталон Astra", "Подробности"],
                   "rows": examples},
    }
    metrics["examples_total"] = dict(Counter(kind for row in examples for kind in row["kinds"]))
    write_json(run / "metrics.json", metrics)
    view = run / "view"
    view.mkdir(exist_ok=True, mode=0o700)
    (view / "index.html").write_text(render(payload), encoding="utf-8")
    print(view / "index.html", flush=True)
