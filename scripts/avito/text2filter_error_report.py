"""Reconcile Text2Filter N6 errors with the frozen v3 candidate generator."""

from collections import Counter
from hashlib import file_digest
import json
import math
import re

from text2filter import proposals_v3, read_rows
from avito_text2filter import Catalog
from avito_text2filter.study import evaluate, filter_key


PRIVATE_TEXT = re.compile(
    r"https?://\S+|www\.\S+|[\w.+-]+@[\w.-]+\.[a-zа-я]{2,}|(?<!\w)@[\w.]+"
    r"|(?<!\w)(?:\+?7|8)(?:[\s().-]*\d){10}(?!\d)"
    r"|\b[A-HJ-NPR-Z0-9]{17}\b",
    re.IGNORECASE,
)


def redact(text):
    return PRIVATE_TEXT.sub("[скрыто]", str(text))


def describe(row, names):
    attr_id = str(row["attr_id"])
    attr = names.get(attr_id, row.get("attr_name", attr_id))
    if row.get("value_id") is not None:
        value = row.get("value_name") or row["evidence"]
    else:
        lower, upper = row.get("min"), row.get("max")
        if lower == upper:
            value = f"{lower:g}"
        else:
            bounds = []
            if lower is not None:
                bounds.append(f"{'≥' if row.get('min_inclusive', True) else '>'} {lower:g}")
            if upper is not None:
                bounds.append(f"{'≤' if row.get('max_inclusive', True) else '<'} {upper:g}")
            value = ", ".join(bounds)
    return redact(f"{attr}: {value}")


def build_errors(directory, archive):
    frozen = json.loads((directory / "frozen.json").read_text())
    with archive.open("rb") as source:
        if file_digest(source, "sha256").hexdigest() != frozen["archive_sha256"]:
            raise ValueError("The audit requires the frozen N6 input archive")
    gold = read_rows(directory / "sealed" / "test_labels.jsonl")
    predictions = read_rows(directory / "pred_v3.jsonl")
    manifest = read_rows(directory / "sealed" / "manifest.jsonl")
    measured = evaluate(gold, predictions, manifest)
    existing = json.loads((directory / "metrics.json").read_text())["metrics"]["v3"]
    recall = measured["families"]["filter_recall"]
    displayed_recall = f"{100 * recall:.2f}%".replace(".", ",")
    if not math.isclose(recall, existing["families"]["filter_recall"], abs_tol=1e-12):
        raise ValueError("The audit does not reproduce the saved v3 recall")
    predictions = {row["id"]: row for row in predictions}
    catalog = Catalog.from_zip(archive)
    names = {**catalog._names, "price": "Цена"}
    counts = Counter()
    by_attr = {}
    rows = []
    empty_rows = []
    for row in gold:
        actual = predictions[row["id"]]
        expected = {filter_key(item): item for item in row["filters"]}
        output = {filter_key(item): item for item in actual["filters"]}
        output_text = ", ".join(describe(item, names) for item in output.values())
        if not expected:
            hidden = [redact(item["evidence"]) for item in row["unresolved"]
                      if item.get("reason") == "hidden"]
            status = "extra" if output else "empty"
            counts.update({"empty_gold": 1, "empty_false_apply": bool(output), "empty_hidden": bool(hidden)})
            empty_rows.append({
                "kinds": [status, *(["hidden"] if hidden else [])],
                "cells": [redact(row["query"]), ", ".join(hidden), output_text or "Пусто",
                          "Лишний фильтр" if output else "Совпало с Astra"],
            })
        missing = expected.keys() - output.keys()
        extra = output.keys() - expected.keys()
        counts["expected"] += len(expected)
        if not (missing or extra):
            continue
        candidates = {filter_key(item) for item in proposals_v3(catalog, row["query"])[1]}
        absent = [describe(item, names) for key, item in expected.items() if key in missing - candidates]
        rejected = [describe(item, names) for key, item in expected.items() if key in missing & candidates]
        excess = [describe(item, names) for key, item in output.items() if key in extra]
        for key in missing:
            by_attr.setdefault(key[0], Counter())["rejected" if key in candidates else "absent"] += 1
        counts.update({"affected": bool(missing), "absent": len(absent),
                       "rejected": len(rejected), "excess": len(excess)})
        rows.append({
            "kinds": [key for key, values in (("generator", absent), ("selection", rejected),
                                             ("extra", excess)) if values],
            "cells": [redact(row["query"]), ", ".join(describe(item, names) for item in expected.values()),
                      output_text, ", ".join(absent),
                      ", ".join(rejected), ", ".join(excess)],
        })
    rows.sort(key=lambda row: ("generator" not in row["kinds"] and "selection" not in row["kinds"],
                               row["cells"][0].casefold()))
    errors = {
        "summary": (
            f"Полнота BERT v3 с весами семейств — {displayed_recall}. "
            f"Хотя бы один фильтр пропущен в {counts['affected']} из {len(gold)} запросов. "
            f"В тесте без весов пропущено {counts['absent'] + counts['rejected']} из "
            f"{counts['expected']} фильтров. Среди них {counts['absent']} отсутствовали у генератора, "
            f"{counts['rejected']} были среди кандидатов, но не попали в ответ."
        ),
        "errors": {
            "columns": ["Запрос", "Эталонные фильтры", "Ответ BERT v3", "Нет среди кандидатов",
                        "Кандидат не попал в ответ", "Лишние фильтры"],
            "rows": rows,
        },
        "tables": [{
            "title": "Где теряются фильтры по атрибутам",
            "columns": ["Атрибут", "Пропущено", "Нет среди кандидатов", "Кандидат не попал в ответ"],
            "rows": [[names.get(attr, attr), stats.total(), stats["absent"], stats["rejected"]]
                     for attr, stats in sorted(by_attr.items(), key=lambda pair: (-pair[1].total(), pair[0]))],
        }],
        "counts": dict(counts),
    }
    empty_rows.sort(key=lambda row: ("extra" not in row["kinds"], row["cells"][0].casefold()))
    no_filters = {
        "summary": (
            f"Astra оставила пустой набор фильтров в {counts['empty_gold']} из {len(gold)} запросов. "
            f"В {counts['empty_hidden']} из них разметка содержит скрытое пожелание. "
            f"BERT v3 вернул пустой набор в {counts['empty_gold'] - counts['empty_false_apply']} случаях "
            f"и применил лишний фильтр в {counts['empty_false_apply']}."
        ),
        "errors": {
            "caption": "Запросы с пустым эталоном Astra",
            "label": "Что показать",
            "options": [("", "Все запросы"), ("extra", "BERT применил лишний фильтр"),
                        ("empty", "BERT вернул пустой набор"), ("hidden", "Есть скрытое пожелание")],
            "columns": ["Запрос", "Скрытые пожелания по Astra", "Ответ BERT v3", "Оценка ответа"],
            "rows": empty_rows,
        },
    }
    return errors, no_filters
