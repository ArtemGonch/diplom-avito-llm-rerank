"""Build the portable private meeting report from a completed N7 run."""

from collections import defaultdict
import json

from build_meeting_report import render
from run_text2filter_n7 import ROOT, write_json
from text2filter import read_rows


DISPLAY = {
    "v3": "BERT v3", "n6_frozen": "N6, веса v3", "n6_control": "N6 без Qwen",
    "n6_qwen": "N6 с Qwen", "n6_control_fixed": "N6 без Qwen, порог v3",
    "n6_qwen_fixed": "N6 с Qwen, порог v3", "sparse": "BM25 + символьный поиск",
    "dense": "E5", "hybrid": "BM25 + E5",
    "sparse_direct": "BM25 → фильтр", "dense_direct": "E5 → фильтр",
    "hybrid_direct": "Гибрид → фильтр", "sparse_bert": "BM25 → BERT",
    "dense_bert": "E5 → BERT", "hybrid_bert": "Гибрид → BERT",
    "text": "Qwen · запрос", "text_items": "Qwen · запрос + объявления",
}
METRIC_NAMES = {"filter_precision": "Точность", "filter_recall": "Полнота",
                "exact_filters": "Полный набор", "false_apply_on_empty": "Ложный фильтр при пустом эталоне"}


def pct(value):
    return "—" if value is None else f"{100 * value:.2f}%".replace(".", ",")


def pp(value):
    return "—" if value is None else f"{100 * value:+.2f} п.п."


def table(title, columns, rows):
    return {"title": title, "columns": columns, "rows": rows}


def display_metric_table(title, scopes):
    rows = []
    for label, scope in scopes:
        for model, result in scope["models"].items():
            metrics = result["families"]
            rows.append([label, DISPLAY.get(model, model), scope["support"],
                         *[pct(metrics.get(m)) for m in METRIC_NAMES]])
    return table(title, ["Срез", "Модель", "Семейств", *METRIC_NAMES.values()], rows)


def filters(rows):
    return ", ".join(
        f'{row.get("attr_name", row.get("attr_id", ""))} = {row.get("value_name") or str(row.get("min"))+"…"+str(row.get("max"))}'
        f' [«{row.get("evidence", "") }»]' for row in rows
    ) or "∅"


def annotations(row):
    if row is None:
        return "Арбитраж ожидается"
    unresolved = ", ".join(f'«{x["evidence"]}» · {x.get("type", x.get("reason"))}' for x in row["unresolved"])
    return f'{row.get("intent", "прежняя метка")} · {filters(row["filters"])} · пожелания {unresolved or "∅"}'


def section_parts(summary, replay, error_rows):
    removed = summary["totals"]["parts"]
    source_rows = [[name, f'{v["texts"]:,}', f'{v["events"]:,}'] for name, v in summary["totals"].items()]
    tables = [table("Решения автоматических правил по полному архиву",
                    ["Класс", "Текстов", "Поисковых событий"], source_rows)]
    scopes = [("Все запросы", replay["original"]), ("Без запчастей по Astra", replay["clean"])]
    if "automatic_clean" in replay:
        scopes.append(("Без запчастей по правилам", replay["automatic_clean"]))
    replay_table = display_metric_table("Повторная оценка тех же ответов N6", scopes)
    replay_table["cohorts"] = [label for label, _ in scopes]
    tables.append(replay_table)
    tables.append(table("Проверка автоматической очистки на 560 запросах N6",
                        ["Взвешивание", "Точность исключения", "Полнота исключения", "Ошибочно удалены"],
                        [[scope, pct(v["precision"]), pct(v["recall"]), pct(v["false_removal"])]
                         for scope, v in replay["mask_audit"]["totals"].items()]))
    return {"summary": f'Правила исключили {removed["texts"]:,} из {summary["texts"]:,} уникальных текстов. '
                       f'На них пришлось {removed["events"]:,} поисковых событий '
                       f'({pct(removed["events"]/summary["events"])}).',
            "tables": tables,
            "errors": {"options": [("", "Все ошибки"), ("fn", "Пропущенные запчасти"),
                                   ("fp", "Ошибочно исключённые")], "label": "Ошибка",
                       "caption": "Расхождения автоматических правил и Astra",
                       "columns": ["Запрос", "Astra", "Правило", "Обоснование Astra", "Обоснование правила"],
                       "rows": [{"kinds": [r["kind"]], "cells": [r["query"], r["intent"], r["automatic"],
                                                                   r["reference_reason"], r["reason"]]}
                                for r in error_rows]}}


def section_astra(audit, agree, examples, known):
    weighted, historic = audit["weighted"], audit["historical_vs_reaudit"]
    rows = [[f"{title} · {name}", pct(bucket[key] / bucket["weight"])]
            for title, bucket in (("Два разметчика", weighted), ("Старый эталон и новый аудит", historic))
            for key, name in (("filter_set_matches", "полный набор фильтров"), ("hidden_matches", "скрытые пожелания"),
                              ("intent_matches", "намерение"))
            if bucket["weight"]]
    return {"summary": f'Повторно размечено {audit["n"]} семейств N6. По {audit["disagreed"]} '
                       f'запросам понадобился арбитр. Взвешенные доли учитывают вероятности отбора.',
            "tables": [table("Совпадение независимых ответов", ["Проверка", "Совпадение"], rows),
                       table("Расхождения по атрибутам относительно повторного аудита",
                             ["ID атрибута", "Совпало (с весами)", "Лишние в N6 (с весами)", "Пропуски в N6 (с весами)"],
                             [[key, round(v.get("tp", 0)), round(v.get("fp", 0)), round(v.get("fn", 0))]
                              for key, v in audit["historical_by_attribute"].items()]),
                       table("Независимое перекрытие N7", ["Набор", "Размечено", "Повторно", "Арбитраж"],
                             [[key, r["primary"], r["overlap"], r["disagreed"]] for key, r in agree.items()])],
            "errors": {"options": [("", "Все случаи"), ("sample", "Случайный аудит"),
                                   ("known", "Известные споры N6")],
                       "label": "Выборка", "caption": "Разметка, фрагменты запроса и решение арбитра",
                       "columns": ["Запрос", "Разметчик A", "Разметчик B", "Решение"],
                       "rows": [{"kinds": [label], "cells": [r["query"], annotations(r["a"]),
                                                             annotations(r["b"]), annotations(r["arbiter"])]}
                                for label, batch in (("sample", examples), ("known", known)) for r in batch]}}


def section_retrieval(lock, test, challenge, teacher, examples, qwen, extra=None):
    rows = []
    for name, result in challenge["retrieval"].items():
        rows.append([DISPLAY[name], result["covered"], pct(result["recall@1"]), pct(result["recall@5"]),
                     pct(result["recall@10"]), "—" if result["mrr"] is None else f'{result["mrr"]:.3f}'])
    tables = [display_metric_table("Закрытая оценка N7", [("Все запросы", test["original"]),
                                                         ("Без запчастей по Astra", test["clean"])]),
              table("Поиск по каталогу на трудных примерах", ["Метод", "Поколений в эталоне и индексе",
                                                                      "Recall@1", "Recall@5", "Recall@10", "MRR"], rows)]
    if extra:
        tables.append(table("Подтверждённые связки на поднаборе запросов о поколениях",
                            ["Метод", "Подтверждено", "Recall@1", "Recall@5", "Recall@10", "MRR"],
                            [[DISPLAY[key], v["covered"], pct(v["recall@1"]), pct(v["recall@5"]),
                              pct(v["recall@10"]), v["mrr"]] for key, v in extra["retrieval"].items()]))
    delta = test["clean"]["deltas_vs_v3"][test["candidate"]]["families"]
    tables.append(table("Парные разницы на N7 после очистки", ["Метрика", "Δ", "95% интервал"],
                        [[label, pp(delta[key]["delta"]), "Недостаточно данных" if delta[key]["ci95"] is None
                          else " … ".join(map(pp, delta[key]["ci95"]))] for key, label in METRIC_NAMES.items()]))
    if teacher is not None:
        tables.append(display_metric_table("Пилот Qwen на 80 запросах", [("Снимок 16 октября", teacher["comparison"])]))
        if "inference_seconds" in teacher:
            tables.append(table("Объём и время локальных вызовов Qwen",
                                ["Режим", "Входные токены", "Ошибки формата", "Время батчей, с"],
                                [[DISPLAY[key], v, teacher["invalid"].get(key, 0),
                                  round(teacher["inference_seconds"][key], 1)]
                                 for key, v in teacher["tokens_in"].items()]))
    lookup_ms = challenge["lookup_ms"]
    tables.append(table("Время поиска на трудных примерах",
                        ["Стадия", "Медиана, мс", "P95, мс"],
                        [[key, round(t["median"], 3), round(t["p95"], 3)] for key, t in lookup_ms.items()]))
    lookup = {
        row["query"]: {"text": "", "text_items": "", "listings": ""}
        for row in qwen
    }
    for row in qwen:
        lookup[row["query"]][row["mode"]] = filters(row["filters"])
        if row["listings"]:
            lookup[row["query"]]["listings"] = " | ".join(x["title"] for x in row["listings"][:3] if "title" in x)
    cases = [{"kinds": [split], "cells": [r["query"], filters(r["gold"]),
                filters(r["prediction"]["v3"]), " | ".join(r["retrieval"]["sparse"][:3]),
                " | ".join(r["retrieval"]["dense"][:3]), " | ".join(r["retrieval"]["hybrid"][:3]),
                filters(r["prediction"].get(test["candidate"], [])), "—"]}
             for split, batch in examples for r in batch]
    cases += [{"kinds": ["teacher"], "cells": [query, "—", "—", "—", "—", "—",
              f'Текст: {v["text"]} · С объявлениями: {v["text_items"]}', v["listings"]]}
              for query, v in lookup.items()]
    cases.append({"kinds": ["code"], "cells": ["Заводской индекс 330365", "Подтверждён индекс УАЗ-330365",
                                                 "—", "—", "—", "—",
                                                 "Поколение не подтверждено", "ID 330365 модели M35 хранится как ключ"]})
    decision = {"passed": "Кандидат прошёл пороги", "gate_failed": "v3 остаётся основной моделью",
                "insufficient_support": "v3 остаётся основной моделью. Данных для замены недостаточно"}
    notes = ["Поиск по поколениям использует ноябрьский справочник и наблюдавшиеся связи BX."]
    if len(lock["ties"]) > 1:
        notes.append(f'На разработческой выборке {len(lock["ties"])} вариантов совпали по метрикам. '
                     'Порядок разрешения ничьей зафиксирован до закрытой проверки.')
    if teacher:
        notes.append(f'Использовано {teacher.get("archive_asof_docs", 0)} объявлений из проверенного снимка от 16 октября. '
                     'Дата загрузки каждой отдельной ревизии в DWH неизвестна. '
                     'Обе ветви используют одинаковый ноябрьский справочник.')
    return {"summary": decision[test["decision"]["reason"]] + ".",
            "notes": notes, "tables": tables,
            "errors": {"options": [("", "Все"), ("code", "Пример 330365"), ("test", "Закрытый тест"),
                                   ("challenge", "Трудные запросы"), ("teacher", "Сравнение Qwen")],
                       "label": "Набор", "caption": "Введите часть запроса или выберите набор",
                       "columns": ["Запрос", "Эталон", "BERT v3", "BM25", "E5", "Гибрид",
                                   "Новый ответ", "Объявления и примечания"], "rows": cases}}


def report(args):
    p = args.run

    def load(name):
        return json.loads((p / f"{name}.json").read_text(encoding="utf-8"))

    base = json.loads((p.parent / "avito_meeting_dec02/meeting.json").read_text(encoding="utf-8"))
    teacher = load("teacher_metrics") if (p / "teacher_metrics.json").is_file() else None
    extra = load("generation_reference_metrics") if (p / "generation_reference_metrics.json").is_file() else None
    sections = base["sections"]
    sections["n7-parts"] = section_parts(load("parts_summary"), load("n6_replay"), read_rows(p / "n6_mask_errors.jsonl"))
    sections["n7-astra"] = section_astra(load("n6_audit_summary"), load("annotation_status"),
                                          read_rows(p / "n6_audit_examples.jsonl"),
                                          read_rows(p / "n6_known_dispute_examples.jsonl"))
    sections["n7-retrieval"] = section_retrieval(
        load("frozen"), load("test_metrics"), load("challenge_metrics"), teacher,
        [("test", read_rows(p / "sealed/test_examples.jsonl")),
         ("challenge", read_rows(p / "sealed/challenge_examples.jsonl"))],
        read_rows(p / "teacher_examples.jsonl") if teacher else [], extra=extra,
    )
    bx_file = ROOT / "results/current/metrics/avito_bx_followup_20261203.json"
    bx = json.loads(bx_file.read_text())["full"]
    score = bx["metrics"][bx["primary_label"]]["variants"]["student_btc_recency"]["ndcg"]
    sections["bx"].setdefault("notes", []).append(
        f'Предыдущий пересчёт с повторами и давностью действий — {score:.6f}.'.replace(".", ",", 1))
    frame = load("design")["strata"]
    families = sum(row["families"] for row in frame.values())
    events = sum(row["events"] for row in frame.values())
    sections["n7-retrieval"]["notes"].append(
        f"Рамка вероятностного теста — {families:,} семейств и {events:,} событий."
        .replace(",", "\u202f"))
    base["updated"] = "09.12.2026"
    out = p / "view"
    out.mkdir(mode=0o700, exist_ok=True)
    (out / "index.html").write_text(render(base), encoding="utf-8")
    write_json(p / "meeting.json", base)
    print(out / "index.html")
