#!/usr/bin/env python3
"""Prepare the private report payload from completed Text2Filter and BX runs."""

import argparse
import json
from pathlib import Path


FILTER_MODELS = {
    "v3": "BERT v3",
    "v5_frozen": "Новый генератор + BERT v3",
    "v5_control": "BERT v5 · контроль",
    "v5_qwen": "BERT v5 · разметка Qwen",
}
BX_MODELS = {
    "previous_item": "Повторный интерес к объявлению",
    "top_brand": "Предпочтение марки",
    "student_no_history": "Компактная модель без истории",
    "student_strict": "Компактная модель · строгий срез истории",
    "student_history": "Компактная модель · расширенная история",
    "student_qwen": "Компактная модель · предпочтения Qwen",
    "qwen_pointwise": "Qwen · оценка каждого объявления",
    "qwen_pointwise_gate": "Qwen · оценка при близких скорах BX",
    "qwen_listwise_plain": "Qwen · список без профиля",
    "qwen_listwise_template": "Qwen · профиль по правилам",
    "qwen_listwise_profile": "Qwen · профиль от Qwen",
    "match_template": "Совпадение с фактами по правилам",
    "match_profile": "Совпадение с фактами, выбранными Qwen",
}


def load(directory, name):
    return json.loads((directory / name).read_text(encoding="utf-8"))


def number(value, *, percent=False):
    if value is None:
        return None
    return (f"{100 * value:.2f}%" if percent else f"{value:.6f}").replace(".", ",")


def confidence(interval):
    if isinstance(interval, dict):
        interval = interval.get("ci95")
    return " … ".join(number(value) for value in interval) if interval else None


def count(value):
    return f"{value:,}".replace(",", " ")


def percentage_points(value):
    return None if value is None else f"{100 * value:+.2f}".replace(".", ",")


def filters_section(directory):
    report = load(directory, "metrics.json")
    rows = []
    for model, name in FILTER_MODELS.items():
        metrics = report["metrics"][model]["families"]
        keys = ("filter_precision", "filter_recall", "exact_filters")
        rows.append([name, *(number(metrics[key], percent=True) for key in keys)])
    examples = []
    for case in load(directory, "demo_examples.json"):
        items = []
        for key in ("v3", "v5_qwen"):
            result = case["outputs"][key]
            applied = ", ".join(item["evidence"] for item in result["filters"])
            hidden = ", ".join(item["evidence"] for item in result["unresolved"]
                               if item.get("reason") == "hidden")
            items.append([FILTER_MODELS[key], applied or "Фильтры отсутствуют"])
            if hidden:
                items.append(["Условия вне справочника", hidden])
        examples.append({"title": case["query"], "items": items})
    exact = report["hidden"]["all"]
    notes = [
        "Точность и полнота действующих фильтров взвешены по семействам запросов.",
        f"F1 скрытых условий с точной границей и типом — {number(exact['f1'], percent=True) or '—'}.",
        ("Критерии выбора новой модели выполнены." if report["promoted"]
         else "По зафиксированному критерию основной версией остаётся BERT v3."),
    ]
    return {
        "summary": "160 новых семейств запросов. Примеры ниже составлены для демонстрации.",
        "tables": [{"title": "Слепой тест N5", "columns": [
            "Метод", "Точность", "Полнота", "Весь набор верен",
        ], "rows": rows}],
        "notes": notes,
        "examples": examples,
    }


def bx_section(report, pilot=False):
    eligible = report["metrics"][report["primary_label"]]
    rows = [["Исходный BX", number(eligible["baseline"]), "0", None, None]]
    for key, result in eligible["variants"].items():
        rows.append([BX_MODELS.get(key, key), number(result["ndcg"]),
                     number(result["delta"]), confidence(result.get("ci95")),
                     result.get("reordered_gains")])
    summary = (
        f'{count(report["groups"])} выдач, {count(report["candidates"])} кандидатов и '
        f'{count(eligible["eligible"])} пригодных для метрики контакта выдач.'
    )
    notes = [
        "Дисконт BX равен 0,8 в степени позиции. Метка цели — целевой контакт за 7 дней.",
        "Ретроспективное сравнение на фиксированном пуле кандидатов.",
    ]
    if pilot:
        notes.append(f'Прямой Qwen · {report["qwen"]["seconds"] / 60:.1f} мин.'
                     .replace(".", ",", 1))
    else:
        notes.append(f'Учитель Qwen выдал {count(report["teacher_valid"])} проверяемых '
                     'перестановок на обучающих выдачах.')
        if "student_qwen" in eligible["variants"]:
            variants = eligible["variants"]
            difference = variants["student_qwen"]["ndcg"] - variants["student_history"]["ndcg"]
            interval = confidence(report["teacher_over_control_ci"])
            notes.append(f"Разница после добавления предпочтений Qwen {number(difference)}. "
                         f"Парный 95% интервал {interval}.")
    return {
        "summary": summary,
        "tables": [{"title": "NDCG по целевому контакту",
                    "columns": ["Метод", "NDCG", "Δ к BX", "95% интервал Δ",
                                "Изменённый порядок меток"], "rows": rows}],
        "notes": notes,
    }


def add_bx_followup(section, report):
    selection = report["followup_selection"]
    label = report["metrics"][report["primary_label"]]
    variants = label["variants"]
    paired = report["followup_paired"]
    comparisons = (
        ("BTC · повторы и давность", "student_btc_control",
         selection["btc_selected"], "btc_selected_over_control"),
        ("Qwen · настройка веса учителя", "student_history",
         selection["qwen_selected"], "qwen_selected_over_control"),
    )
    rows = []
    for caption, control, winner, key in comparisons:
        effect = paired[key]
        rows.append([caption, number(variants[control]["ndcg"]), number(variants[winner]["ndcg"]),
                     number(effect["delta"]), confidence(effect["ci95"]), count(effect["eligible"])])
    section["tables"].insert(0, {
        "title": "Новая итерация на октябрьском тесте",
        "columns": ["Сравнение", "Контроль", "После настройки", "Δ NDCG",
                    "Парный 95% интервал", "Выдачи"],
        "rows": rows,
    })
    section["notes"].append(
        "Для нового сравнения история BTC одинакова у обоих вариантов. "
        f"На выборке настройки доля Qwen в обучении составила {number(selection['qwen_weight'], percent=True)}. "
        "Октябрьские сравнения разведочные. Подтверждение требует нового временного теста."
    )


def add_filter_followup(section, report, population=None):
    models = {
        "v3": "Текущий BERT v3",
        "n6_frozen": "Новый поиск + прежние веса",
        "n6_control": "Новый поиск + переобученный BERT",
        "n6_qwen": "Новый поиск + примеры Qwen",
    }
    keys = ("filter_precision", "filter_recall", "exact_filters")
    rows = []
    for model, name in models.items():
        metrics = report["metrics"][model]["families"]
        rows.append([name, *(number(metrics[key], percent=True) for key in keys)])
    section["tables"].insert(0, {
        "title": f'Слепой тест N6 · {count(report["families"])} семейств',
        "columns": ["Метод", "Точность", "Полнота", "Весь набор верен"],
        "rows": rows,
    })
    chosen = report["winner"]
    comparison = report["comparisons"][f"{chosen}_vs_v3"]["families"]
    checks = [
        [label, percentage_points(comparison[key]["difference"]),
         " … ".join(percentage_points(bound) for bound in comparison[key]["ci95"])
         if comparison[key]["ci95"] else None]
        for key, label in zip(keys, ("Точность", "Полнота", "Весь набор верен"), strict=True)
    ]
    section["tables"].insert(1, {
        "title": f"Разница с BERT v3 · {models[chosen]}",
        "columns": ["Метрика", "Δ, п.п.", "Парный 95% интервал"],
        "rows": checks,
    })
    hidden = report["hidden"]
    hidden_rows = [
        [label, row["gold"], row["predicted"], row["tp"], number(row["f1"], percent=True)]
        for key, label in (("none", "Исходный ответ"), ("rules", "Словарные правила"), ("bio", "BERT BIO"))
        for row in (hidden[key]["all"],)
    ]
    section["tables"].insert(2, {
        "title": "Скрытые пожелания · точные границы и тип",
        "columns": ["Метод", "В эталоне", "Найдено", "Верно", "Строгий F1"],
        "rows": hidden_rows,
    })
    coverage = report["candidate_coverage"]
    section["notes"].insert(0,
        f'До BERT найдено {coverage["n6"]["supplied"]} из {coverage["n6"]["gold"]} '
        f'эталонных фильтров. BERT v3 получал {coverage["v3"]["supplied"]}. '
        f'Решение по основному методу: {models[chosen] if report["promoted"] else models["v3"]}.'
    )
    if population:
        rows = [
            [models[name], count(metrics["texts_with_filters"]), count(metrics["events_with_filters"])]
            for name, metrics in population["totals"].items()
        ]
        section["tables"].insert(3, {
            "title": "Покрытие на всей выгрузке",
            "columns": ["Метод", "Текстов с фильтром", "Поисковых событий с фильтром"],
            "rows": rows,
        })


def collect(args):
    pilot = load(args.bx, "pilot-metrics.json")
    profiles = bx_section(pilot, pilot=True)
    scopes = {
        "all": "Все пригодные выдачи",
        "common": "Доступны оба профиля",
        "same_k": "Одинаковое число фактов",
    }
    comparisons = {
        "direct_profile_vs_template": "Qwen ранжирует список",
        "match_profile_vs_template": "Сопоставление по фактам",
    }
    rows = []
    for key, name in comparisons.items():
        for scope, label in scopes.items():
            comparison = pilot["profile_paired"][key][scope]
            rows.append([name, label, comparison["eligible"], number(comparison["delta"]),
                         confidence(comparison.get("ci95"))])
    profiles["tables"].append({
        "title": "Профиль от Qwen против профиля по правилам",
        "columns": ["Метод", "Выдачи", "Число", "Δ NDCG", "95% интервал"],
        "rows": rows,
    })
    examples = []
    for index, case in enumerate(load(args.bx, "profile-cases.json"), 1):
        movements = []
        for item in case["candidates"]:
            if item["from"] == item["to"]:
                continue
            car = " ".join(str(item[key]) for key in ("brand", "model", "year")
                           if item.get(key) is not None)
            movements.append(f'{item["from"]} → {item["to"]} {car}'.strip())
        examples.append({"title": f"Пример {index}", "items": [
            ["Объявлений в доступном профиле", case["history_items"]],
            ["Факты по правилам", " · ".join(case["template_facts"])],
            ["Факты по выбору Qwen", " · ".join(case["llm_facts"])],
            ["Поддержка выбранных фактов",
             ", ".join(str(fact["count"]) for fact in case["evidence"]) + " объявлений"],
            ["Позиции BX в порядке Qwen", " → ".join(map(str, case["listwise_positions"]))],
            ["Изменившие позицию объявления", " · ".join(movements)],
        ]})
    profiles["examples"] = examples
    bx = bx_section(load(args.bx, "full-metrics.json"))
    if getattr(args, "bx_followup", None):
        add_bx_followup(bx, load(args.bx_followup, "full-metrics.json"))
    filters = filters_section(args.text2filter)
    if getattr(args, "text_followup", None):
        population = args.text_followup / "population.json"
        add_filter_followup(filters, load(args.text_followup, "metrics.json"),
                            load(args.text_followup, population.name) if population.exists() else None)
        if (args.text_followup / "demo_examples.json").exists():
            filters["examples"] = load(args.text_followup, "demo_examples.json")
            filters["summary"] = (
                "Закрытый тест N6 на 560 семействах. Показаны два проверенных примера "
                "из теста без персональных данных и один демонстрационный запрос."
            )
    sections = {"filters": filters, "bx": bx, "profiles": profiles}
    if getattr(args, "text_archive", None):
        from text2filter_error_report import build_errors
        sections["errors"], sections["no-filters"] = build_errors(args.text_followup, args.text_archive)
    return {"updated": args.date, "sections": sections}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--text2filter", required=True, type=Path)
    parser.add_argument("--bx", required=True, type=Path)
    parser.add_argument("--bx-followup", type=Path)
    parser.add_argument("--text-followup", type=Path)
    parser.add_argument("--text-archive", type=Path, help="Include the private N6 error breakdown")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--date", required=True)
    args = parser.parse_args()
    if args.text_archive and not args.text_followup:
        parser.error("--text-archive requires --text-followup")
    payload = collect(args)
    with args.out.open("x", encoding="utf-8") as file:
        json.dump(payload, file, ensure_ascii=False, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
