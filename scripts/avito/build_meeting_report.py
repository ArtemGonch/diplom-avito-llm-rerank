#!/usr/bin/env python3
"""Render the local thesis meeting report from a curated artifact."""

import argparse
from html import escape
import json
from pathlib import Path
from string import Template


ROOT = Path(__file__).resolve().parents[2]
TEMPLATE = ROOT / "apps" / "avito_case_browser" / "meeting.html"
SECTIONS = {
    "filters": ("Text2Filter", "Поисковый запрос и фильтры"),
    "errors": ("Ошибки Text2Filter", "Ошибки BERT v3 на тесте N6"),
    "no-filters": ("Запросы без фильтров Astra", "Запросы без применимых фильтров по Astra"),
    "n7-parts": ("Запчасти", "Что изменила очистка от запчастей"),
    "n7-astra": ("Качество Astra", "Независимый аудит разметки Astra"),
    "n7-retrieval": ("Поиск фильтра", "Поиск поколений и разметка с объявлениями"),
    "n8-recall": ("Откуда выросла полнота", "Откуда выросла полнота"),
    "n9-compare": ("Сравнение v3, N8 и N9", "Сравнение v3, N8 и N9"),
    "bx": ("Полный тест BX", "Переранжирование объявлений"),
    "profiles": ("Пилот Qwen", "Профили и прямое ранжирование"),
}


def html_text(value):
    return escape("—" if value is None else str(value))


def render_table(table):
    columns = table["columns"]
    if not columns or any(len(row) != len(columns) for row in table["rows"]):
        raise ValueError("Each row must match the table columns")
    headings = "".join(f'<th scope="col">{html_text(label)}</th>' for label in columns)
    cohorts = table.get("cohorts")
    rows = "".join(
        (f'<tr data-cohort="{html_text(row[0])}">' if cohorts else "<tr>")
        + "".join(f"<td>{html_text(value)}</td>" for value in row) + "</tr>"
        for row in table["rows"]
    )
    selector = ""
    if cohorts:
        options = '<option value="">Все срезы</option>' + "".join(
            f'<option value="{html_text(label)}">{html_text(label)}</option>' for label in cohorts
        )
        selector = f'<label class="cohort-picker">Выборка <select data-cohorts>{options}</select></label>'
    return (
        selector + '<div class="table-wrap" tabindex="0"><table>'
        f'<caption>{html_text(table["title"])}</caption>'
        f"<thead><tr>{headings}</tr></thead><tbody>{rows}</tbody></table></div>"
    )



def render_example(example):
    fields = "".join(
        f"<dt>{html_text(label)}</dt><dd>{html_text(value)}</dd>"
        for label, value in example["items"]
    )
    return f'<article class="example"><h3>{html_text(example["title"])}</h3><dl>{fields}</dl></article>'


def render_errors(errors):
    rows = errors["rows"]
    columns = errors["columns"]
    headings = "".join(f'<th scope="col">{html_text(label)}</th>' for label in columns)
    rendered = []
    for row in rows:
        if len(row["cells"]) != len(columns):
            raise ValueError("Invalid error row")
        kind = escape(" ".join(row["kinds"]), quote=True)
        cells = "".join(f"<td>{html_text(value or None)}</td>" for value in row["cells"])
        if "details" in row:
            cells = "".join(f"<td>{html_text(value or None)}</td>" for value in row["cells"][:-1])
            cells += (
                f'<td><details><summary>{html_text(row["cells"][-1])}</summary>'
                f'{html_text(row["details"])}</details></td>'
            )
        rendered.append(f'<tr data-kinds="{kind}">{cells}</tr>')
    defaults = [("generator selection", "Все пропуски"), ("generator", "Нет среди кандидатов"),
                ("selection", "Кандидат не попал в ответ"), ("extra", "Лишние фильтры"),
                ("", "Все ошибки")]
    options = "".join(f'<option value="{html_text(value)}">{html_text(label)}</option>'
                      for value, label in errors.get("options", defaults))
    label = html_text(errors.get("label", "Тип ошибки"))
    caption = html_text(errors.get("caption", "Запросы с ошибками"))
    return (
        '<div class="error-controls">'
        '<label>Поиск <input data-search type="search" placeholder="Слово из запроса или ответа"></label>'
        f'<label>{label} <select data-kind>{options}</select></label>'
        '<output data-count aria-live="polite"></output></div>'
        '<div class="table-wrap error-table" tabindex="0"><table>'
        f'<caption>{caption}</caption><thead><tr>{headings}</tr></thead>'
        f'<tbody>{"".join(rendered)}</tbody></table></div>'
    )


def render_section(key, title, section):
    summary = section.get("summary", "Данные готовятся")
    notes = "".join(f"<li>{html_text(note)}</li>" for note in section.get("notes", []))
    tables = "".join(render_table(table) for table in section.get("tables", []))
    examples = "".join(render_example(example) for example in section.get("examples", []))
    errors = render_errors(section["errors"]) if "errors" in section else ""
    return (
        f'<section id="{key}" aria-labelledby="{key}-heading">'
        f'<h2 id="{key}-heading">{html_text(title)}</h2><p class="summary">{html_text(summary)}</p>'
        f'{tables}{errors}<div class="examples">{examples}</div>'
        + (f'<ul class="notes">{notes}</ul>' if notes else "")
        + "</section>"
    )


def render(payload):
    sections = payload["sections"]
    optional = {"errors", "no-filters", "n7-parts", "n7-astra", "n7-retrieval", "n8-recall", "n9-compare"}
    visible = {key: titles for key, titles in SECTIONS.items() if key not in optional or key in sections}
    navigation = "".join(f'<a href="#{key}">{label}</a>' for key, (label, _) in visible.items())
    content = "".join(
        render_section(key, title, sections.get(key, {}))
        for key, (_, title) in visible.items()
    )
    return Template(TEMPLATE.read_text(encoding="utf-8")).substitute(
        updated=html_text(payload["updated"]), navigation=navigation, content=content
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    page = render(json.loads(args.input.read_text(encoding="utf-8")))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as destination:
        destination.write(page)


if __name__ == "__main__":
    main()
