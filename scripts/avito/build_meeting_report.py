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
    rows = "".join(
        "<tr>" + "".join(f"<td>{html_text(value)}</td>" for value in row) + "</tr>"
        for row in table["rows"]
    )
    return (
        '<div class="table-wrap" tabindex="0"><table>'
        f'<caption>{html_text(table["title"])}</caption>'
        f"<thead><tr>{headings}</tr></thead><tbody>{rows}</tbody></table></div>"
    )


def render_example(example):
    fields = "".join(
        f"<dt>{html_text(label)}</dt><dd>{html_text(value)}</dd>"
        for label, value in example["items"]
    )
    return f'<article class="example"><h3>{html_text(example["title"])}</h3><dl>{fields}</dl></article>'


def render_section(key, title, section):
    summary = section.get("summary", "Данные готовятся")
    notes = "".join(f"<li>{html_text(note)}</li>" for note in section.get("notes", []))
    tables = "".join(render_table(table) for table in section.get("tables", []))
    examples = "".join(render_example(example) for example in section.get("examples", []))
    return (
        f'<section id="{key}" aria-labelledby="{key}-heading">'
        f'<h2 id="{key}-heading">{html_text(title)}</h2><p class="summary">{html_text(summary)}</p>'
        f'{tables}<div class="examples">{examples}</div>'
        + (f'<ul class="notes">{notes}</ul>' if notes else "")
        + "</section>"
    )


def render(payload):
    sections = payload["sections"]
    navigation = "".join(f'<a href="#{key}">{label}</a>' for key, (label, _) in SECTIONS.items())
    content = "".join(
        render_section(key, title, sections.get(key, {}))
        for key, (_, title) in SECTIONS.items()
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
