"""Show ablation and standalone results with distinct denominators."""

from run_text2filter_n12 import D
from run_text2filter_n10 import read_json
import os

LABELS = {
    "v3": "BERT v3",
    "current": "BERT + объём и варианты написания",
    "dictionary": "Только словарь Qwen",
    "patterns": "Только регулярные выражения Qwen",
    "combined": "Словарь и регулярные выражения Qwen",
    "qwen": "Прямой ответ Qwen",
    "v3_dictionary": "v3 + словарь Qwen",
    "v3_patterns": "v3 + регулярки Qwen",
    "v3_combined": "v3 + оба набора Qwen",
    "current_dictionary": "База с правками + словарь Qwen",
    "current_patterns": "База с правками + регулярки Qwen",
    "current_combined": "База с правками + оба набора Qwen",
    "full": "N12 целиком",
    "no_qwen_dict": "Без словаря Qwen",
    "no_qwen_patterns": "Без регулярных выражений Qwen",
    "no_qwen_rules": "Без обоих компонентов Qwen",
    "no_numbers": "Без числовых правил N11",
    "no_categories": "Без правил для категорий N11",
    "no_lexicon": "Без словаря подтверждённых форм N11",
    "no_badges": "Без индексов BMW и Mercedes",
    "no_base_alias_displacement": "Без объёма и вариантов написания в базе",
}


def tables():
    metrics = read_json(D / "ablation.json")
    out = '<section id="rules"><h2>Словари и регулярные выражения</h2><p>Проверяем 207 словарных записей и 115 шаблонов Qwen для основных фильтров. Сначала применяем подходы по отдельности. В строках с BERT правила Qwen заполняют только отсутствующие атрибуты. Затем отключаем по одному компоненту N12 без переобучения. Изменения F1 нельзя складывать.</p>'
    for s, title in [
        ("clean", "Без запчастей"),
        ("supported", "Только однозначные запросы с фильтрами"),
    ]:
        v = metrics[s]
        out += f"<details><summary>{title} · {v['full']['n']} примеров</summary>"
        for standalone in [True, False]:
            out += (
                "<h3>"
                + ("Отдельные подходы" if standalone else "Отключение компонентов")
                + "</h3><article><table><tr><th>Вариант</th><th>Точность</th><th>Полнота</th><th>F1</th><th>Весь набор</th><th>"
                + ("Покрытие" if standalone else "Δ F1, п.п.")
                + "</th></tr>"
            )
            for k, label in LABELS.items():
                if k != "full" and standalone == k.startswith("no_"):
                    continue
                row = v[k]
                last = (
                    f"{row['coverage']:.2%}"
                    if standalone
                    else f"{100 * (row['f1'] - v['full']['f1']):+.3f}"
                )
                out += (
                    "<tr><td>"
                    + label
                    + "</td>"
                    + "".join(
                        f"<td>{row[j]:.2%}</td>"
                        for j in ("precision", "recall", "f1", "exact")
                    )
                    + "<td>"
                    + last
                    + "</td></tr>"
                )
            out += "</table></article>"
        out += "</details>"
    return (
        out
        + "<p>Покрытие означает долю непустых ответов. Во второй выборке убраны широкие запросы и случаи с условиями вне доступных фильтров. Это дополнительный анализ после основного сравнения.</p></section>"
    )


def build():
    for path in [D / "demo/index.html", D / "Text2Filter_N11_N12_aggregates.html"]:
        content = path.read_text()
        if 'id="rules"' not in content:
            path.write_text(content.replace("</section>", "</section>" + tables(), 1))


if __name__ == "__main__":
    os.umask(0o077)
    build()
