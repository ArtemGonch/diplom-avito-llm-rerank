"""Append changed-case diagnostics and preserve the original N12 estimates."""

import os, json
from run_text2filter_n13 import OUT, D
from run_text2filter_n10 import read_json, read, filter_key
from report_n11 import describe, safe


def build():
    m = read_json(OUT / "aggregate.json")
    labels = {"year": "Слитное написание года", "suffix": "Уточнение модели"}
    summary = "<section><h2>N13 · проверка отдельных правок</h2><p>Все изменённые семейства из оставшихся 50 783. Считаем случаи, где число ошибочных и пропущенных фильтров уменьшилось или выросло. Это отдельная проверка, общая F1 здесь не измерялась.</p><article><table><tr><th>Правка</th><th>После очистки</th><th>Лучше</th><th>Хуже</th><th>Без разницы</th><th>Критерий</th></tr>"
    for k, v in m["results"].items():
        summary += (
            "<tr><td>"
            + labels[k]
            + "</td>"
            + "".join(
                f"<td>{v.get(f, 0)}</td>" for f in ["clean", "wins", "losses", "ties"]
            )
            + ("<td>Пройден</td>" if v["passes"] else "<td>Не пройден</td>")
            + "</tr>"
        )
    summary += "</table></article></section>"
    cards = []
    for r in read(OUT / "test_labels.jsonl"):
        if r["intent"] == "parts" or m["version"] not in r["arms"]:
            continue
        arm = r["arms"][m["version"]]
        old, new, ref = arm["old"], arm["new"], r["filters"]
        y, a, b = [set(map(filter_key, v)) for v in [ref, old, new]]
        cards.append(
            [
                safe(r["query"]),
                arm["kinds"][0],
                describe(ref),
                describe(old),
                describe(new),
                len(y ^ a),
                len(y ^ b),
            ]
        )
    folder = D / "demo"
    base = (folder / "index.html").read_text()
    top = base.split("<section>")[0]
    start = base.index("<section><h2>Проверить пример")
    end = base.index("</script>", start)
    ui = (
        base[start:end]
        .replace('value="model">Модель по марке', 'value="suffix">Уточнение модели')
        .replace('value="unlock">Новый ответ', 'value="year">Слитный год')
        .replace('<option value="same">Без изменений</option>', "")
    )
    ui = (
        ui.split("const data=")[0]
        + "const data="
        + json.dumps(cards, ensure_ascii=False).replace("<", r"\u003c")
        + ",$=k=>"
        + ui.rsplit(",$=k=>", 1)[1]
    )
    ui = ui.replace("['N12',r[4]]", "['N13',r[4]]").replace(
        "['N11',r[3]]", "['До правки',r[3]]"
    )
    (folder / "n13.html").write_text(
        top
        + summary
        + ui
        + '</script><a href="index.html">Вернуться к общим метрикам</a></main></html>'
    )
    if 'href="n13.html"' not in base:
        (folder / "index.html").write_text(
            base.replace(
                "<main>",
                '<main><p><a href="n13.html">N13 · уточнения моделей и слитные годы →</a></p>',
                1,
            )
        )
    public = (D / "Text2Filter_N11_N12_aggregates.html").read_text()
    (OUT / "Text2Filter_N11_N13_aggregates.html").write_text(
        public.replace("</main>", summary + "</main>")
    )


if __name__ == "__main__":
    os.umask(0o077)
    build()
