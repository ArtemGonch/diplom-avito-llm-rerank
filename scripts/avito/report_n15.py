"""Final local demo and a row-free standalone HTML version."""

import os, json
from run_text2filter_n15 import D, DEST, TARGET, read, read_json
from report_n11 import describe, safe, filter_key
from report_n14 import build as previous


def build():
    previous()
    folder = D / "demo"
    base = (folder / "index.html").read_text()
    m = read_json(TARGET / "aggregate.json")
    v = m["results"]
    t = read_json(TARGET / "latency.json")
    verdict = "Принято" if v["passes"] else "Отклонено"
    summary = f"""<section><h2>N15 · марка из правил Qwen</h2><p>{verdict}. Только если вся система промолчала, проверяем единственную марку из правил Qwen. Из {m["frame"]} семейств изменилось {v["changed"]}. После исключения запчастей осталось {v["n"]}.</p><p>Верных добавлений {v["wins"]}, ошибочных {v["losses"]}. Точность новых значений {v["added_precision"]:.2%} при пороге 90%. В {v["empty"]} случаях в эталоне вообще нет фильтров. Оценка дополнительного риска {v["risk"] * 100:.3f} п.п. при допуске 0,2 п.п.</p><p>Задержка принятой конфигурации на CPU в один поток p95 {t["p95"]:.2f} мс по {t["n"]} вызовам. Этот срез не измеряет общий F1.</p></section>"""
    cards = []
    for r in read(TARGET / "test_labels.jsonl"):
        if r["intent"] == "parts":
            continue
        ref, new = r["filters"], r["new"]
        y, b = [set(map(filter_key, v)) for v in [ref, new]]
        cards.append(
            [
                safe(r["query"]),
                "make",
                describe(ref),
                "—",
                describe(new),
                len(y),
                len(y ^ b),
            ]
        )
    src = (folder / "n13.html").read_text()
    ui = src[src.index("<section><h2>Проверить пример") :]
    ui = (
        ui.split("const data=")[0]
        + "const data="
        + json.dumps(cards, ensure_ascii=False).replace("<", r"\u003c")
        + ",$=k=>"
        + ui.rsplit(",$=k=>", 1)[1]
    )
    ui = ui.replace(
        '<option value="suffix">Уточнение модели</option><option value="year">Слитный год</option>',
        "",
    ).replace("['N13',r[4]]", "['Кандидат N15',r[4]]")
    (folder / "n15.html").write_text(src.split("<section>")[0] + summary + ui)
    links = '<nav style="display:flex;flex-wrap:wrap;gap:14px;padding-bottom:18px"><a href="#rules">Словари и регулярки</a><a href="n11.html">N11 · BERT</a><a href="n13.html">N13 · модели</a><a href="n14.html">N14 · числа</a><a href="n15.html">N15 · марки</a></nav>'
    page = base.split("<main>")[0] + "<main>" + links + base[base.index("<section>") :]
    page = page.replace("Задержка p95 на CPU", "Задержка N12 p95 на CPU")
    (folder / "index.html").write_text(page)
    public = (DEST / "Text2Filter_N11_N14_aggregates.html").read_text()
    (TARGET / "Text2Filter_N11_N15_aggregates.html").write_text(
        public.replace("</main>", summary + "</main>")
    )


if __name__ == "__main__":
    os.umask(0o077)
    build()
