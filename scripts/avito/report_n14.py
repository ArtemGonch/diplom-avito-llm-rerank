"""Combine offline reports, retaining one tab per fresh comparison."""

import os, json
from run_text2filter_n14 import D, DEST, OUT, read, read_json
from report_n11 import describe, safe, filter_key
from report_n12 import build as n12
from report_rules_n12 import build as rules
from report_n13 import build as n13


def build():
    n12()
    rules()
    n13()
    folder = D / "demo"
    base = (folder / "index.html").read_text()
    m = read_json(DEST / "aggregate.json")
    v = m["results"]
    t = read_json(DEST / "latency.json")
    summary = f"""<section><h2>N14 · повторная проверка чисел</h2><p>После восстановления марки или модели снова ищем год выпуска и объём двигателя. Проверили все {v["changed"]} изменённых ответов из {m["frame"]} семейств. После исключения запчастей осталось {v["clean"]}.</p><p>Лучше — {v.get("wins", 0)}, хуже — {v.get("losses", 0)}, столько же ошибок — {v.get("ties", 0)}. Верных фильтров стало на {v["gained"] - v["lost"]} больше. Полностью верных разборов было {v["old_exact"]}, стало {v["new_exact"]}. Это отдельная проверка только затронутых случаев.</p><p>Локальный p95 финальной версии {t["p95"]:.2f} мс по {t["n"]} вызовам, один поток CPU.</p></section>"""
    cards = []
    for r in read(DEST / "test_labels.jsonl"):
        if r["intent"] == "parts":
            continue
        arm = r["arms"]["combined"]
        old, new, ref = arm["old"], arm["new"], r["filters"]
        y, a, b = [set(map(filter_key, v)) for v in [ref, old, new]]
        kind = (
            "year"
            if any(v["attr_id"] == "164669" for v in new[len(old) :])
            else "engine"
        )
        cards.append(
            [
                safe(r["query"]),
                kind,
                describe(ref),
                describe(old),
                describe(new),
                len(y ^ a),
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
    ui = (
        ui.replace('value="suffix">Уточнение модели', 'value="engine">Объём двигателя')
        .replace("Слитный год", "Год выпуска")
        .replace("['N13',r[4]]", "['N14',r[4]]")
    )
    (folder / "n14.html").write_text(src.split("<section>")[0] + summary + ui)
    (folder / "index.html").write_text(
        base.replace(
            "<main>",
            '<main><p><a href="n14.html">N14 · повторная проверка чисел →</a></p>',
            1,
        )
    )
    public = (OUT / "Text2Filter_N11_N13_aggregates.html").read_text()
    (DEST / "Text2Filter_N11_N14_aggregates.html").write_text(
        public.replace("</main>", summary + "</main>")
    )


if __name__ == "__main__":
    os.umask(0o077)
    build()
