"""Offline case browser and a separate, example-free summary for Drive."""

import json
import os
from run_text2filter_n12 import D, RUN, read
from report_n11 import describe, safe, filter_key, read_json


def comparison(stats, titles):
    rows = ""
    for title, v in zip(titles, stats):
        rows += (
            "<tr><td>"
            + title
            + "</td>"
            + "".join(
                f"<td>{v[k]:.2%}</td>"
                for k in ("precision", "recall", "f1", "exact", "false_apply")
            )
            + "</tr>"
        )
    return (
        "<article><table><tr><th>Вариант</th><th>Точность</th><th>Полнота</th><th>F1</th><th>Весь набор</th><th>Ложные ответы</th></tr>"
        + rows
        + "</table></article>"
    )


def build():
    source = (RUN / "demo/index.html").read_text()
    style = (
        source.split("<style>")[1]
        .split("</style>")[0]
        .replace("tr:nth-child(3)", "tr:last-child")
    )
    m = read_json(D / "aggregate.json")
    old = read_json(RUN / "aggregate.json")
    a = m["agreement"]
    head = (
        """<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Avito Auto · Text2Filter</title><style>"""
        + style
        + """a{color:inherit}#card{overflow-wrap:anywhere}#card p{border-top:1px solid #dae5de;padding-top:10px}</style>
<header><div>AVITO AUTO　/　16 ДЕКАБРЯ 2026<h1>Что добавляет поиск фильтров</h1>Проверка двух гипотез на новых семействах запросов</div></header><main>"""
    )
    verdict = (
        "Новая версия прошла проверку"
        if m["passes"]
        else "Оставляем осторожную версию N11"
    )
    c = m["clean"]
    delta = m["paired"]["f1"]
    lo, hi = delta["ci"]
    head += f"""<section><h2>{verdict}</h2><p>Изменение F1 {delta["delta"] * 100:+.2f} п.п. · 95% интервал [{lo * 100:+.2f}, {hi * 100:+.2f}] п.п.</p>"""
    head += comparison(
        [c[k] for k in ["locked", "model", "unlock", "combined"]],
        [
            "N11 · осторожный",
            "+ модель по марке",
            "+ ответы на пустых",
            "N12 · оба изменения",
        ],
    )
    head += f"""<p>Верхняя граница прироста ложных ответов {m["risk_upper"] * 100:.2f} п.п. при допуске 1 п.п. Задержка p95 на CPU в один поток {m["timing"]["locked"]["p95"]:.2f} → {m["timing"]["combined"]["p95"]:.2f} мс.</p>
<details><summary>Как устроена проверка</summary><p>Из 51 783 семейств отобрали 320 из 922 новых ответов, 180 из 568 дополнений модели и 500 из 50 293 неизменённых. В таблице каждая группа взвешена по её реальному размеру. После исключения запчастей осталось {c["locked"]["n"]} из 1 000 примеров. Эталон Astra. Повторно совпало {a["filters"]} из {a["n"]} наборов фильтров. Ложные ответы считаются среди запросов без применимого фильтра. Интервалы рассчитаны парно по группам. Отдельные изменения показаны для диагностики.</p></details></section>"""
    ref = old["primary"]["metrics"]["clean"]["families"]
    previous = (
        "<section><h2>Предыдущая проверка · N11</h2>"
        + comparison(
            [ref["current"], ref["new"], old["secondary"]["candidate"]],
            [
                "BERT с прежними правками",
                "Полный вариант · отклонён",
                "Осторожный вариант",
            ],
        )
        + "<p>Здесь другие 1 110 семейств. Сравнивайте строки внутри каждой таблицы. Полный вариант превысил лимиты риска и задержки.</p></section>"
    )
    (D / "Text2Filter_N11_N12_aggregates.html").write_text(
        head + previous + "</main></html>"
    )
    cards = []
    for r in read(D / "test_labels.jsonl"):
        if r["intent"] == "parts":
            continue
        g, b, p = r["filters"], r["base"], r["base"] + r["model"] + r["unlock"]
        y, x, z = [set(map(filter_key, v)) for v in (g, b, p)]
        cards.append(
            [
                safe(r["query"]),
                r["group"],
                describe(g),
                describe(b),
                describe(p),
                len(x ^ y),
                len(z ^ y),
            ]
        )
    payload = json.dumps(cards, ensure_ascii=False).replace("<", r"\u003c")
    body = """<section><h2>Проверить пример</h2>
<select id="kind" aria-label="Группа"><option value="all">Все группы</option><option value="model">Модель по марке</option><option value="unlock">Новый ответ</option><option value="same">Без изменений</option></select>
<select id="diff" aria-label="Изменение"><option value="better">Исправления</option><option value="worse">Ухудшения</option><option value="miss">Есть ошибки</option><option value="all">Все примеры</option></select>
<input id="search" placeholder="Поиск по тексту"><div><button id="prev">Назад</button> <span id="counter"></span> <button id="next">Дальше</button></div><div id="card"></div>
<small>Изменение считаем по числу пропущенных и лишних фильтров. Здесь показаны отдельные примеры без весов.</small></section>
<script>const data=DATA,$=k=>document.getElementById(k);let rows=[],i=0;
function view(){let r=rows[i];$('prev').disabled=i===0;$('next').disabled=i+1>=rows.length;$('counter').textContent=r?(i+1)+' из '+rows.length:'Нет примеров';$('card').replaceChildren();if(!r)return;
for(let [n,v] of [['Запрос',r[0]],['Эталон Astra',r[2]],['N11',r[3]],['N12',r[4]]]){let p=document.createElement('p'),b=document.createElement('b');b.textContent=n;p.append(b,document.createElement('br'),v);$('card').append(p)}}
function change(){i=0;rows=data.filter(r=>['all',r[1]].includes($('kind').value)&&r[0].toLowerCase().includes($('search').value.toLowerCase())&&({better:r[6]<r[5],worse:r[6]>r[5],miss:r[6]>0,all:true})[$('diff').value]);view()}
$('prev').onclick=()=>{i--;view()};$('next').onclick=()=>{i++;view()};for(let k of ['kind','diff','search'])$(k).oninput=change;change()</script>""".replace(
        "DATA", payload
    )
    folder = D / "demo"
    folder.mkdir(exist_ok=True, mode=0o700)
    (folder / "n11.html").write_text(source)
    (folder / "index.html").write_text(
        head + body + previous + '<a href="n11.html">Примеры N11 →</a></main></html>'
    )


if __name__ == "__main__":
    os.umask(0o077)
    build()
