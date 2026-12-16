"""Portable summary without examples; local report includes searchable blind test cases."""

import os, json
from evaluate_n16 import D, load, read_json, filter_key, ARMS
from report_n11 import describe, safe
from prepare_n16 import R

NAMES = ["Qwen", "Astra · те же данные", "Astra · расширенные данные"]
TITLES = {
    "alias": "Словарь",
    "pattern": "Регулярные выражения",
    "both": "Оба набора",
    "v3_alias": "BERT + словарь",
    "v3_pattern": "BERT + регулярные выражения",
    "v3_both": "BERT + оба набора",
    "current_both": "BERT с прежними правками + оба набора",
    "cascade": "Вся система N14",
}


def table(d):
    rows = ""
    for k, title in TITLES.items():
        rows += (
            "<tr><td>"
            + title
            + "</td>"
            + "".join(f"<td>{d[a + '_' + k]['f1']:.2%}</td>" for a in ARMS)
            + "</tr>"
        )
    return (
        "<article><table><tr><th>Вариант · F1</th>"
        + "".join(f"<th>{v}</th>" for v in NAMES)
        + "</tr>"
        + rows
        + "</table></article>"
    )


def build():
    design, labels, preds, training = load()
    result = read_json(D / "aggregate.json")
    old = read_json(D / "replay.json")
    demo = R / "text2filter_n12/demo"
    base = (demo / "index.html").read_text()
    style = (
        base.split("<style>")[1]
        .split("</style>")[0]
        .replace("tr:last-child", "tr:hover")
    )
    c = result["clean"]
    n = c["v3"]["n"]
    parts = len(labels) - n
    contrast = result["effects"]["qwen_cascade__expanded_cascade"]
    delta = contrast["delta"]["f1"]
    lo, hi = delta["ci"]
    decision = (
        "Расширенные правила прошли проверку"
        if result["replace"]
        else "Оставляем действующую N14"
    )
    summary = f"""<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Text2Filter · Astra и Qwen</title><style>{style}summary{{cursor:pointer}}#card{{overflow-wrap:anywhere}}th{{white-space:normal}}td:first-child{{white-space:normal}}</style>
<header><div>AVITO AUTO　/　TEXT2FILTER N16<h1>Словари и регулярные выражения</h1>Qwen3-4B и GPT-6.3 Astra xhigh · 800 новых семейств</div></header><main>
<section><h2>{decision}</h2><p>Меняем только источник правил в полной системе. Изменение F1 {delta["delta"] * 100:+.2f} п.п., парный 95% интервал [{lo * 100:+.2f}, {hi * 100:+.2f}] п.п.</p>
<p>Изменения затронули {contrast["changed"]} ответов. Улучшений {contrast["wins"]}, ухудшений {contrast["losses"]}. Среди {c["v3"]["empty"]} пустых эталонов число изменившихся срабатываний — {contrast["delta"]["false_apply"]["changes"]}. Верхняя граница парного интервала изменения ложных ответов {100 * contrast["delta"]["false_apply"]["ci"][1]:.2f} п.п. при лимите 1 п.п. Из-за малого числа изменений оценка риска ненадёжна.</p><h2>Сравнение на {n} запросах без запчастей</h2>{table(c)}
<p>BERT v3 без дополнительных правил — {c["v3"]["f1"]:.2%} F1. Простое дополнение заполняет только пустые поля. В N14 правила получают прямой приоритет. Нейросети проверяют часть остальных кандидатов.</p>
<details><summary>Как проверяли</summary><p>Отобрали 800 из {design["panel"]} ранее не использованных семейств, исключили {parts} запросов о запчастях. Метрики взвешены по обратной вероятности отбора. Разметчики Astra работали вслепую. Совпало {result["agreement"]["filters"]} из {result["agreement"]["n"]} повторно проверенных наборов. Эталон машинный, одна модель использована и для генерации, и для оценки в разных сессиях.</p><p>Qwen видела до восьми примеров за вызов. Astra написала генератор на Python по всем блокам сразу. Это сравнение способов создания правил с разным вычислительным бюджетом. Расширенная Astra использовала справочник, прежние ответы четырёх систем, включая Qwen, и {design["history"]} размеченных текстов. Частоты использовались для отбора и оценки. Сам генератор их напрямую не взвешивал. Самые частые запросы уже были использованы ранее и в новый тест не вошли. Генераторы не получали тестовые ответы. Время измерено на 1 000 локальных запросов на CPU.</p></details></section>"""
    summary += "<section><h2>Показатели на новых запросах</h2><article><table><tr><th>Система</th><th>Точность</th><th>Полнота</th><th>Весь набор</th><th>Ложный ответ</th><th>Покрытие</th></tr>"
    for k, title in [("both", "Правила"), ("v3_both", "BERT"), ("cascade", "N14")]:
        for a, label in zip(ARMS, NAMES):
            v = c[a + "_" + k]
            summary += (
                "<tr><td>"
                + title
                + " · "
                + label
                + "</td>"
                + "".join(
                    f"<td>{v[j]:.2%}</td>"
                    for j in ("precision", "recall", "exact", "false_apply", "coverage")
                )
                + "</tr>"
            )
    summary += "</table></article><p>Ложные ответы считаем среди пустых эталонов. Покрытие показывает долю запросов с непустым ответом.</p></section>"
    summary += "<section><h2>Что прошло отбор</h2><article><table><tr><th>Источник</th><th>Словарь</th><th>Регулярки</th><th>Правила p95, мс</th><th>N14 p95, мс</th></tr>"
    for a, label in zip(ARMS, NAMES):
        v = training[a]
        summary += f"""<tr><td>{label}</td><td>{v["counts"]["alias"]}</td><td>{v["counts"]["pattern"]}</td><td>{v["timing"]["both"]["p95"]:.2f}</td><td>{v["timing"]["cascade"]["p95"]:.2f}</td></tr>"""
    summary += "</table></article><p>Каждое правило должно совпасть минимум с двумя разными семействами и ни разу не противоречить разметке на проверочных исторических данных.</p>"
    for key, label in [
        ("supported", "Только однозначные запросы"),
        ("all", "Включая запчасти"),
        ("traffic", "С весом по частоте событий"),
    ]:
        summary += (
            f"<details><summary>{label} · {result[key]['v3']['n']}</summary>"
            + table(result[key])
            + "</details>"
        )
    summary += f"""<details><summary>Прежний тест N12 · 935 примеров</summary><p>Словарь и регулярки отдельно — Qwen {old["qwen"]["both"]["f1"]:.2%}, Astra {old["astra"]["both"]["f1"]:.2%}. Вместе с BERT v3 — Qwen {old["qwen"]["v3_both"]["f1"]:.2%}, Astra {old["astra"]["v3_both"]["f1"]:.2%}. Расширенную версию на этих примерах не оцениваем, они входят в её историю.</p></details></section>"""
    diag = read_json(D / "diagnostic.json")
    summary += f"""<section><h2>Отдельная проверка менее строгого отбора</h2><p>Минимум три семейства и точность от 92% на истории. Словарь и шаблоны дали {diag["clean"]["both"]["f1"]:.2%} F1, с BERT v3 — {diag["clean"]["v3_both"]["f1"]:.2%}, в N14 — {diag["clean"]["cascade"]["f1"]:.2%}. Этот вариант не участвовал в основном решении о замене.</p></section>"""
    (D / "Text2Filter_N16_aggregates.html").write_text(summary + "</main></html>")
    data = []
    for i, r in labels.items():
        if r["intent"] == "parts":
            continue
        row = [safe(r["query"]), describe(r["filters"])]
        y = set(map(filter_key, r["filters"]))
        for k in ["both", "v3_both", "cascade", "alias", "pattern"]:
            variants = [preds[a][i]["pred"][k] for a in ARMS]
            row.append(
                [[describe(v), len(y ^ set(map(filter_key, v)))] for v in variants]
            )
        data.append(row)
    body = """<section><h2>Разбор примеров</h2><select id="mode" aria-label="Система"><option value="2">Оба набора</option><option value="3">BERT и правила</option><option value="4">N14</option><option value="5">Словарь</option><option value="6">Регулярки</option></select>
<select id="arm" aria-label="Версия Astra"><option value="2">Astra · расширенная</option><option value="1">Astra · исходная</option></select>
<select id="diff" aria-label="Фильтр"><option value="all">Все</option><option value="better">Лучше Qwen</option><option value="worse">Хуже Qwen</option><option value="miss">Ошибки Astra</option></select><input id="q" placeholder="Поиск"><p><button id="prev">Назад</button> <span id="counter"></span> <button id="next">Дальше</button></p><div id="card"></div>
<small>Сравниваем сумму лишних и пропущенных фильтров. Числа около ответов показывают число ошибок.</small></section><a href="index.html">Вернуться к предыдущим проверкам</a></main>
<script>const data=DATA,$=k=>document.getElementById(k);let rows=[],i=0;
function view(){let r=rows[i];$('prev').disabled=i===0;$('next').disabled=i+1>=rows.length;$('counter').textContent=r?(i+1)+' из '+rows.length:'Нет примеров';$('card').replaceChildren();if(!r)return;
function item(k,v){const p=document.createElement('p'),b=document.createElement('b');b.textContent=k;p.append(b,document.createElement('br'),v);$('card').append(p)}
item('Запрос',r[0]);item('Эталон Astra',r[1]);r[$('mode').value].forEach(([v,e],j)=>item(['Qwen','Astra · те же данные','Astra · расширенная'][j]+' · '+e,v))}
function change(){i=0;rows=data.filter(r=>{let v=r[$('mode').value],a=v[0][1],b=v[$('arm').value][1];return r[0].toLowerCase().includes($('q').value.toLowerCase())&&({better:b<a,worse:b>a,miss:b>0,all:true})[$('diff').value]});view()}
$('prev').onclick=()=>{i--;view()};$('next').onclick=()=>{i++;view()};for(let k of ['mode','arm','diff','q'])$(k).oninput=change;change()</script></html>"""
    (demo / "n16.html").write_text(
        summary
        + body.replace(
            "DATA", json.dumps(data, ensure_ascii=False).replace("<", r"\u003c")
        )
    )
    if 'href="n16.html"' not in base:
        (demo / "index.html").write_text(
            base.replace(
                "<main>",
                '<main><section><a href="n16.html"><b>N16 · Сравнение Astra и Qwen →</b></a></section>',
                1,
            )
        )


if __name__ == "__main__":
    os.umask(0o077)
    build()
