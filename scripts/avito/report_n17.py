"""Reproduce the N17/N18 development comparison and private error browser."""

import json, os
from html import escape
from evaluate_n19 import evaluate as audit
import numpy as np
from evaluate_n18 import D, PREV, load, read_json, key, quality
from evaluate_n17 import verify
from run_text2filter_n17 import (
    OLD,
    index,
    read,
    weights,
    make_index,
    apply,
    explicit,
    ARMS,
)
from n18_model import Repair, sp
from report_n11 import describe, safe

FIRST = {
    "base": "N14 · контроль",
    "rules": "+ правила Astra",
    "explicit": "Только проверка марки поверх N14",
    "combined": "N17 · правила и проверка марки",
}
LAST = {
    "base": "N14 · контроль",
    "rules": "N17",
    "restored": "Уточнение явной марки",
    "explicit": "+ варианты написания модели",
    "combined": "N18 · все проверки",
}


def development():
    cfg = read_json(PREV / "design.json")["config"]
    own = make_index(read(OLD / "history.jsonl"))
    data = {a: index(OLD / f"{a}_pred.jsonl") for a in ["qwen"] + ARMS}
    rows = [r for r in read(OLD / "test_labels.jsonl") if r["intent"] != "parts"]
    repair = Repair()
    outputs = []
    for r in rows:
        q = r["query"]
        b = data["qwen"][r["id"]]["pred"]["cascade"]
        p = apply(
            dict(
                query=q, base=b, **{a: data[a][r["id"]]["pred"]["both"] for a in ARMS}
            ),
            cfg,
            own,
        )
        outputs.append([key(v) for v in [b, explicit(p), *repair.stages(q, b, p, own)]])
    return {
        k: quality([key(r["filters"]) for r in rows], v, np.array(weights(rows)))
        for k, v in zip(LAST, zip(*outputs))
    }


def table(values, titles):
    s = "<article><table><tr><th>Вариант</th><th>Точность</th><th>Полнота</th><th>F1</th><th>Весь набор</th><th>Ложные ответы ↓</th><th>Покрытие</th></tr>"
    for k, t in titles.items():
        if k not in values:
            continue
        s += (
            "<tr><td>"
            + t
            + "</td>"
            + "".join(
                f"<td>{values[k][j]:.2%}</td>"
                for j in (
                    "precision",
                    "recall",
                    "f1",
                    "exact",
                    "false_apply",
                    "coverage",
                )
            )
            + "</tr>"
        )
    return s + "</table></article>"


def effect(d):
    lo, hi = d["ci"]
    return f"{100 * d['delta']:+.2f} п.п. [ {100 * lo:+.2f} … {100 * hi:+.2f} ]"


def section(x, titles, title):
    c = x["clean"]
    n = c["base"]["n"]
    delta = x["effects"]["combined"]["metrics"]
    return f"""<section><h2>{title} · {n} без запчастей из {x["all"]["base"]["n"]}</h2>{table(c, titles)}
<p>Изменение F1 последней строки к N14 и 95% интервал — {effect(delta["f1"])}. Проверка отбора относительно N14 — {"пройдена" if x.get("passes14", x["passes"]) else "не пройдена"}.</p>
<details><summary>Проверки перед заменой и другие срезы</summary>
<p>Точность {effect(delta["precision"])}, полнота {effect(delta["recall"])}, весь набор {effect(delta["exact"])}. Требуем прирост F1 по нижней границе и потерю до 1 п.п. по каждому из остальных показателей.</p>
<p>Новых ответов на пустых эталонах — {x["new_false"]}. Нижняя оценка числа пустых эталонов — {x["lower_empty"]}. Верхняя оценка риска — {x["risk_upper"]:.2%} при лимите 1%. p95 на 6 000 вызовов — {x["latency"]["timing"]["combined"]["p95"]:.2f} мс при лимите 40 мс.</p>
<h3>С учётом частоты семейства</h3>{table(x["traffic"], titles)}<h3>Включая запчасти</h3>{table(x["all"], titles)}</details></section>"""


def sensitivity(rows):
    groups = read_json(D / "design.json")["groups"]
    clean = [r for r in rows if r["intent"] != "parts"]
    subset = [
        r for r in clean if not any(t in sp(r["query"]) for t in ("gazel", "niva"))
    ]
    w = np.array([groups[r["group"]][0] / groups[r["group"]][1] for r in subset])
    ref = [key(r["filters"]) for r in subset]
    result = {k: quality(ref, [key(r[k]) for r in subset], w) for k in LAST}
    diff = [
        len(key(r["rules"]) ^ key(r["filters"]))
        - len(key(r["combined"]) ^ key(r["filters"]))
        for r in clean
        if key(r["rules"]) != key(r["combined"])
    ]
    return dict(
        subset=result,
        wins=sum(v > 0 for v in diff),
        losses=sum(v < 0 for v in diff),
        ties=diff.count(0),
    )


def build():
    _, one = verify()
    _, two = load()
    x, y = [read_json(d / "aggregate.json") for d in (PREV, D)]
    sensitivity_stats = sensitivity(two)
    (D / "sensitivity.json").write_text(json.dumps(sensitivity_stats, indent=2))
    z, changes = audit()
    dev = development()
    (D / "development.json").write_text(json.dumps(dev, indent=2))
    demo = D.parent / "text2filter_n12/demo"
    base = (demo / "index.html").read_text()
    style = (
        base.split("<style>")[1]
        .split("</style>")[0]
        .replace("tr:last-child", "tr:hover")
    )
    checks = [x["agreement"], y["agreement"]]
    config = read_json(PREV / "dev.json")["experiments"]
    titles = {}
    vals = {}
    for i, r in enumerate(config):
        c = r["config"]
        titles[i] = (
            " + ".join(
                {"expanded": "строгие", "relaxed": "мягкие", "astra": "исходные"}[a]
                for a in c["keys"]
            )
            + f" · защита {int(c['guard'])} · пустые {int(c['unlock'])} · голосов {c['votes']}"
        )
        vals[i] = r["metrics"]
    s = f"""<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Text2Filter · N17–N23</title><style>{style}summary{{cursor:pointer}}td:first-child,th{{white-space:normal}}td:nth-child(4){{font-weight:bold}}.hero{{color:#12684f;font-size:20px}}</style>
<header><div>AVITO AUTO　/　TEXT2FILTER　·　16 ДЕКАБРЯ<h1>Какие фильтры подтверждает запрос</h1>Словари и регулярные выражения Astra поверх BERT и прежнего каскада N14</div></header><main>
<section><h2>Основное сравнение · {y["choice"]}</h2><p class="hero">F1 на общей панели　N14 {y["clean"]["base"]["f1"]:.2%} → N17 {y["clean"]["rules"]["f1"]:.2%} → N18 {y["clean"]["combined"]["f1"]:.2%}</p>
<p>В N17 добавляем пропущенные поля по единственному непротиворечивому значению. Если исходный ответ пуст, для добавления фильтра нужны голоса минимум двух наборов. Убираем марку, выведенную только из модели. N18 сохраняет явно написанную марку, распознаёт варианты написания и проверяет конфликты марки, модели и кузова.</p>
<p>Отдельная проверка N18 против N17 с повторной выборкой всех групп, включая проверенные целиком. Изменение F1 — {effect(y["vs17"]["f1"])}. Решение учитывает также риск ложных ответов и скорость.</p></section>"""
    s += (
        section(y, LAST, "Общая панель")
        + "<!--cases-->"
        + section(x, FIRST, "Первый тест · вклад правил")
    )
    s += f"""<section><h2>Вклад N18 относительно N17</h2><p>Среди изменённых ответов без запчастей ошибок стало меньше в {sensitivity_stats["wins"]} случаях, больше в {sensitivity_stats["losses"]}, столько же в {sensitivity_stats["ties"]}. Считаем пропущенные и лишние значения. Доля непустых ответов немного снизилась.</p>
<details><summary>Сохраняется ли эффект без «Газели» и «Нивы»?</summary><p>Дополнительная проверка после просмотра ошибок. Исключили запросы, где после нормализации есть gazel или niva. Осталось {sensitivity_stats["subset"]["base"]["n"]} примеров. Этот срез не использовался при выборе.</p>{table(sensitivity_stats["subset"], LAST)}</details></section>"""
    s += f"""<section><h2>Насколько надёжна проверка</h2><p>Из 36 975 семейств выбрали по одному написанию. Эталон машинный, без ручной проверки. GPT-6.3 Astra xhigh видела текст и справочник. Независимые ответы по фильтрам совпали в {checks[0]["filters"]} из {checks[0]["n"]} и {checks[1]["filters"]} из {checks[1]["n"]} повторных проверок. На арбитраж по всем видам расхождений ушло {sum(a["arbitration"] for a in checks)}. Обе стороны используют одну модель и могут повторить общую ошибку.</p>
<p>Вторая панель включает первую. Дополнительно проверены все оставшиеся изменения N18. Оценки взвешены по обратной вероятности отбора внутри каждой группы, поэтому цифры контроля на двух панелях различаются. Для сравнения с N14 повторно выбирали только неполные группы 10 000 раз. Интервалы не учитывают ошибки разметки.</p>
<p>Ложные ответы — доля непустых прогнозов среди пустых эталонов. Покрытие — доля непустых прогнозов среди всех запросов. Известны тексты архива без эталонов при подготовке словарей. Перенос на будущие запросы требует отдельной проверки.</p></section>
<section><h2>Разработка · 739 запросов N16</h2>{table(dev, LAST)}<details><summary>Все конфигурации правил · {len(config)}</summary><p>1 — включено, 0 — выключено. Для пустого ответа нужны совпадения по полю минимум в двух наборах.</p>{table(vals, titles)}</details></section>"""
    fresh = z["counts"]["fresh"]
    totals = z["counts"]["all"]
    new = z["clean"]
    shift = 100 * (new["restricted"]["f1"] - new["combined"]["f1"])
    s += f"""<section><h2>N19 · стоит ли добавлять поколение по правилам?</h2>
<p>После первого теста проверили отдельную идею. Сохраняем поколения из N14, отключаем только новые предложения. Проверены все 24 затронутых запроса, включая запчасти. Из семи новых случаев улучшений {fresh.get("wins", 0)}, ухудшений {fresh.get("losses", 0)}, запчастей {fresh.get("parts", 0)}. Односторонний тест знаков на новых случаях дал p = {z["sign_p"]:.4f} при пороге 0,05.</p>
<p>После исключения запчастей во всей группе улучшений {totals.get("wins", 0)}, ухудшений {totals.get("losses", 0)}. Изменение F1 на уточнённой панели {shift:+.3f} п.п. После N19 оставили {z["choice"]}. Это дополнительный анализ после просмотра N17.</p>
{table(new, {"base": "N14", "combined": "N18", "restricted": "N19"})}<!--audit--></section>"""
    final = D.parent / "text2filter_n23"
    totals = read_json(final / "common.json")
    labels = dict(
        N14="N14 · контроль",
        N17="N17 · правила Astra и явная марка",
        N18="N18 · варианты и конфликты",
        N19="N19 · без новых поколений, отклонено",
        N20="N20 · марка внутри модели",
        N21="N21 · модель после марки",
        N22="N22 · объём и индекс",
        N23="N23 · уточнение названия",
    )
    best = totals["N23"]
    start = totals["N14"]
    hero = f"""<section><h2>Итог · N23</h2><p class="hero">F1 {start["f1"]:.2%} → {best["f1"]:.2%}　·　{100 * (best["f1"] - start["f1"]):+.2f} п.п.</p>
<p>Все версии на {best["n"]} запросах без запчастей из 2 493. Это сравнение после выбора правил. Часть примеров подсказала улучшения. Основная проверка N18 с интервалами приведена ниже.</p>
{table(totals, labels)}
<p>С N20 продолжаем от N18. Отклонённая N19 в итоговую систему не входит. Наибольший эффект дали правила Astra и проверка явно указанной марки. BERT не переобучали.</p>
<details><summary>Четыре точечные проверки на новых запросах</summary><article><table><tr><th>Правка</th><th>Лучше</th><th>Хуже</th><th>Запчасти</th><th>p95, мс</th></tr>"""
    for n in range(20, 24):
        r = read_json(D.parent / f"text2filter_n{n}" / "aggregate.json")
        c = r["counts"]["fresh"]
        hero += f"<tr><td>{labels['N' + str(n)]}</td><td>{c.get('wins', 0)}</td><td>{c.get('losses', 0)}</td><td>{c.get('parts', 0)}</td><td>{r['latency']['p95']:.2f}</td></tr>"
    hero += """</table></article><p>Учитываем только ранее не проверенные семейства. Сравнение с предыдущей принятой версией. N20 исключает неверную марку внутри названия модели. N21 использует словарь при совпадении марки. N22 исправляет захват цифры объёма (16) и лишний индекс модели (17). N23 уточняет название по следующему слову. Случаи сгруппированы вокруг нескольких моделей. Рост на новом трафике пока неизвестен.</p></details></section>"""
    s = s.replace("<!--cases-->", "").replace(
        "<main>", "<main>" + hero + "<!--cases-->", 1
    )
    (PREV / "Text2Filter_N17_N18_aggregates.html").write_text(s + "</main></html>")
    examples = "<details><summary>Посмотреть проверенные случаи</summary><article><table><tr><th>Текст</th><th>Эталон</th><th>N18</th><th>N19</th></tr>"
    for r in changes:
        vals = [r["query"]] + [
            describe(r[k]) for k in ("filters", "combined", "restricted")
        ]
        examples += (
            "<tr>" + "".join("<td>" + escape(safe(v)) + "</td>" for v in vals) + "</tr>"
        )
    s = s.replace("<!--audit-->", examples + "</table></article></details>")
    data = []
    for panel, rows, titles in [(0, two, LAST), (1, one, FIRST)]:
        for r in rows:
            if r["intent"] == "parts":
                continue
            ref = key(r["filters"])
            data.append(
                [
                    panel,
                    safe(r["query"]),
                    safe(describe(r["filters"])),
                    [
                        [t, safe(describe(r[k])), len(key(r[k]) ^ ref)]
                        for k, t in titles.items()
                    ],
                ]
            )
    for r in read(final / "examples.jsonl"):
        data.append(
            [
                2,
                safe(r["query"]),
                safe(describe(r["ref"])),
                [
                    [t, safe(describe(r[k])), len(key(r[k]) ^ key(r["ref"]))]
                    for k, t in labels.items()
                ],
            ]
        )
    body = """<section id="errors"><h2>Разбор ошибок</h2>
<select id="panel" aria-label="Панель"><option value="2">Итог · N23</option><option value="0">Общая панель N18</option><option value="1">Первый тест</option></select>
<select id="arm" aria-label="С чем сравнить"><option value="0">Относительно N14</option><option value="1">Относительно второй строки</option><option value="2">Относительно третьей строки</option><option value="3">Относительно четвёртой строки</option><option value="4"></option><option value="5"></option><option value="6"></option></select>
<select id="diff" aria-label="Изменения"><option value="better">Улучшения</option><option value="worse">Ухудшения</option><option value="miss">Все ошибки</option><option value="all">Все запросы</option></select><input id="q" placeholder="Поиск по запросу">
<p><button id="prev">Назад</button> <span id="counter"></span> <button id="next">Дальше</button></p><div id="card"></div>
<small>Сравниваем последнюю строку с выбранной. Число ошибок — сумма пропусков и лишних фильтров. Счётчик примеров без весов, поэтому он не показывает частоту в поиске.</small></section>"""
    js = """<a href="index.html">← Все эксперименты</a>　<a href="n16.html">Astra и Qwen →</a></main>
<script>const data=DATA,$=k=>document.getElementById(k);let rows=[],i=0;
function view(){let r=rows[i];$('prev').disabled=i===0;$('next').disabled=i+1>=rows.length;$('counter').textContent=r?(i+1)+' из '+rows.length:'Нет примеров';$('card').replaceChildren();if(!r)return;
function item(k,v){const p=document.createElement('p'),b=document.createElement('b');b.textContent=k;p.append(b,document.createElement('br'),v);$('card').append(p)}
item('Запрос',r[1]);item('Эталон Astra',r[2]);r[3].forEach(([k,v,e])=>item(k+' · ошибок '+e,v))}
function change(){i=0;let p=+$('panel').value;let arm=$('arm');if(+arm.value>=[4,3,7][p])arm.value='0';
let names=data.find(r=>r[0]===p)[3];Array.from(arm.options).forEach((opt,j)=>{opt.hidden=j>=names.length-1;opt.textContent=opt.hidden?'':'Сравнить с '+names[j][0]});
rows=data.filter(r=>{if(r[0]!==p)return false;let a=r[3][arm.value][2],b=r[3].at(-1)[2];return r[1].toLowerCase().includes($('q').value.trim().toLowerCase())&&({better:b<a,worse:b>a,miss:b>0,all:true})[$('diff').value]});view()}
$('prev').onclick=()=>{i--;view()};$('next').onclick=()=>{i++;view()};for(let k of ['panel','arm','diff','q'])$(k).oninput=change;change()</script></html>"""
    (demo / "n17.html").write_text(
        s.replace("<!--cases-->", body)
        + js.replace(
            "DATA", json.dumps(data, ensure_ascii=False).replace("<", r"\u003c")
        )
    )
    if "N17–N19 · Сравнение" in base:
        (demo / "index.html").write_text(
            base.replace("N17–N19 · Сравнение", "N17–N23 · Сравнение")
        )
    if 'href="n17.html"' not in base:
        (demo / "index.html").write_text(
            base.replace(
                "<main>",
                '<main><section><a href="n17.html"><b>N17–N23 · Сравнение версий и ошибки →</b></a></section>',
                1,
            )
        )


if __name__ == "__main__":
    os.umask(0o077)
    build()
