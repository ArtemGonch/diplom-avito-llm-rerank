"""Private, static control vs challenger inspection, public aggregate snapshot."""

import json
import os
from run_text2filter_n11 import RUN, write_json
from run_text2filter_n10 import read_json, read, filter_key
from avito_text2filter.n10.report import safe, display

NAMES = {
    "110000": "Марка",
    "110001": "Модель",
    "110003": "Кузов",
    "110005": "Поколение",
    "110006": "Топливо",
    "110007": "Привод",
    "110008": "Коробка",
    "110010": "Комплектация",
    "110011": "Мощность",
    "110012": "Объём",
    "633": "Цвет",
    "2687": "Пробег",
    "price": "Цена",
    "164669": "Год",
}


def describe(fs):
    items = []
    for f in fs:
        a, value, e = display(f)
        items.append(f"{NAMES.get(a, a)} · {value} («{e}»)")
    return " / ".join(items) or "—"


def build():
    metrics = read_json(RUN / "metrics.json")
    alt = read_json(RUN / "secondary_metrics.json")
    timing = read_json(RUN / "single_thread.json")
    versions = {
        v: read_json(RUN / v / "cuda.json")
        for v in ("v1", "v2", "v3", "v4", "v5", "v6")
    }
    table = metrics["metrics"]["clean"]["families"]
    stats = [table["current"], alt["candidate"], table["new"]]
    cards = []
    pred = {r["query"]: r for r in read(RUN / "predictions.jsonl")}
    for r in read(RUN / "test_labels.jsonl"):
        if r["intent"] == "parts":
            continue
        p = pred[r["query"]]
        fields = [
            r["filters"],
            p["current"],
            p["filters"] if p["current"] else [],
            p["filters"],
        ]
        g, a, b, c = [set(map(filter_key, v)) for v in fields]
        cards.append(
            [
                safe(r["query"]),
                *[describe(v) for v in fields],
                *[len(k ^ g) for k in (a, b, c)],
            ]
        )
    rows = ""
    for title, v, t in zip(
        [
            "Исходный BERT с правками",
            "N11 · только непустые ответы BERT",
            "N11 · все запросы",
        ],
        stats,
        ["base", "locked", "new"],
    ):
        rows += (
            "<tr><td>"
            + title
            + "</td>"
            + "".join(
                f"<td>{v[k]:.2%}</td>"
                for k in ("precision", "recall", "f1", "exact", "false_apply")
            )
            + f"<td>{timing[t]['p95']:.2f}</td></tr>"
        )
    payload = json.dumps(cards, ensure_ascii=False).replace("<", r"\u003c")
    template = """<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Text2Filter N11 · Проверка улучшений</title>
<style>body{margin:0;background:#f2f5ef;color:#14352c;font:16px/1.5 system-ui}main,header div{max-width:1100px;margin:auto;padding:20px}header{color:white;background:#10372e}h1{font-size:clamp(28px,4vw,48px);letter-spacing:-.04em;margin:8px 0}section{padding:20px;background:white;border-radius:16px;margin-bottom:16px}article{overflow-x:auto}table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums;font-size:14px}td,th{padding:10px;text-align:right;white-space:nowrap;border-bottom:1px solid #dee5dc}td:first-child,th:first-child{text-align:left}tr:nth-child(3){background:#def6e8;font-weight:600}h2{font-size:22px;margin-top:0}select,input,button{padding:9px;font:inherit;border:1px solid #c8d6ca;border-radius:8px;max-width:100%;margin:3px}button{background:#195e46;color:white;cursor:pointer}button:disabled{opacity:.35}p{color:#485e54}#example{overflow-wrap:anywhere}#example div{border-top:1px solid #dae5de;padding:12px 0}small{font-size:14px}</style>
<header><div>AVITO AUTO　/　16 ДЕКАБРЯ 2026<h1>Как изменился разбор запросов</h1>Text2Filter N11 · 1 200 новых семейств · 90 запросов о запчастях исключены</div></header>
<main><section><h2>Закрытый тест · 1 110 семейств</h2><article><table><tr><th>Вариант</th><th>Точность</th><th>Полнота</th><th>F1</th><th>Полный разбор</th><th>Ложные ответы</th><th>p95, мс</th></tr>ROWS</table></article>
<p>Осторожный вариант дополняет и проверяет только непустые ответы BERT. Полный вариант восстанавливает больше фильтров, но верхняя оценка прироста ложных ответов составляет 2,17 п.п. при допуске 1 п.п.</p>
<details><summary>Как проверяли</summary><p>Веса по семействам. Ложные ответы считаются на 385 запросах с пустым эталоном. Эталон Astra, из 240 повторных разметок наборы совпали в 227. Для интервалов 95% использованы 5 000 парных повторов внутри частотных групп, для 97,5% — 10 000. Более осторожный вариант зафиксирован после проверки риска и до расчёта тестовых метрик. Его 97,5% интервал роста полноты от 3,98 до 6,67 п.п.</p><p>По 6 000 замеров на CPU в один поток. На четырёх потоках при высокой нагрузке p95 полной модели достиг 58,12 мс. Это локальные замеры, а не время ответа сервиса.</p></details></section>
<section><h2>Примеры из теста</h2><select id="mode" aria-label="Вариант"><option value="2">Осторожный вариант</option><option value="3">Полный вариант</option></select>
<select id="type" aria-label="Изменение"><option value="better">Исправления</option><option value="worse">Ухудшения</option><option value="error">Оставшиеся ошибки</option><option value="all">Все запросы</option></select>
<input id="search" placeholder="Поиск по запросу"><p><button id="back">Назад</button> <span id="counter"></span> <button id="next">Дальше</button></p><div id="example"></div>
<small>Исправления и ухудшения определены по числу пропущенных и лишних фильтров относительно Astra.</small></section></main>
<script>const all=PAYLOAD,$=id=>document.getElementById(id);let pos=0,rows=[];
function render(){const r=rows[pos];$('example').replaceChildren();$('back').disabled=pos===0;$('next').disabled=pos+1>=rows.length;$('counter').textContent=r?(pos+1)+' из '+rows.length:'Нет примеров';if(!r)return;
const h=document.createElement('h3');h.textContent=r[0];$('example').append(h);['Эталон Astra','Исходный BERT','Осторожный вариант','Полный вариант'].forEach((label,i)=>{const a=document.createElement('div'),b=document.createElement('b');b.textContent=label;a.append(b,document.createElement('br'),r[i+1]);$('example').append(a)})}
function change(){pos=0;rows=all.filter(r=>{let e=r[4+Number($('mode').value)];return r[0].toLowerCase().includes($('search').value.toLowerCase())&&({better:e<r[5],worse:e>r[5],error:e>0,all:true})[$('type').value]});render()}
$('next').onclick=()=>{pos++;render()};$('back').onclick=()=>{pos--;render()};for(const k of ['mode','type','search'])$(k).oninput=change;change()</script></html>"""
    folder = RUN / "demo"
    folder.mkdir(exist_ok=True, mode=0o700)
    (folder / "index.html").write_text(
        template.replace("ROWS", rows).replace("PAYLOAD", payload)
    )
    write_json(
        RUN / "aggregate.json",
        dict(
            primary=metrics,
            secondary=alt,
            one_thread=timing,
            training={
                k: {
                    field: v[field]
                    for field in (
                        "device",
                        "elapsed",
                        "memory_bytes",
                        "shape",
                        "training",
                    )
                }
                for k, v in versions.items()
            },
        ),
    )


if __name__ == "__main__":
    os.umask(0o077)
    build()
