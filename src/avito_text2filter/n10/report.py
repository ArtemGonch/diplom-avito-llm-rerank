"""Private offline report. Row-level content never goes to the public snapshot."""

import json
import re
import shutil
from functools import lru_cache
from pathlib import Path

from n10_qwen import mask_phone
from run_text2filter_n7 import ROOT, catalog_values
from text2filter import read_rows
from text2filter_error_report import redact


def safe(s):
    return re.sub(r"(?<!\d)\d{9,}(?!\d)", "[скрыто]", mask_phone(redact(s)))


@lru_cache(maxsize=1)
def titles():
    archive = ROOT / "data/text2filter/text_queries_filters.zip"
    return {(r["attribute_id"], r["value_id"]): r["value_name"] for r in catalog_values(archive)}


def display(v):
    if v.get("value_name"):
        val = v["value_name"]
    elif "type" in v:
        val = v["value"]
    elif v.get("value_id"):
        val = titles().get((str(v["attr_id"]), str(v["value_id"])), v["evidence"])
    else:
        a, b = v.get("min"), v.get("max")
        left = "≥" if v.get("min_inclusive", True) else ">"
        right = "≤" if v.get("max_inclusive", True) else "<"
        val = a if a == b else " и ".join(f"{op} {n}" for op, n in [(left, a), (right, b)] if n is not None)
    return [str(v.get("attr_id", v.get("type"))), safe(str(val)), safe(v["evidence"])]


def example(r, out, cohort, values):
    row = {
        "query": safe(r["query"]),
        "masked": mask_phone(redact(r["query"])) != r["query"],
        "group": cohort(r),
        "intent": r["intent"],
        "hidden": [safe(u["evidence"]) for u in r["unresolved"]],
        "answers": {},
    }
    for k, v in dict(out, gold=r).items():
        target = values(r)
        actual = values(v)
        row["answers"][k] = {
            "filters": list(map(display, v["filters"])),
            "extra": list(map(display, v["extra"])),
            "missed": bool(target - actual),
            "wrong": bool(actual - target),
            "missing_fields": [display(f) for f in r["filters"] if values({"filters": [f]}) - actual],
            "wrong_fields": [display(f) for f in v["filters"] if values({"filters": [f]}) - target],
            "reason": safe(v.get("reason", "")) if isinstance(v.get("reason", ""), str) else "",
            "wrong_extra": values(v, "extra") != values(r, "extra"),
            "status": v.get("status", "ok"),
        }
    return row


def build(run, result, out, cohort, values):
    folder = run / "demo"
    folder.mkdir(exist_ok=True, mode=0o700)
    previous = run.parents[2] / "nir_2026-12-10/demo"
    if previous.is_dir() and not (folder / "previous").exists():
        shutil.copytree(previous, folder / "previous")
        back = folder / "previous/astra-errors.html"
        back.write_text(back.read_text().replace('href="/#n7-astra"', 'href="index.html#n7-astra"'))
    data = {
        s: [example(r, out[r["query"]], cohort, values) for r in read_rows(run / f"{s}_labels.jsonl")]
        for s in ("audit", "test")
    }
    rules = read_rows(run / "accepted.jsonl")
    hits = json.loads((run / "rules_stats.json").read_text())["hits"]
    data["rules"] = [
        [r["kind"], safe(r["text"]), r["attr_id"], safe(r["value"]), r["support"], hits.get(str(i), 0)]
        for i, r in enumerate(rules)
    ]
    data["result"] = result
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False).replace("<", r"\u003c")
    template = Path(__file__).with_name("report.html").read_text()
    if not (folder / "previous").exists():
        template = re.sub(r'<a href="previous/.*?</a>', "", template)
    html = template.replace("/*PAYLOAD*/", payload)
    (folder / "index.html").write_text(html)
    if (folder / "previous").is_dir():
        pages = {
            name: (folder / "previous" / name).read_text()
            for name in ("profiles.html", "astra-errors.html", "index.html")
        }
        bundle = json.dumps(pages, ensure_ascii=False).replace("<", r"\u003c")
        html = html.removesuffix("</html>\n") + (
            """<script>
        const pages="""
            + bundle
            + """;
        const urls = {};
        for(const name of ['profiles.html','astra-errors.html','index.html']){
          let source=pages[name];
          if(name==='astra-errors.html')source=source.replace('href="index.html#n7-astra"','href="#" onclick="history.back();return false"');
          if(name==='index.html') for(const [file,url] of Object.entries(urls)){
            source=source.replaceAll('href="'+file,'href="'+url);
          }
          urls[name]=URL.createObjectURL(new Blob([source],{type:'text/html;charset=utf-8'}));
        }
        for(const a of document.querySelectorAll('a[href^="previous/"]')){
          const [name,anchor]=a.getAttribute('href').slice(9).split('#');
          a.href=urls[name]+(anchor?'#'+anchor:'');a.target='_blank';a.rel='noopener';
        }
        </script></html>"""
        )
    (run / "Text2Filter_N10_2026-12-16.html").write_text(html)
