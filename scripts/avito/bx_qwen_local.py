#!/usr/bin/env python3
"""Generate teacher and probe decisions locally for the frozen BX shortlists."""

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from avito_bx_rerank import parse_permutation, profile_facts, stable_key


FACT_NAMES = dict(brand="марка", model="модель", gearbox="КПП",
                  price="цена в рублях", year="год", mileage="пробег в км")
TEMPLATE_ORDER = ("brand", "model", "price", "year", "mileage", "gearbox")


def write_json(path, value):
    path = Path(path)
    temp = path.with_suffix(".tmp")
    with temp.open("w", encoding="utf-8") as handle:
        os.chmod(temp, 0o600)
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")
    temp.replace(path)


def profiles(s):
    menu = profile_facts(s["events"] or [])
    priority = sorted(range(len(menu)), key=lambda i: TEMPLATE_ORDER.index(menu[i]["field"]))
    return menu, priority[:3]


def fact_lines(menu, indexes):
    lines = []
    for i in indexes:
        fact = menu[i]
        value = fact["value"]
        value = "–".join(map(str, value)) if isinstance(value, list) else str(value)
        lines.append(f'{FACT_NAMES[fact["field"]]}: {value}, подтверждений: {fact["support"]}')
    return lines


def candidate_text(candidate):
    values = []
    for key, label in FACT_NAMES.items():
        value = candidate[key]
        if value is not None:
            value = " ".join(str(value).split())[:36]
            values.append(f"{label}={value}")
    return "; ".join(values) or "атрибуты не указаны"


def rank_request(row, facts):
    positions = sorted(
        range(len(row["candidates"])), key=lambda i: stable_key(f'{row["serp_x"]}:{i}', "prompt")
    )
    candidates = [candidate_text(row["candidates"][i]) for i in positions]
    card_list = "\n".join(f"{i}. {item}" for i, item in enumerate(candidates, 1))
    profile = "\n".join(facts) or "не предоставлены"
    order_example = json.dumps({"order": list(range(1, len(positions) + 1))}, separators=(",", ":"))
    return (f"Ранжируй варианты подержанного автомобиля по вероятной релевантности покупателю. "
            f"Профиль из прошлых интересов: {profile}.\nВарианты:\n{card_list}\n"
            f"От лучшего к худшему. Используй все номера ровно один раз. "
            f"Формат ответа JSON как в примере: {order_example}. Без пояснений."), positions


def select_request(menu):
    facts = fact_lines(menu, list(range(len(menu))))
    text = "\n".join(f"{i}. {fact}" for i, fact in enumerate(facts, 1))
    return ("Выбери от одного до трёх фактов истории, которые вместе лучше всего описывают "
            "устойчивые предпочтения покупателя подержанного авто. "
            "Предпочти подтверждённые разными объявлениями, избегай дублирования. "
            f"Используй лишь предоставленные номера.\n{text}\n"
            'Ответ только JSON, например {"facts":[1]}. Без пояснений.')


def parse_facts(response, size):
    try:
        raw = json.loads(response)
    except (ValueError, TypeError):
        return None
    if not isinstance(raw, dict) or set(raw) != {"facts"}:
        return None
    values = raw["facts"]
    if (not isinstance(values, list) or not 1 <= len(values) <= min(3, size)
            or any(type(i) is not int or not 1 <= i <= size for i in values)
            or len(set(values)) != len(values)):
        return None
    return [i - 1 for i in values]


def point_request(item):
    return ("Оцени пригодность для общего поиска подержанного автомобиля, шкала 0–4. "
            "4 — наиболее подходящее, 0 — не подходит. Используй только указанные сведения. "
            f"Объявление: {candidate_text(item)}. Ответь одной цифрой.")


def open_mlx(weights, batch_size):
    from mlx_lm import batch_generate, load
    from mlx_lm.sample_utils import make_sampler

    model, tokenizer = load(str(weights))
    sampler = make_sampler(temp=0)

    def invoke(requests, max_tokens):
        values = []
        for start in range(0, len(requests), batch_size):
            token_batches = [
                tokenizer.apply_chat_template(
                    [{"role": "user", "content": prompt}], tokenize=True, add_generation_prompt=True,
                    enable_thinking=False,
                )
                for prompt in requests[start:start + batch_size]
            ]
            response = batch_generate(model, tokenizer, token_batches, max_tokens=max_tokens, sampler=sampler,
                                      completion_batch_size=batch_size, prefill_batch_size=min(batch_size, 8))
            values.extend(text.strip() for text in response.texts)
        return values

    return invoke


def score_many(rows, ask, teacher=False):
    results = [{"serp_x": row["serp_x"]} for row in rows]
    mode_stats = {}

    def record(name, count, started):
        mode_stats[name] = {"calls": count, "seconds": time.monotonic() - started}

    selections = [profiles(row) for row in rows]
    picks = [None] * len(rows)
    if not teacher:
        positions = [i for i, (menu, _) in enumerate(selections) if menu]
        started = time.monotonic()
        selected = ask([select_request(selections[i][0]) for i in positions], 28)
        for i, raw in zip(positions, selected, strict=True):
            picks[i] = parse_facts(raw, len(selections[i][0]))
        record("select", len(positions), started)
    modes = ("teacher",) if teacher else ("listwise_plain", "listwise_template", "listwise_llm")
    for mode in modes:
        jobs, indexing = [], []
        for i, row in enumerate(rows):
            menu, template = selections[i]
            indexes = picks[i] if mode == "listwise_llm" else template
            if len(row["candidates"]) < 2 or (mode == "listwise_llm" and not indexes):
                continue
            if mode == "listwise_template" and not template:
                continue
            prompt, positions = rank_request(row, fact_lines(menu, indexes) if mode != "listwise_plain" else [])
            jobs.append(prompt)
            indexing.append((i, positions))
        started = time.monotonic()
        for (i, positions), text in zip(indexing, ask(jobs, 38), strict=True):
            order = parse_permutation(text, len(positions))
            results[i][mode] = [positions[j] for j in order] if order is not None else None
        record(mode, len(jobs), started)
    if not teacher:
        index = [(i, len(row["candidates"])) for i, row in enumerate(rows) if len(row["candidates"]) >= 2]
        started = time.monotonic()
        texts = iter(ask([point_request(c) for i, _ in index for c in rows[i]["candidates"]], 8))
        for i, count in index:
            values = [next(texts) for _ in range(count)]
            results[i]["pointwise"] = [int(x) for x in values] if all(x in "01234" and len(x) == 1 for x in values) else None
        record("pointwise", sum(count for _, count in index), started)
        for result, (menu, template), chosen in zip(results, selections, picks, strict=True):
            result["template_facts"] = [menu[i] for i in template]
            result["llm_facts"] = [menu[i] for i in chosen] if chosen else []
    return results, mode_stats


def sample_groups(work, mode, n):
    import duckdb

    db = duckdb.connect(config={"threads": 2})
    def records(sql, params=None):
        cursor = db.execute(sql, params or [])
        fields = [column[0] for column in cursor.description]
        return [dict(zip(fields, row, strict=True)) for row in cursor.fetchall()]

    train = work / "train-groups.parquet"
    if mode in {"bench", "teacher"}:
        result = records("""
            SELECT serp_x, candidates, events FROM read_parquet(?)
            WHERE search_at < TIMESTAMP '2026-10-22' AND len(candidates) >= 2
            ORDER BY sha256('bx-notext-dec02-v1:teacher:' || serp_x) LIMIT ?
        """, [str(train), n])
        return result, None
    if n <= 0 or n % 2:
        raise ValueError("Pilot size must be an even positive number")
    test = work / "test-groups.parquet"
    ranked = work / "test-ranked.parquet"
    db.from_parquet(str(test)).create_view("test")
    db.from_parquet(str(ranked)).create_view("ranked")
    db.execute("""
        CREATE TEMP TABLE strata AS SELECT serp_x, count(DISTINCT target_contact_s_d7)
            FILTER (WHERE isfinite(target_contact_s_d7)) > 1 AS suitable
        FROM ranked GROUP BY serp_x
    """)
    result = records("""
        SELECT s.serp_x, s.suitable, count(*) OVER (PARTITION BY s.suitable) AS population,
               row_number() OVER (PARTITION BY s.suitable ORDER BY sha256('bx-notext-dec02-v1:pilot:' || s.serp_x)) AS rank
        FROM strata s QUALIFY rank <= ?
    """, [n // 2])
    chosen = sorted({row["serp_x"] for row in result})
    inputs = records("""
        SELECT t.serp_x, t.candidates, t.events FROM test t WHERE t.serp_x IN (SELECT unnest(?::VARCHAR[]))
        ORDER BY sha256('bx-notext-dec02-v1:pilot-run:' || t.serp_x)
    """, [chosen])
    if len(inputs) != n or len(result) != n:
        raise ValueError("Pilot strata are incomplete")
    return inputs, result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--n", type=int, required=True)
    parser.add_argument("mode", choices=("bench", "teacher", "pilot"))
    args = parser.parse_args()
    rows, strata = sample_groups(args.work, args.mode, args.n)
    if strata is not None:
        write_json(args.work / "pilot-selection.json", strata)
    target = args.work / f"{args.mode}.json"
    started = time.monotonic()
    weights = str(args.weights.resolve())
    cached = json.loads(target.read_text()) if target.exists() else {}
    if cached and (cached["n"] != args.n or cached["weights"] != weights
                   or cached.get("protocol") != "bx-notext-dec02-v1"):
        raise ValueError("Existing cache differs in model, cohort size or protocol")
    payload = cached or {"n": args.n, "weights": weights, "protocol": "bx-notext-dec02-v1",
                         "results": [], "stats": {}, "seconds": 0.}
    existing = {row["serp_x"] for row in payload["results"]}
    left = [row for row in rows if row["serp_x"] not in existing]
    if not left:
        print("Already complete", flush=True)
        return
    ask = open_mlx(args.weights, args.batch_size)
    offset = payload["seconds"]
    for start in range(0, len(left), 32):
        block = left[start:start + 32]
        decisions, stats = score_many(block, ask, args.mode == "teacher")
        if args.mode == "bench":
            _, more = score_many(block, ask, True)
            stats.update(more)
        payload["results"].extend(decisions)
        for mode, value in stats.items():
            total = payload["stats"].setdefault(mode, {"calls": 0, "seconds": 0.})
            total["calls"] += value["calls"]
            total["seconds"] += value["seconds"]
        payload["seconds"] = offset + time.monotonic() - started
        write_json(target, payload)
        print(f'{args.mode}: {len(payload["results"])}/{args.n}, {payload["seconds"]:.1f}s', flush=True)


if __name__ == "__main__":
    main()
