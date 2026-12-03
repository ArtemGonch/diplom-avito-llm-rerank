#!/usr/bin/env python3
"""Mine grounded candidate labels without opening development or test input."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import time

from text2filter import read_rows
from avito_text2filter import Catalog
from avito_text2filter.n5 import HIDDEN_TYPES, proposals_v5, teacher_result
from avito_text2filter.n6 import proposals_v6


_INSTRUCTIONS = """Размечай короткие поисковые запросы подержанного автомобиля.
Выбери применимые фильтры по номерам допустимых вариантов, включая однозначную
марку и модель. Если ищут запчасть, игрушку или ремонт, оставь список пустым.
Не применяй отрицание, несовместимую модель, альтернативу и догадки.
Отдельно отметь короткие дословные цитаты настоящих пожеланий, для которых в
исходных 14 фильтрах нет поля: ownership_condition (владение/владельцы),
vehicle_condition (ДТП, ржавчина, состояние), provenance (происхождение, правый
руль), equipment_feature (конкретное оснащение), transaction_condition (продажа,
документы, обмен), other (иное явное свойство). Стандартные поля цены, марки,
модели, года, поколения, комплектации, мощности, объёма двигателя, пробега,
трансмиссии, цвета, привода, типа двигателя и кузова сюда не входят.
Не помечай марку, модель или шум как скрытое условие. Включай отрицание в цитату.
Ответь только JSON-объектом с полями accept и hidden. Значение accept — массив
индексов выбранных вариантов, у которых фрагмент входит в запрос и описывает
сам автомобиль. Значение hidden — массив пар [дословная цитата, название типа].
Не добавляй недоступные номера из options или фразы за пределами query.
Пустые поля обязательны, если соответствующих условий нет."""


def build_prompt(tokenizer, catalog, record, propose=proposals_v5):
    query = record["query"]
    _, options = propose(catalog, query)
    body = json.dumps({"query": query, "options": [
        [n, r["attr_name"], r.get("value_name"), r.get("min"), r.get("max"), r["evidence"]]
        for n, r in enumerate(options)
    ]}, ensure_ascii=False)
    prompt = tokenizer.apply_chat_template(
        [{"role": "system", "content": _INSTRUCTIONS}, {"role": "user", "content": body}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )
    return prompt, options


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--qwen", required=True, type=Path)
    parser.add_argument("--limit", type=int, default=400)
    parser.add_argument("--linker", choices=("v5", "v6"), default="v5")
    parser.add_argument("--cache", default="qwen_discovery.jsonl")
    parser.add_argument("--batch-size", type=int, default=1, choices=range(1, 25))
    args = parser.parse_args()
    from mlx_lm import batch_generate, generate, load
    from mlx_lm.sample_utils import make_sampler

    revision = _INSTRUCTIONS if args.linker == "v5" else _INSTRUCTIONS + "\nv6"
    prompt_revision = sha256(revision.encode()).hexdigest()
    propose = proposals_v6 if args.linker == "v6" else proposals_v5
    model, tokenizer = load(str(args.qwen))
    sampler = make_sampler(temp=0)
    catalog = Catalog.from_zip(args.archive)
    infile = read_rows(args.run / "discovery_blind.jsonl")[:args.limit]
    output = args.run / args.cache
    saved = {row["id"]: row for row in read_rows(output)} if output.is_file() else {}
    pending = []
    for record in infile:
        cached = saved.get(record["id"])
        if cached:
            if (cached["query"] != record["query"] or cached["prompt_revision"] != prompt_revision
                    or cached["model_revision"] != args.qwen.name
                    or cached.get("generation_batch_size", 1) != args.batch_size):
                raise ValueError("Cache provenance mismatch")
        else:
            pending.append(record)
    with output.open("a", encoding="utf-8") as stream:
        for i in range(0, len(pending), args.batch_size):
            rows = pending[i:i + args.batch_size]
            prompts, options = zip(*(build_prompt(tokenizer, catalog, r, propose) for r in rows), strict=True)
            clock = time.perf_counter()
            if args.batch_size == 1:
                answers = [generate(model, tokenizer, prompt=prompts[0], max_tokens=96, sampler=sampler)]
            else:
                tokens = [tokenizer.encode(prompt, add_special_tokens=tokenizer.bos_token is None
                                           or not prompt.startswith(tokenizer.bos_token)) for prompt in prompts]
                answers = batch_generate(model, tokenizer, tokens, max_tokens=96, sampler=sampler,
                                         completion_batch_size=args.batch_size,
                                         prefill_batch_size=args.batch_size).texts
            duration = (time.perf_counter() - clock) / len(rows)
            for record, candidates, answer in zip(rows, options, answers, strict=True):
                raw = answer.strip()
                query = record["query"]
                try:
                    if raw.startswith("```json") and raw.endswith("```"):
                        raw = raw[7:-3].strip()
                    parsed = teacher_result(json.loads(raw), query, candidates)
                    result = {"status": "qwen_candidate", **parsed}
                except (ValueError, KeyError, TypeError):
                    result = {"status": "invalid_response", "filters": [], "unresolved": []}
                entry = {**record, **result, "options": candidates, "raw_response": raw,
                         "time_s": duration, "prompt_revision": prompt_revision,
                         "model_revision": args.qwen.name, "generation_batch_size": args.batch_size}
                stream.write(json.dumps(entry, ensure_ascii=False, allow_nan=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
            print(f"{len(infile) - len(pending) + min(i+len(rows), len(pending))}/{len(infile)} discovery rows",
                  flush=True)


if __name__ == "__main__":
    main()
