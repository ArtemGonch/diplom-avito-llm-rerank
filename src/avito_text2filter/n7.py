"""Conservative intent screening and independent sampling for Text2Filter."""

from collections import Counter, defaultdict
from datetime import datetime, timezone
from hashlib import sha256
import random
import re

from .study import family_key


SEED = 261209
INTENTS = ("parts", "car", "mixed", "other", "unclear")
TRANSLITERATION = dict(zip(
    "абвгдежзийклмнопрстуфхцчшщъыьэюя",
    ("a", "b", "v", "g", "d", "e", "zh", "z", "i", "y", "k", "l", "m", "n",
     "o", "p", "r", "s", "t", "u", "f", "kh", "ts", "ch", "sh", "shch",
     "", "y", "", "e", "yu", "ya"), strict=True,
))
PART = (r"запчаст\w*|колодк\w*|суппорт\w*|амортизатор\w*|бампер\w*|"
        r"фар[ауы]|двигател\w*|мотор\w*|кпп|коробк\w* передач|"
        r"зеркал\w*|магнитол\w*|ступиц\w*|генератор\w*|"
        r"картридж\w*|лобовое стекло|глушител\w*|автошин\w*|"
        r"комплект колес|стойк\w* стабилизатора|капот\w*|крыл\w* передн\w*")
INITIAL_PART = re.compile(rf"^(?:(?:куплю|купить|продам|новые|новый|задние|передние|тормозные)\s+)*(?:{PART})\b")
OTHER = re.compile(r"^(?:(?:купить|бу)\s+)?(?:снегоход\w*|квадроцикл\w*|"
                   r"мотоблок\w*|лодк\w*|мотоцикл\w*|шиномонтаж|"
                   r"автосервис|эвакуатор\w*|ремонт\b)")
WHOLE = re.compile(r"\b(?:целиком|целая машина|целую машину|целое авто)\b")


def classify_intent(query):
    normalized = family_key(query).replace("ё", "е")
    part = INITIAL_PART.search(normalized)
    if WHOLE.search(normalized) and part:
        return "mixed", "явно названы автомобиль целиком и деталь"
    if WHOLE.search(normalized):
        return "car", "явно ищут автомобиль целиком"
    if re.search(r"\b(?:на запчасти|под разбор|разборка)\b", normalized):
        return "unclear", "формулировка допускает автомобиль целиком или детали"
    if part and not re.search(r"\b(?:или|вместе с авто|с автомобилем|не нужен)\b", normalized):
        return "parts", f"предмет запроса — {part.group()}"
    if OTHER.search(normalized):
        return "other", "названа услуга или транспорт другого типа"
    if re.search(r"\b(?:авто|автомобил\w*|машин\w*|двигателем)\b", normalized):
        return "car", "явно указан автомобиль или его свойство"
    return "unclear", "правило не устанавливает намерение уверенно"


def near_key(query):
    canonical = "".join(TRANSLITERATION.get(c, c) for c in family_key(query))
    return re.sub(r"[\W_]+", "", canonical)


def sample_split(counts, excluded, *, test_size=320, dev_size=80, seed=SEED, family=None, study_name="n7", test_first=False):
    """Sample transliteration groups; select the observed text within each group by frequency."""
    family = family or near_key
    excluded_near = {family(query) for query in excluded}
    variants = defaultdict(Counter)
    for query, n in counts.items():
        key = family(query)
        if key:
            variants[key][query] += n
    frequencies = {key: values.total() for key, values in variants.items()}
    ranked = sorted(variants, key=lambda group: (-frequencies[group], group))
    bins = {
        "head": ranked[:400], "torso": ranked[400:4000],
        "repeat_tail": [key for key in ranked[4000:] if frequencies[key] > 1],
        "singleton": [key for key in ranked[4000:] if frequencies[key] == 1],
    }
    pool = {name: [key for key in keys if key not in excluded_near] for name, keys in bins.items()}
    if sum(map(len, pool.values())) < test_size + dev_size:
        raise ValueError("Insufficient independent families")
    rng = random.Random(seed)
    quotas = {name: {"test": 0, "dev": 0} for name in pool}
    allocation = ((dev_size, "dev"), (test_size, "test"))
    for size, split in (reversed(allocation) if test_first else allocation):
        for _ in range(size):
            eligible = [name for name, keys in pool.items() if sum(quotas[name].values()) < len(keys)]
            name = min(eligible, key=lambda name: quotas[name][split])
            quotas[name][split] += 1
    entries = []
    design = {}
    for name, keys in pool.items():
        quota = quotas[name]
        picked = rng.sample(keys, sum(quota.values()))
        design[name] = {"families": len(keys), "events": sum(frequencies[key] for key in keys), **quota}
        for split, selection in (("dev", picked[:quota["dev"]]), ("test", picked[quota["dev"]:])):
            for key in selection:
                texts, weights = zip(*sorted(variants[key].items()), strict=True)
                query = rng.choices(texts, weights=weights, k=1)[0]
                entries.append({
                    "id": sha256(f"usedcars-{study_name}\0{key}".encode()).hexdigest()[:24],
                    "split": split, "query": query, "near": key, "family_key": family_key(query),
                    "query_sha256": sha256(query.encode()).hexdigest(),
                    "study": {"stratum": name, "probability": len(selection) / len(keys),
                              "family_count": frequencies[key]},
                })
    rng.shuffle(entries)
    return entries, design


def collision_safe_card(value_id, name, make, model, aliases):
    values = tuple(dict.fromkeys(value for value in (make, model, name, *aliases) if value))
    return {"value_id": str(value_id), "name": name, "make": make, "model": model,
            "text": " ".join(values)}


def iso(value):
    if not value:
        return None
    date = datetime.fromisoformat(str(value))
    return date.replace(tzinfo=timezone.utc) if date.tzinfo is None else date.astimezone(timezone.utc)


def choose_item_versions(rows, cutoff):
    cutoff = iso(cutoff)
    latest = {}
    for row in rows:
        effective, available = iso(row.get("actual_date")), iso(row.get("load_date"))
        if effective is None or available is None or max(effective, available) >= cutoff:
            continue
        key = (row["item_id"], row.get("field"))
        stamp = effective, available
        previous = latest.get(key)
        if previous is None or stamp > previous[0]:
            latest[key] = stamp, row
        elif stamp == previous[0] and row.get("value") != previous[1].get("value"):
            latest[key] = stamp, {"ambiguous": True}
    return {(key[0] if key[1] is None else key): row for key, (_, row) in latest.items()
            if not row.get("ambiguous")}
