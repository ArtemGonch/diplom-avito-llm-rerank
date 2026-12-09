"""Offline catalog and listing retrieval for Text2Filter."""

from collections import Counter, defaultdict
from dataclasses import dataclass
import math
import re
from time import perf_counter

from .n7 import choose_item_versions, collision_safe_card, iso
from .study import family_key


GEN = "110005"
IDENTITY = {"110000": "brand", "110001": "model", GEN: "generation"}
CUTOFF = "2026-10-19"
CODE = re.compile(r"\b[a-z]{1,3}\d{1,3}[a-z]?\b", re.I)
CUE = re.compile(r"\b(?:поколен\w*|рестайлинг\w*|[ivx]{1,5}|mk\s*[1-9]|[a-z]{1,3}\d{1,3}[a-z]?)\b", re.I)


def words(text):
    return re.findall(r"[^\W_]+", family_key(text))


def sparse_tokens(text, char):
    tokens = words(text)
    if char:
        tokens += ["#" + word[i:i+3] for word in tokens if len(word) > 3 for i in range(len(word)-2)]
    return tokens


class BM25:
    def __init__(self, documents, *, char=False):
        self.documents = documents
        self.char = char
        self.postings = defaultdict(list)
        tokens = [Counter(sparse_tokens(row["text"], char)) for row in documents]
        lengths = [x.total() for x in tokens]
        mean_length = sum(lengths) / max(len(lengths), 1)
        for i, counts in enumerate(tokens):
            normalizer = 1.2 * (0.25 + .75 * lengths[i] / mean_length)
            for word, count in counts.items():
                self.postings[word].append((i, (count * 2.2)/(count + normalizer)))

    def search(self, query, k, allowed=None):
        scores = Counter()
        for word in set(sparse_tokens(query, self.char)):
            group = self.postings.get(word, ())
            idf = math.log1p((len(self.documents) - len(group) + .5)/(len(group) + .5))
            for doc, score in group:
                if allowed is None or doc in allowed:
                    scores[doc] += idf * score
        return sorted(scores, key=lambda doc: (-scores[doc], doc))[:k]


def generation_cards(values, snapshots, cutoff=CUTOFF):
    import duckdb

    keys = {(r["attribute_id"], r["value_id"]): r["value_name"] for r in values}
    sql = """select distinct attr_brand_id, attr_model_id, attr_generation_id
             from read_parquet(?) where attributes_from < ?::timestamp
             and attributes_to >= ?::timestamp and attr_generation_id is not null
             and attr_brand_id is not null and attr_model_id is not null"""
    with duckdb.connect() as database:
        triples = database.execute(sql, [str(snapshots), cutoff, cutoff]).fetchall()
    parents = defaultdict(set)
    for make_id, model_id, generation in triples:
        make = keys.get(("110000", str(make_id)))
        model = keys.get(("110001", str(model_id)))
        if make and model and (GEN, str(generation)) in keys:
            parents[str(generation)].add((make, model))
    cards = []
    for (attr, value), name in sorted(keys.items()):
        if attr != GEN:
            continue
        observed = sorted(parents[value])
        for make, model in observed or [("", "")]:
            card = collision_safe_card(value, name, make, model, ())
            card["source"] = "catalog+observed_bx_effective" if observed else "catalog"
            card["codes"] = CODE.findall(name.casefold())
            cards.append(card)
    return cards


def listing_documents(text_rows, attr_rows, *, cutoff=CUTOFF, effective_only=False, values):
    """Use known title availability, plus attributes effective at cutoff.

    The export lacks the attribute publication time. It cannot certify a
    strictly available joint text/attribute document even for dated titles.
    """
    if not effective_only:
        versions = choose_item_versions(text_rows, cutoff)
        return [], {"known_title_or_description_fields": len(versions), "joint_available": 0}
    endpoint = iso(cutoff)
    valid = defaultdict(list)
    for row in attr_rows:
        start, stop = iso(row.get("attrs_from_ts")), iso(row.get("attrs_to_ts"))
        if row.get("category_id") in (43, "43") and start and stop and start < endpoint <= stop:
            valid[row["item_id"]].append(row)
    text = defaultdict(dict)
    for row in sorted(text_rows, key=lambda row: (iso(row["actual_date"]), str(row.get("load_date")))):
        if (row["field"] in ("title", "description") and iso(row["actual_date"]) < endpoint
                and (not row.get("load_date") or iso(row["load_date"]) < endpoint)):
            previous = text[row["item_id"]].get(row["field"])
            if previous and previous["actual_date"] == row["actual_date"] and previous["value"] != row["value"]:
                text[row["item_id"]][row["field"]] = {**row, "value": ""}
            else:
                text[row["item_id"]][row["field"]] = row
    documents = []
    for item, rows in valid.items():
        if len(rows) != 1:
            continue
        text_fields = text.get(item, {})
        title = text_fields.get("title", {}).get("value", "") or ""
        description = text_fields.get("description", {}).get("value", "") or ""
        attrs = {key: values[(key, str(rows[0][field]))] for key, field in IDENTITY.items()
                 if (key, str(rows[0][field])) in values}
        if (title or description) and attrs:
            documents.append({"id": str(item), "text": f"{title} {description}"[:4000],
                              "title": title, "description": description[:320],
                              "attrs": {key: {"name": name, "id": str(rows[0][IDENTITY[key]])}
                                        for key, name in attrs.items()}})
    return documents, {"effective_docs": len(documents), "with_valid_attributes": len(valid)}


def unit_vectors(model_path, text, prefix, *, batch_size=64):
    import numpy as np
    import torch
    from transformers import AutoModel, AutoTokenizer

    torch.set_num_threads(5)
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = AutoModel.from_pretrained(model_path, local_files_only=True).to(device).eval()
    result = []
    with torch.inference_mode():
        for start in range(0, len(text), batch_size):
            inputs = tokenizer([prefix + part for part in text[start:start+batch_size]],
                               padding=True, truncation=True, max_length=96, return_tensors="pt").to(device)
            encoded = model(**inputs).last_hidden_state
            mask = inputs["attention_mask"].unsqueeze(-1)
            pooled = (encoded * mask).sum(dim=1) / mask.sum(dim=1)
            result.append(torch.nn.functional.normalize(pooled, dim=1).cpu().numpy())
    return np.concatenate(result)


def rrf(a, b, k=10):
    scores = Counter()
    for ranking in (a, b):
        for rank, doc in enumerate(ranking, 1):
            scores[doc] += 1 / (60 + rank)
    return sorted(scores, key=lambda doc: (-scores[doc], doc))[:k]


def unique_ids(ranking, cards, k=10):
    seen = set()
    result = []
    for key in ranking:
        value = cards[key]["value_id"]
        if value not in seen:
            result.append(key)
            seen.add(value)
            if len(result) == k:
                break
    return result


@dataclass
class GenerationIndex:
    cards: list
    vectors: object

    def __post_init__(self):
        self.bm25 = BM25(self.cards, char=True)

    def ranks(self, query, vector):
        import numpy as np
        before = perf_counter()
        sparse = self.bm25.search(query, 100)
        sparse = sorted(sparse, key=lambda i: not bool(
            set(code.casefold() for code in self.cards[i]["codes"]) & set(words(query))))
        sparse = unique_ids(sparse, self.cards)
        sparse_ms = (perf_counter() - before) * 1000
        before = perf_counter()
        scores = self.vectors @ vector
        dense = unique_ids(np.argsort(-scores, kind="stable")[:100], self.cards)
        dense_ms = (perf_counter() - before) * 1000
        return {"sparse": sparse, "dense": dense, "hybrid": rrf(sparse, dense)}, {
            "sparse": sparse_ms, "dense_lookup": dense_ms,
        }


def grounded_generation(query, cards, ranking, explicit_make=None):
    cue = CUE.search(query)
    if not cue or re.search(r"\b(?:не|кроме|или|без)\b", family_key(query)):
        return []
    token = family_key(cue.group())
    norm = family_key(query)
    results = []
    seen = set()
    for i in ranking:
        card = cards[i]
        if explicit_make and family_key(explicit_make) != family_key(card["make"]):
            continue
        model = family_key(card["model"])
        if not model or not re.search(rf"(?<!\w){re.escape(model)}(?!\w)", norm):
            continue
        if token not in words(card["name"]):
            continue
        if card["value_id"] in seen:
            continue
        seen.add(card["value_id"])
        results.append({"attr_id": GEN, "attr_name": "Поколение", "value_id": card["value_id"],
                        "value_name": card["name"], "start": cue.start(), "end": cue.end(),
                        "evidence": cue.group(), "source": "listing_catalog_retrieval"})
    return results
