import csv
import io
from pathlib import Path
from hashlib import sha256
import json
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts" / "avito"), str(ROOT / "src")]
from avito_text2filter import Catalog
from avito_text2filter.n6 import proposals_v6, rule_spans, hidden_scores, paired_hidden_f1
from avito_text2filter.study import family_key
from run_text2filter_n6 import auxiliary_pairs, validate_labels
from text2filter import proposals_v3


class N6Tests(unittest.TestCase):
    def setUp(self):
        source = io.StringIO(
            "attribute_id,attribute_name,value_id,value_name\n"
            "110000,Марка,1,Toyota\n110000,Марка,2,Ford\n"
            "110001,Модель,3,Highlander\n110001,Модель,4,Mondeo\n"
        )
        self.catalog = Catalog(csv.DictReader(source))

    def test_expansion_preserves_v3_priority_and_exact_source(self):
        query = "Toyota highlanedr"
        _, before = proposals_v3(self.catalog, query)
        _, after = proposals_v6(self.catalog, query)
        self.assertEqual(after[:len(before)], before)
        self.assertTrue(any(row.get("value_id") == "3" and row["evidence"] == "highlanedr"
                            for row in after))

    def test_expansion_does_not_add_incompatible_or_negated_models(self):
        for query in ("Ford highlanedr", "Toyota, кроме highlanedr", "фара Toyota highlanedr"):
            with self.subTest(query=query):
                _, before = proposals_v3(self.catalog, query)
                _, after = proposals_v6(self.catalog, query)
                self.assertFalse(any(row.get("value_id") == "3" for row in after[len(before):]))

    def test_layout_can_add_catalog_candidate(self):
        _, after = proposals_v6(self.catalog, "ещнщеф")
        self.assertTrue(any(row.get("value_id") == "1" for row in after))

    def test_hidden_rule_includes_negation_and_does_not_make_filter(self):
        text = "Toyota, без ДТП, без обмена"
        self.assertEqual([(text[a:b], kind) for a, b, kind in rule_spans(text)],
                         [("без ДТП", "vehicle_condition"), ("без обмена", "transaction_condition")])

    def test_hidden_scores_count_false_positives_on_empty(self):
        hidden = {"start": 0, "end": 7, "type": "vehicle_condition", "reason": "hidden"}
        gold = [{"id": "p", "unresolved": [hidden]}, {"id": "n", "unresolved": []}]
        predicted = [{**row, "unresolved": [hidden]} for row in gold]
        result = hidden_scores(gold, predicted)
        self.assertEqual(result["all"]["precision"], 0.5)
        self.assertEqual(result["all"]["recall"], 1)
        self.assertEqual(result["false_positive_queries_on_empty"], 1)

    def test_paired_hidden_bootstrap_tracks_same_families(self):
        span = {"start": 0, "end": 7, "type": "vehicle_condition", "reason": "hidden"}
        gold = [{"id": uid, "unresolved": [span]} for uid in ("r1", "r2")]
        control = [{"id": row["id"], "unresolved": []} for row in gold]
        manifest = [{"id": row["id"], "study": {"stratum": "head"}} for row in gold]
        self.assertEqual(paired_hidden_f1(gold, control, gold, manifest, draws=15),
                         {"difference": 1, "ci95": [1, 1]})

    def test_train_requires_literal_review_and_known_split(self):
        text = "Toyota без ДТП"
        row = {"id": "r1", "query": text, "status": "reviewed", "filters": [],
               "unresolved": [{"start": 7, "end": 14, "evidence": "без ДТП", "reason": "hidden",
                               "type": "vehicle_condition"}]}
        manifest = [{"id": row["id"], "query_sha256": sha256(text.encode()).hexdigest(),
                     "family_key": family_key(text)}]
        self.assertEqual(validate_labels([row], manifest), [row])
        for invalid in ({"id": "unknown"}, {"query": "Toyota"}, {"status": "pending"}):
            with self.assertRaises(ValueError):
                validate_labels([{**row, **invalid}], manifest)

    def test_teacher_and_control_equal_budget_and_checked_against_gold(self):
        rows, cache = [], []
        for i in range(6):
            query = f"Toyota highlanedr {100 + i}"
            options = proposals_v6(self.catalog, query)[1]
            accepted = [n for n, option in enumerate(options) if option["attr_id"] == "110000"]
            truth = [options[n] for n in accepted]
            row = {"id": str(i), "query": query, "status": "reviewed", "filters": truth, "unresolved": []}
            rows.append(row)
            cache.append({**row, "status": "qwen_candidate", "options": options,
                          "raw_response": json.dumps({"accept": accepted, "hidden": []})})
        _, summary = auxiliary_pairs(rows, cache, self.catalog)
        self.assertEqual(summary["pairs_per_arm"], {0: 3, 1: 3})
        cache[0]["filters"] = []
        with self.assertRaises(ValueError):
            auxiliary_pairs(rows, cache, self.catalog)
