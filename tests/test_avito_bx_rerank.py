import unittest
from datetime import datetime

from src.avito_bx_rerank import (
    eligible_price,
    ndcg_delta,
    parse_permutation,
    profile_facts,
    rerank_top,
    teacher_pairs,
)


import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from avito_bx_experiment import short_orders, train_students

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "avito"))
from evaluate_bx_experiment import profile_case


class BXRerankTests(unittest.TestCase):
    def test_ingestion_cutoff(self):
        at = datetime(2026, 10, 23, 12)
        prior = datetime(2026, 10, 23, 11)
        future = datetime(2026, 10, 23, 13)
        self.assertEqual(eligible_price(10, prior, at, at), 10)
        self.assertIsNone(eligible_price(10, prior, future, at))
        self.assertIsNone(eligible_price(10, prior, None, at))
        self.assertIsNone(eligible_price(10, future, prior, at))

    def test_profile_requires_distinct_support(self):
        events = [{"item": 1, "brand": "A", "model": "Ax", "price": 100}] * 2
        self.assertEqual(profile_facts(events), [])
        events += [{"item": 2, "brand": "A", "model": "Ay", "price": 120},
                   {"item": 3, "brand": "B", "model": "Bz", "price": 150}]
        facts = profile_facts(events)
        self.assertEqual(facts[0], {"field": "brand", "value": "A", "support": 2})
        self.assertTrue(any(fact["field"] == "price" for fact in facts))

    def test_permutation_and_preference_targets(self):
        self.assertEqual(parse_permutation('{"order":[2,1,3]}', 3), [1, 0, 2])
        for bad in ('{"order":[2,2,1]}', '{"order":[1,true,3]}', '{"order":[1,2]}',
                    'xxx {"order":[1,2,3]}', '{"order":[1,2,3],"x":0}'):
            self.assertIsNone(parse_permutation(bad, 3))
        self.assertEqual(set(teacher_pairs([2, 0, 1])), {(2, 0), (2, 1), (0, 1)})

    def test_prediction_changes_only_top_and_ties_preserve_input(self):
        self.assertEqual(rerank_top([1, 1, 3, 0, 0], 8), [2, 0, 1, 3, 4, 5, 6, 7])
        self.assertEqual(rerank_top(None, 3), [0, 1, 2])
        with self.assertRaises(ValueError):
            rerank_top([1, 2], 8)

    def test_gain_mask_is_applied_after_top_selection(self):
        gains = [None, 0., 1., 0., float('nan'), 1.]
        variant = [2, 0, 1, 3, 4]
        baseline, delta, eligible, reversed_pair = ndcg_delta(gains, variant)
        ideal = 0.8 + 0.8 ** 2 + 1.e-5
        self.assertAlmostEqual(baseline, (0.8 ** 2 + 0.8 ** 4) / ideal)
        self.assertAlmostEqual(delta, (0.8 - 0.8 ** 2) / ideal)
        self.assertTrue(eligible and reversed_pair)
        self.assertFalse(ndcg_delta([None, 1, 1], [1, 0, 2])[2])


    def test_student_matches_controls_and_trains_with_teacher(self):
        candidates = [
            {"baseline": 3.0, "source_row_index": 1, "item": 1, "brand": "A"},
            {"baseline": 1.0, "source_row_index": 2, "item": 2, "brand": "B"},
        ]
        rows = [{"serp_x": "s1", "candidates": candidates, "gains": [0., 1.],
                 "events": [{"item": 2, "days": 1., "brand": "B"}]}]
        models, counts = train_students(rows, {"s1": [1, 0]})
        self.assertIn("student_qwen", models)
        self.assertEqual(len(models["student_qwen"]), len(models["student_history"]))
        self.assertEqual(counts["student_qwen"]["teacher_pairs"], 1)
        self.assertEqual(counts["student_history"]["teacher_pairs"], 0)

    def test_personalized_fallback_preserves_bx_but_direct_qwen_can_move(self):
        row = {"candidates": [{"item": 1, "baseline": 2., "brand": "A"},
                              {"item": 2, "baseline": 1., "brand": "B"}],
               "events": [], "btc_events": [{"item": 2, "brand": "B"}]}
        orders = short_orders(row, {"student_strict":[1.]*6},
                              {"listwise_plain":[1,0]}, gate_threshold=1.)
        self.assertEqual(orders["student_strict"], [0, 1])
        self.assertEqual(orders["previous_item"], [1, 0])
        self.assertEqual(orders["qwen_listwise_plain"], [1, 0])
        self.assertEqual(orders["qwen_listwise_template"], [0, 1])


    def test_profile_case_contains_only_readable_evidence_and_rank(self):
        row = {
            "events": [{"item": 123, "days": 0.3, "brand": "A"},
                       {"item": 456, "days": 2.2, "brand": "A"}],
            "candidates": [{"item": 123, "brand": "A"}, {"item": 456, "brand": "B"}],
        }
        fact = {"field": "brand", "value": "A", "support": 2}
        example = profile_case(row, {"template_facts": [], "llm_facts": [fact]},
                               {"qwen_listwise_profile": [1, 0], "match_profile": [0, 1]})
        self.assertEqual(example["listwise_positions"], [2, 1])
        self.assertEqual(example["candidates"][0]["to"], 2)
        self.assertNotIn("item", example["candidates"][0])
        self.assertEqual(example["evidence"][0]["support_days_before_search"], [0.3, 2.2])
