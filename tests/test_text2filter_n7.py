import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts" / "avito"), str(ROOT / "src")]
from avito_text2filter.n7 import choose_item_versions, classify_intent, collision_safe_card, sample_split


class N7Tests(unittest.TestCase):
    def test_parts_require_parts_intent(self):
        for query, expected in {
            "тормозные колодки на весту": "parts",
            "куплю Ладу целиком под разбор": "car",
            "машина образец на запчасти": "unclear",
            "Веста с новым двигателем": "car",
            "снегоход бу": "other",
        }.items():
            with self.subTest(query=query):
                self.assertEqual(classify_intent(query)[0], expected)

    def test_service_ids_are_metadata(self):
        card = collision_safe_card("330365", "M35", "Infiniti", "", ())
        self.assertNotIn("330365", card["text"])
        self.assertIn("M35", card["text"])

    def test_late_metadata_cannot_enter_item_corpus(self):
        older = {"item_id": 1, "actual_date": "2026-10-01", "load_date": "2026-10-03", "value": "a"}
        later = {**older, "actual_date": "2026-10-02", "load_date": "2026-10-21", "value": "b"}
        missing = {**older, "item_id": 2, "load_date": None}
        self.assertEqual(choose_item_versions([later, missing, older], "2026-10-19"), {1: older})

    def test_near_duplicates_and_exclusions_checked_before_sampling(self):
        counts = {"лада": 800, "lada": 20, "ваз": 5, "VAZ": 4,
                  "volvo": 1, "audi": 1, "skoda": 1, "четыре": 1}
        entries, _ = sample_split(counts, {"lada"}, test_size=3, dev_size=2)
        self.assertEqual(len(entries), 5)
        self.assertEqual(len({entry["near"] for entry in entries}), 5)
        self.assertNotIn("lada", {entry["near"] for entry in entries})
        self.assertTrue(all(0 < entry["study"]["probability"] <= 1 for entry in entries))

    def test_identical_pairs_do_not_establish_noninferiority(self):
        from avito_text2filter.n7_eval import decision, paired

        gold = [{"id": str(i), "filters": []} for i in range(40)]
        manifest = [{"id": row["id"], "study": {"stratum": "head", "probability": .5, "family_count": 1}}
                    for row in gold]
        deltas = paired(gold, gold, gold, manifest, draws=40)["families"]
        self.assertIsNone(deltas["exact_filters"]["ci95"])
        self.assertEqual(decision(deltas)["winner"], "v3")

    def test_generation_requires_compatible_model_and_context(self):
        from avito_text2filter.n7_retrieval import grounded_generation

        card = collision_safe_card("10", "E39", "BMW", "5 Series", ())
        self.assertTrue(grounded_generation("BMW 5 Series e39", [card], [0], "BMW"))
        self.assertEqual(grounded_generation("BMW 5 Series не e39", [card], [0], "BMW"), [])
        self.assertEqual(grounded_generation("BMW 5 Series e39", [card], [0], "Ford"), [])
