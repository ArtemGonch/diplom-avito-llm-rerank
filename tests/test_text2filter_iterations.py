import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from avito_text2filter.iterations import add_displacement, compatible_additions, point_pass


def row(query, text, attr, value):
    start = query.index(text)
    return {"start": start, "end": start + len(text), "evidence": text,
            "attr_id": attr, "value_id": value, "value_name": text}


class IterationTests(unittest.TestCase):
    def baseline(self, query):
        return {"query": query, "filters": [row(query, "golf", "110001", "42")], "unresolved": []}

    def test_numeric_adds_grounded_volume_and_preserves_existing_filter(self):
        baseline = self.baseline("golf 1,4 tsi")
        baseline["unresolved"] = [{"start": 5, "end": 8, "evidence": "1,4", "reason": "model_abstained"}]
        outcome = add_displacement(baseline)
        field = next(field for field in outcome["filters"] if field["attr_id"] == "110012")
        self.assertIn(baseline["filters"][0], outcome["filters"])
        self.assertEqual((field["min"], field["max"], field["evidence"]), (1.4, 1.4, "1,4"))
        self.assertFalse(any(f["evidence"] == "1,4" for f in outcome["unresolved"]))

    def test_numeric_abstains_for_price_parts_alternatives_and_overlaps(self):
        for text in ("golf 1.4 млн", "фара для golf 1.4", "golf 1.4 или 1.6", "golf 1.4–2.0"):
            with self.subTest(text=text):
                self.assertEqual(add_displacement(self.baseline(text)), self.baseline(text))
        baseline = self.baseline("golf 1.4")
        baseline["filters"].append(row(baseline["query"], "1.4", "110008", "9"))
        self.assertEqual(add_displacement(baseline), baseline)
        self.assertEqual(add_displacement({"query": "1.4", "filters": [], "unresolved": []})["filters"], [])

    def test_identity_requires_compatible_owner_if_make_is_present(self):
        query = "bmw eclass"
        make = row(query, "bmw", "110000", "1")
        model = row(query, "eclass", "110001", "2")
        base = {"filters": [make]}
        self.assertEqual(compatible_additions(base, [model], SimpleNamespace(_v4_model_makes={})), [])
        self.assertEqual(compatible_additions({"filters": []}, [model], SimpleNamespace(_v4_model_makes={})),
                         [model])
        for owner in ("1", "3"):
            catalog = SimpleNamespace(_v4_model_makes={("eclass",): SimpleNamespace(value_id=owner)})
            self.assertEqual(compatible_additions(base, [model], catalog), [model] if owner == "1" else [])

    def test_point_gate_rejects_recall_ties_and_tradeoffs(self):
        before = dict(filter_precision=.9, filter_recall=.75, exact_filters=.7, false_apply_on_empty=.1)
        self.assertFalse(point_pass(before, before))
        self.assertFalse(point_pass(before, before | dict(filter_recall=.8, filter_precision=.89)))
        self.assertFalse(point_pass(before, before | dict(filter_recall=.8, false_apply_on_empty=.11)))
        self.assertTrue(point_pass(before, before | dict(filter_recall=.8)))


if __name__ == "__main__":
    unittest.main()
