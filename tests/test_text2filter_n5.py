import csv
import io
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts" / "avito"), str(ROOT / "src")]
from avito_text2filter import Catalog
from run_text2filter_n5 import candidate_coverage, dev_objective, validate_audit
from avito_text2filter.n5 import add_hidden, exact_phrase, paired_bootstrap, proposals_v5, teacher_result


class N5Tests(unittest.TestCase):
    def setUp(self):
        source = io.StringIO(
            "attribute_id,attribute_name,value_id,value_name\n"
            "110000,Марка,1,Toyota\n110008,Коробка передач,2,Автомат\n"
            "110006,Тип двигателя,3,Дизель\n110001,Модель,4,Highlander\n"
        )
        self.catalog = Catalog(csv.DictReader(source))

    def test_phrase_is_exact_and_unique(self):
        self.assertEqual(exact_phrase("без ДТП", "ДТП"), (4, 7))
        self.assertIsNone(exact_phrase("без ДТП", "дтп"))
        self.assertIsNone(exact_phrase("ДТП, ДТП", "ДТП"))
        self.assertIsNone(exact_phrase("автомат", "авто"))

    def test_hidden_and_invalid_teacher_options(self):
        options = self.catalog.parse("Toyota")["filters"]
        row = teacher_result({"accept": [0], "hidden": [["без ДТП", "vehicle_condition"]]},
                             "Toyota без ДТП", options)
        self.assertEqual(row["filters"], options)
        self.assertEqual(row["unresolved"][0]["evidence"], "без ДТП")
        for bad in (True, 1, -1):
            with self.assertRaises(ValueError):
                teacher_result({"accept": [bad], "hidden": []}, "Toyota", options)
        with self.assertRaises(ValueError):
            teacher_result({"accept": [], "hidden": [["no accident", "vehicle_condition"]]}, "Toyota", options)

    def test_hidden_is_metadata_and_never_uses_applied_span(self):
        query = "Toyota без ДТП"
        output = {"filters": self.catalog.parse(query)["filters"], "unresolved": []}
        result = add_hidden(output, query, [(0, 6, "ownership_condition"), (7, 14, "vehicle_condition")])
        self.assertEqual(result["filters"], output["filters"])
        self.assertEqual(result["unresolved"],
                         [{"start": 7, "end": 14, "evidence": "без ДТП", "reason": "hidden", "type": "vehicle_condition"}])

    def test_numeric_candidate_and_negation(self):
        _, options = proposals_v5(self.catalog, "Toyota не старше 2020 г.")
        self.assertTrue(any(x["attr_id"] == "164669" and x.get("min") == 2020 for x in options))
        _, negated = proposals_v5(self.catalog, "Toyota не автомат")
        self.assertFalse(any(x["attr_id"] == "110008" for x in negated))
        _, mileage = proposals_v5(self.catalog, "Toyota 85 тыс пробег")
        self.assertTrue(any(x["attr_id"] == "2687" and x.get("max") == 85000 for x in mileage))
        self.assertFalse(any(x["attr_id"] == "price" for x in mileage))

    def test_curated_alias_has_confirmed_owner_and_unique_catalog_id(self):
        _, qualified = proposals_v5(self.catalog, "Toyota хайлендер")
        self.assertTrue(any(x.get("value_id") == "4" for x in qualified))
        _, unqualified = proposals_v5(self.catalog, "хайлендер")
        self.assertFalse(any(x.get("value_id") == "4" for x in unqualified))

    def test_review_can_confirm_only_options_supported_by_teacher_and_linker(self):
        query = "Toyota автомат без ДТП"
        options = proposals_v5(self.catalog, query)[1]
        mined = {"id": "q", "query": query, "status": "qwen_candidate", "filters": options[:1]}
        reviewed = {"id": "q", "query": query, "status": "audited_pairs", "filters": options[:1],
                    "verified_rejections": options[1:], "unresolved": [], "hidden_complete": True}
        self.assertEqual(validate_audit([reviewed], [mined], [reviewed], self.catalog), [reviewed])
        with self.assertRaises(ValueError):
            validate_audit([{**reviewed, "filters": options}], [mined], [reviewed], self.catalog)
        self.assertEqual(candidate_coverage([reviewed], self.catalog, proposals_v5)["recall"], 1.0)

    def test_dev_threshold_prefers_precision_and_exact_guard(self):
        reference = {"filter_precision": .98, "filter_recall": .65, "exact_filters": .56}
        large_recall_at_precision_loss = {**reference, "filter_precision": .95, "filter_recall": .90}
        small_recall_at_safe_precision = {**reference, "filter_precision": .98, "filter_recall": .67}
        self.assertGreater(dev_objective(small_recall_at_safe_precision, reference),
                           dev_objective(large_recall_at_precision_loss, reference))

    def test_paired_bootstrap_resamples_same_examples(self):
        sample = [{"id": "a", "split": "test", "study": {"stratum": "head", "probability": 0.1, "family_count": 4}},
                  {"id": "b", "split": "test", "study": {"stratum": "head", "probability": 0.1, "family_count": 1}}]
        gold = [{"id": key, "filters": [{"attr_id": "110000", "value_id": 1}]} for key in ("a", "b")]
        control = [{**row, "filters": []} for row in gold]
        effect = paired_bootstrap(gold, control, gold, sample, draws=20)
        self.assertEqual(effect["families"]["filter_recall"]["ci95"], [1, 1])
        self.assertEqual(effect["families"]["exact_filters"]["difference"], 1)
        self.assertIsNone(effect["families"]["filter_precision"]["ci95"])


if __name__ == "__main__":
    unittest.main()
