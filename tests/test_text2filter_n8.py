import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from avito_text2filter.n8 import close_families, label_decision, select_candidate


class Text2FilterN8Test(unittest.TestCase):
    def test_group_variants_without_merging_codes(self):
        result = close_families(["тойота королла", "toyota corolla", "тойота корола", "машина 330365", "машина 330364"])
        self.assertEqual(len({result[key] for key in ("тойота королла", "toyota corolla", "тойота корола")}), 1)
        self.assertNotEqual(result["машина 330365"], result["машина 330364"])

    def test_teacher_requires_stable_label_and_margin(self):
        self.assertEqual(label_decision([.96, .03, .01], [.98, .01, .01], .9), 1)
        self.assertIsNone(label_decision([.96, .03, .01], [.01, .98, .01], .9))
        self.assertIsNone(label_decision([.01, .01, .98], [.01, .01, .98], .9))
        self.assertIsNone(label_decision([.96, .03, .01], [.89, .10, .01], .9))

    def test_development_selection(self):
        v3 = {"filter_precision": .89, "filter_recall": .79, "exact_filters": .72, "false_apply_on_empty": .05}
        self.assertEqual(select_candidate({
            "v3": v3, "slower": v3 | {"filter_recall": .82}, "faster": v3 | {"filter_recall": .82},
            "bad": v3 | {"filter_recall": .85, "false_apply_on_empty": .08},
        }, {"slower": 9, "faster": 2, "bad": 1}), "faster")
        self.assertEqual(select_candidate({"v3": v3, "same": v3}, {"same": 1}), "v3")

    def test_exact_linker_does_not_promote_dealer_or_unanchored_model(self):
        from avito_text2filter import Catalog
        from avito_text2filter.n8_linker import IdentityIndex

        values = [dict(zip(("attribute_id", "attribute_name", "value_id", "value_name"), fields))
                  for fields in (("110000", "Марка", "1", "Datsun"),
                                 ("110001", "Модель", "2", "Datsun"),
                                 ("110001", "Модель", "330365", "M35"),
                                 ("110001", "Модель", "4", "Sokol"))]
        index = IdentityIndex(Catalog(values), values)
        base = {"filters": [], "unresolved": []}
        self.assertEqual([r["value_id"] for r in index.proposals("Datsun", base, [], guarded=True)], ["1"])
        for query in ("сокол моторс", "330365", "не datsun"):
            self.assertEqual(index.proposals(query, base, [], guarded=True), [])

    def test_exact_interval_support_uses_per_query_exactness(self):
        from avito_text2filter.n7_eval import paired

        def record(uid, ids):
            return {"id": uid, "filters": [{"attr_id": "110000", "value_id": value} for value in ids]}

        manifest = [{"id": uid, "study": {"stratum": "tail", "probability": .5, "family_count": 1}}
                    for uid in range(40)]
        gold = [record(uid, ["1", "2"]) for uid in range(40)]
        old = [record(uid, ["3"]) for uid in range(40)]
        new = [record(uid, ["1"]) for uid in range(40)]
        result = paired(gold, old, new, manifest, draws=20, metric_support=True)["families"]
        self.assertEqual(result["exact_filters"]["discordant"], 0)
        self.assertIsNone(result["exact_filters"]["ci95"])
        self.assertEqual(result["filter_recall"]["discordant"], 40)

    def test_candidate_panel_escapes_listing_text(self):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "avito"))
        from build_meeting_report import render_errors

        output = render_errors({"columns": ["Запрос", "Фильтры"],
                                "rows": [{"kinds": ["fixed"], "cells": ["<текст>", "Кандидаты"],
                                          "details": "<img src=x onerror=alert(1)>"}]})
        self.assertIn("<details><summary>Кандидаты</summary>", output)
        self.assertIn("&lt;img", output)
        self.assertNotIn("<img", output)
