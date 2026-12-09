"""N9 selection and report integration checks."""

import json
from pathlib import Path
from types import SimpleNamespace
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "avito"))

from run_text2filter_n9 import pick_arm
from text2filter_n9_closed import report, require_gold
from run_text2filter_n9 import fingerprint


def scores(precision, recall, exact=.70, false=.09):
    return {"filter_precision": precision, "filter_recall": recall,
            "exact_filters": exact, "false_apply_on_empty": false}


class N9WorkflowTest(unittest.TestCase):
    def test_equal_precision_with_more_recall_can_pass(self):
        rows = {"v3": scores(.88, .75), "n8": scores(.87, .77),
                "control": scores(.90, .81), "rules": scores(.879, .78),
                "gate": scores(.88, .77), "aliases": scores(.89, .77, false=.102)}
        self.assertEqual(pick_arm(rows), "gate")
        rows.pop("gate")
        self.assertEqual(pick_arm(rows), "v3")

    def test_reconciled_test_rejects_modified_audit(self):
        with tempfile.TemporaryDirectory() as root:
            run = Path(root)
            annotation = run / "annotation.json"
            annotation.write_text('{"complete": true}', encoding="utf-8")
            gold = run / "test_labels.jsonl"
            gold.write_text("", encoding="utf-8")
            (run / "gold_sha256.json").write_text(json.dumps({row.name: fingerprint(row)
                                                            for row in (gold, annotation)}), encoding="utf-8")
            self.assertEqual(require_gold(run), gold)
            annotation.write_text('{"complete": false}', encoding="utf-8")
            with self.assertRaises(ValueError):
                require_gold(run)

    def test_development_report_preserves_the_prior_section(self):
        result = {"queries": 3, "families": scores(.88, .75)}
        for selected in ("v3", "rules"):
            with self.subTest(selected=selected), tempfile.TemporaryDirectory() as root:
                run = Path(root)
                config = {"selected": selected, "selection": {"v3": result, "rules": result},
                          "training": {"fit_families": 5, "gate_support": {"0": 0, "1": 0},
                                       "additional_annotation": {"primary": 0, "overlap": 0, "disagreed": 0}}}
                (run / "development.json").write_text(json.dumps(config), encoding="utf-8")
                with patch("text2filter_n9_closed.n8_report", return_value={"sections": {"n8-recall": {}}}):
                    report(SimpleNamespace(run=run))
                html = (run / "view/index.html").read_text(encoding="utf-8")
                self.assertIn('href="#n8-recall"', html)
                self.assertIn('href="#n9-compare"', html)
                self.assertNotIn("Закрытый тест · веса семейств", html)
                self.assertEqual(json.loads((run / "metrics.json").read_text())["development"], config)
