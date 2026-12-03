import unittest
from pathlib import Path
import sys
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts" / "avito"), str(ROOT / "src")]

from text2filter_n6_reference import atomic_rows, index, reconcile, validated
from text2filter_n6_sample import near_key


class N6ReferenceTests(unittest.TestCase):
    def test_loose_spelling_is_diagnostic(self):
        self.assertEqual(near_key("Тойота-Камри"), near_key("Toyotakamri"))

    def test_disputed_overlap_needs_blind_adjudication(self):
        with TemporaryDirectory() as path:
            root = Path(path)
            a = {"id": "a", "query": "без ДТП"}
            b = {"id": "b", "query": "автомобиль"}

            def label(row, unresolved=()):
                return {**row, "status": "reviewed", "filters": [], "unresolved": list(unresolved)}

            hidden = {"reason": "hidden", "type": "vehicle_condition",
                      "start": 0, "end": 7, "evidence": "без ДТП"}
            packets = {
                "test_blind": [a, b],
                "test_a_blind": [a], "test_b_blind": [b],
                "test_overlap_for_a": [], "test_overlap_for_b": [a],
                "test_a_labels": [label(a)], "test_b_labels": [label(b)],
                "test_overlap_a_labels": [], "test_overlap_b_labels": [label(a, [hidden])],
            }
            for name, rows in packets.items():
                atomic_rows(root / f"{name}.jsonl", rows)
            self.assertFalse(reconcile(root)["complete"])
            self.assertFalse((root / "test_labels.jsonl").exists())
            self.assertEqual(index(root / "arbitration_blind.jsonl"), {"a": a})
            atomic_rows(root / "arbitration_labels.jsonl", [label(a, [hidden])])
            self.assertTrue(reconcile(root)["complete"])
            self.assertEqual(index(root / "test_labels.jsonl")["a"]["unresolved"], [hidden])

    def test_rejects_an_id_outside_catalog(self):
        with TemporaryDirectory() as path:
            root = Path(path)
            row = {"id": "a", "query": "Киа"}
            item = {"attr_id": "110000", "value_id": "42", "evidence": "Киа", "start": 0, "end": 3}
            atomic_rows(root / "labels.jsonl", [
                {**row, "status": "reviewed", "filters": [item], "unresolved": []},
            ])
            with self.assertRaisesRegex(ValueError, "outside the supplied catalog"):
                validated(root, "labels", {"a": row}, {("110000", "43")})


if __name__ == "__main__":
    unittest.main()
