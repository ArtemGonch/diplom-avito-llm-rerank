import sys, unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/avito"))
from run_text2filter_n16 import merge, strict, validate_split
from avito_text2filter.n10.rules import select


class N16(unittest.TestCase):
    def test_fill_only(self):
        a, b, c = [
            dict(attr_id=k, value_id=v)
            for k, v in [("110000", "1"), ("110000", "2"), ("110001", "3")]
        ]
        self.assertEqual(merge([a], [b, c]), [a, c])
        self.assertEqual(merge([], []), [])

    def test_overlap(self):
        with self.assertRaises(ValueError):
            validate_split([{"family": "a"}], ["a", "b"])
        validate_split([{"family": "c"}], ["a", "b"])

    def test_parity(self):
        make = dict(attr_id="110000", value_id="2")
        hist = [
            dict(query=q, filters=[make], family=str(i), unresolved=[])
            for i, q in enumerate(["киа", "киа рио", "не киа", "киа-рио"])
        ]
        hist.append(dict(query="kia колодки", filters=[], family="5", unresolved=[]))
        rules = [
            dict(
                kind=k,
                text=t,
                attr_id="110000",
                value="Kia",
                scale=1,
                op="eq",
                evidence=i,
            )
            for i, (k, t) in enumerate(
                [
                    ("alias", "киа"),
                    ("pattern", "киа"),
                    ("pattern", "kia"),
                    ("alias", "киа"),
                    ("pattern", ".*"),
                    ("alias", "киа рио"),
                ]
            )
        ]
        cat = {("110000", "kia"): {"2"}}
        self.assertEqual(strict(rules, cat, hist), list(select(rules, cat, hist)))

    def test_decision(self):
        from evaluate_n16 import decision

        delta = {
            k: dict(reliable=True, ci=[0.001, 0.005])
            for k in ("precision", "f1", "exact", "false_apply")
        }
        self.assertTrue(decision(delta, 40))
        self.assertFalse(decision(delta, 41))
        delta["false_apply"]["reliable"] = False
        self.assertFalse(decision(delta, 2))
        delta["false_apply"].update(reliable=True, ci=[0.001, 0.02])
        self.assertFalse(decision(delta, 2))
