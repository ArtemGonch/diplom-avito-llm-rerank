import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/avito"))
from run_text2filter_n10 import allocate, cohort


class N10(unittest.TestCase):
    def test_strata(self):
        self.assertEqual(allocate({"small": 3, "big": 600}, 200), {"small": 3, "big": 197})

    def test_cohorts(self):
        a = {"intent": "car", "filters": [{}], "extra": [], "unresolved": []}
        self.assertEqual(cohort(a), "supported")
        self.assertEqual(cohort(dict(a, extra=[{}])), "mixed")
        self.assertEqual(cohort(dict(a, filters=[], intent="broad")), "broad")

    def test_patterns(self):
        from avito_text2filter.n10.rules import compile_rule, matches

        with self.assertRaises(ValueError):
            compile_rule({"kind": "pattern", "attr_id": "price", "text": "(a+)+", "value": "$1"}, {})
        lit = compile_rule(
            {"kind": "pattern", "text": r"([0-9]{1,2}[.,][0-9])", "attr_id": "110012", "value": "$1"}, {}
        )
        self.assertFalse(list(matches(lit, "газель 6.2 м")))
        self.assertEqual(next(iter(matches(lit, "лада 1,6")))["min"], 1.6)

    def test_dictionary(self):
        from avito_text2filter.n10.rules import compile_rule, matches

        row = {"kind": "alias", "text": "330365", "attr_id": "110001", "value": "M35"}
        with self.assertRaises(ValueError):
            compile_rule(row, {("110001", "m35"): {"330365"}})
        row.update(text="эм35")
        rule = compile_rule(row, {("110001", "m35"): {"330365"}})
        self.assertFalse(list(matches(rule, "не эм35")))
        self.assertTrue(list(matches(rule, "ищу эм35")))

    def test_denominators(self):
        from avito_text2filter.n10.metrics import quality

        self.assertIsNone(quality([set()], [set()], [1])["recall"])
        self.assertEqual(quality([{1}, {2}], [{1}, set()], [3, 1])["recall"], 0.75)

    def test_strict_join(self):
        import tempfile

        from run_text2filter_n10 import atomic_rows, keyed

        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "data.jsonl"
            atomic_rows(path, [{"query": "a"}] * 2)
            with self.assertRaises(ValueError):
                keyed(path, {"a": 1})
            atomic_rows(path, [{"query": "a"}])
            with self.assertRaises(ValueError):
                keyed(path, {"a": 1, "b": 2})

    def test_stratified_interval_and_inconclusive(self):
        from avito_text2filter.n10.metrics import decision, paired

        ref = [{1}] * 40 + [set()] * 40
        result = paired(ref, [set()] * 80, ref, [1.0] * 80, ["a"] * 40 + ["b"] * 40, draws=100)
        self.assertEqual(result["recall"]["ci"], [1, 1])
        self.assertEqual(decision(result, True), "inconclusive")
        self.assertEqual(decision(result, False), "dev_rejected")

    def test_frequencies(self):
        from run_text2filter_n10 import weights

        rows = [{"study": {"family_count": 20, "probability": 0.2}}]
        self.assertEqual(weights(rows), [5])
        self.assertEqual(weights(rows, True), [100])

    def test_two_families_and_conflicts(self):
        from avito_text2filter.n10.rules import select

        p = {"kind": "alias", "text": "камри", "attr_id": "110001", "value": "Camry"}
        cat = {("110001", "camry"): {"1"}}
        row = {
            "query": "камри",
            "filters": [{"attr_id": "110001", "value_id": "1"}],
            "family": "a",
            "unresolved": [],
        }
        self.assertEqual(len(list(select([p], cat, [row, row]))), 1)
        history = [row, dict(row, query="камри бу", family="b")]
        self.assertEqual(len(list(select([p], cat, history))), 2)
        self.assertEqual(len(list(select([p], cat, history + [dict(row, filters=[])]))), 1)

    def test_geo_canonical(self):
        import tempfile
        import zipfile

        from avito_text2filter.n10.geo import Gazetteer

        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "geo.zip"
            with zipfile.ZipFile(path, "w") as z:
                z.writestr(
                    "RU.txt",
                    "\t".join(
                        [
                            "1",
                            "Nizhny Novgorod",
                            "Nizhny Novgorod",
                            "Горький,Нижний Новгород",
                            "",
                            "",
                            "P",
                            "PPLA",
                        ]
                        + [""] * 6
                        + ["1000000"]
                    ),
                )
            self.assertEqual(Gazetteer(path)("в нижний новгород")[0]["value"], "Нижний Новгород")

    def test_private_examples(self):
        from avito_text2filter.n10.report import safe

        for text in ["+7 911 456 55 54", "a@b.ru", "9115445566"]:
            self.assertIn("[скрыто]", safe(text))

    def test_strict_display(self):
        from avito_text2filter.n10.report import display

        x = display(
            {"attr_id": "price", "max": 500000, "max_inclusive": False, "evidence": "менее 500 тысяч"}
        )
        self.assertEqual(x[1], "< 500000")
