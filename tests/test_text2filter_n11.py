import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/avito"))


class N11Test(unittest.TestCase):
    def test_numeric(self):
        from avito_text2filter.n11.pool import numeric

        for query, want in [
            ("авто до 300000", 300000),
            ("до 700 тр", 700000),
            ("куплю за 400 000", 400000),
            ("kia 12 года", 2012),
            ("тойота 2008", 2008),
        ]:
            (v,) = numeric(query, True)
            self.assertEqual(v["max"], want)
            self.assertEqual(query[v["start"] : v["end"]], v["evidence"])
        for q in [
            "до 250000 км",
            "пробег до 250000",
            "Peugeot 2008",
            "пежо 2008",
            "до 330365 км",
            "2008 2009",
            "до 20 тысяч км",
            "объём до 2.0",
            "не до 300000",
        ]:
            self.assertFalse(list(numeric(q, True)), q)

    def test_abstain(self):
        from avito_text2filter.n11.pool import blocked

        for q in ["не дизель", "без дизеля", "кроме гибрида"]:
            self.assertTrue(blocked(q, q.index(" ") + 1))
        self.assertFalse(blocked("дизель без дтп", 0))

    def test_model_selection(self):
        from avito_text2filter.n11.pool import choose

        opts = [
            {"field": {"attr_id": "110001", "value_id": v}, "source": "exact"}
            for v in ["1", "2"]
        ]
        self.assertEqual(choose(opts, [0.951, 0.94], 0.9), [])
        self.assertEqual(choose(opts, [0.95, 0.7], 0.9), [opts[0]["field"]])

    def test_badges(self):
        from avito_text2filter.n11.badges import badge
        from avito_text2filter.parser import _Value

        by_name = {
            "5 серия": [_Value("110001", "Модель", "1", "5 серия")],
            "E-класс": [_Value("110001", "Модель", "2", "E-класс")],
        }
        for make, q, expect in [
            ("BMW", "bmw 520i", "5 серия"),
            ("Mercedes-Benz", "мерседес е220", "E-класс"),
        ]:
            self.assertEqual(badge(q, make, by_name)["value_name"], expect)
        for q in [
            "BMW 520",
            "BMW M5",
            "BMW 520i GT",
            "BMW X5",
            "BMW не 520i",
            "BMW 520i 540i",
        ]:
            self.assertIsNone(badge(q, "BMW", by_name))

    def test_risk_bound(self):
        from evaluate_text2filter_n11 import risk_upper

        self.assertGreater(risk_upper(1200, 300, 0, 450, 0.023), 0)
        self.assertLess(risk_upper(1200, 300, 0, 450, 0.023), 0.01)
        self.assertGreater(
            risk_upper(1200, 300, 20, 450, 0.023), risk_upper(1200, 300, 0, 450, 0.023)
        )
        self.assertIsNone(risk_upper(1200, 300, 20, 0, 0.023))

    def test_gpu_export(self):
        from n11_runtime import forward
        import numpy as np

        model = {"0.weight": np.ones((1, 2)), "0.bias": np.zeros(1)}
        self.assertAlmostEqual(forward([model], [[1, -1]])[0], 0.5)
