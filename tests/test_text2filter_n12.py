import sys, unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/avito"))
from run_text2filter_n12 import allow, cascade
from evaluate_text2filter_n12 import assess


class N12Test(unittest.TestCase):
    def test_conflict(self):
        opts = [(0, dict(value_id="1")), (1, dict(value_id="2"))]
        self.assertEqual(cascade(opts, [[0.9, 0.8], [0.8, 0.9]]), [])
        self.assertEqual(cascade(opts, [[0.9, 0.87], [0.1, 0.4]]), [])
        self.assertEqual(cascade(opts, [[0.9, 0.3], [0.2, 0.1]]), [opts[0][1]])

    def test_allow(self):
        self.assertTrue(allow([dict(attr_id="price")]))
        self.assertFalse(allow([dict(attr_id="110003")]))
        self.assertFalse(
            allow([dict(attr_id="110000", evidence="bmw", value_name="БМВ")])
        )
        self.assertFalse(
            allow([dict(attr_id="110000", evidence="ford", value_name="Ford")])
        )
        self.assertTrue(
            allow([dict(attr_id="110000", evidence="мерин", value_name="Mercedes")])
        )

    def test_weight(self):
        f = dict(attr_id="110000", value_id="2")
        rows = [
            dict(
                intent="car", filters=[f], base=[], model=[], unlock=[f], group="unlock"
            ),
            dict(
                intent="car", filters=[f], base=[f], model=[], unlock=[], group="same"
            ),
            dict(
                intent="parts", filters=[], base=[], model=[], unlock=[], group="same"
            ),
        ]
        stats = assess(rows, {"unlock": [1, 1], "same": [20, 2]}, draws=100)
        self.assertAlmostEqual(stats["clean"]["locked"]["recall"], 10 / 11)
        self.assertEqual(stats["clean"]["combined"]["recall"], 1)
        self.assertEqual(stats["risk_upper"], None)

    def test_risk_census_and_guard(self):
        f = dict(attr_id="110000", value_id="2")
        rows = [
            dict(
                intent="none", filters=[], base=[], model=[], unlock=[f], group="unlock"
            ),
            dict(intent="none", filters=[], base=[], model=[], unlock=[], group="same"),
            dict(intent="none", filters=[], base=[], model=[], unlock=[], group="same"),
            dict(
                intent="car", filters=[f], base=[f], model=[], unlock=[], group="same"
            ),
        ]
        groups = {"unlock": [1, 1], "same": [3, 3]}
        stats = assess(rows, groups, draws=100)
        self.assertAlmostEqual(stats["risk_upper"], 0.5)
        self.assertAlmostEqual(stats["clean"]["combined"]["false_apply"], 1 / 3)
        rows[0]["base"] = [f]
        with self.assertRaisesRegex(ValueError, "unsafe partition"):
            assess(rows, groups, draws=100)
