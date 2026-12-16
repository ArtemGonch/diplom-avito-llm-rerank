import sys, unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/avito"))
from run_text2filter_n13 import glued, phrases
from evaluate_text2filter_n13 import compare


class TestN13(unittest.TestCase):
    def test_tokens(self):
        base = [dict(attr_id="110001", value_name="Vesta", end=5)]
        self.assertEqual(list(phrases("веста кросс", base)), [("vestacross", 11)])
        for s in ["веста 2012", "веста / cross", "веста или cross", "веста без cross"]:
            self.assertNotIn("vestacross", [v for v, _ in phrases(s, base)])

    def test_year(self):
        self.assertEqual(glued("лада гранта2024 купить")[2], "2024")
        for s in ["до гранта2022", "гранта2027", "гранта2023 2024", "гранта2020км"]:
            self.assertIsNone(glued(s))

    def test_census(self):
        a, b = [dict(attr_id="110001", value_id=k) for k in ["1", "2"]]

        def one(t):
            return dict(
                intent="car",
                filters=t,
                arms=dict(combined=dict(old=[a], new=[b], kinds=["suffix"])),
            )

        r = compare([one([b])] * 10 + [one([a]), one([])], "combined", "suffix")
        self.assertEqual((r["wins"], r["losses"], r["ties"]), (10, 1, 1))
        self.assertTrue(r["passes"])
