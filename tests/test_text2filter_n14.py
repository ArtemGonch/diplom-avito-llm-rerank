import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/avito"))
from run_text2filter_n14 import post


class N14Test(unittest.TestCase):
    def test_numeric(self):
        make = dict(attr_id="110000", value_id="123", start=0, end=4, evidence="лада")
        self.assertFalse(post("2018", []))
        fields = post("лада 2018", [make])
        self.assertEqual(len(fields), 1)
        self.assertEqual(fields[0]["min"], 2018)
        self.assertFalse(post("лада 2018", [make, *fields]))
        self.assertFalse(
            post(
                "лада 2018",
                [
                    make,
                    dict(
                        attr_id="110001",
                        value_id="432",
                        start=5,
                        end=9,
                        evidence="2018",
                    ),
                ],
            )
        )
        self.assertFalse(post("колодки на лада 2018", [dict(make, start=11, end=15)]))
