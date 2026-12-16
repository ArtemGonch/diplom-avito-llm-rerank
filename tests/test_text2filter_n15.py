import sys, unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/avito"))
from run_text2filter_n15 import fallback


class TestMake(unittest.TestCase):
    def test_limit(self):
        make = dict(attr_id="110000", evidence="лада")
        self.assertEqual(fallback("лада", [make]), [make])
        self.assertFalse(fallback("лада", [make, make]))
        self.assertFalse(fallback("лада", [dict(make, attr_id="110001")]))
        self.assertFalse(fallback("лада", [dict(make, evidence="ла")]))
        self.assertFalse(fallback("колодки на лада", [make]))
