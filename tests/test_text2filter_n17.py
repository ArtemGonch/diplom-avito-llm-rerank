import sys, unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/avito"))
from run_text2filter_n17 import refine, make_index


class N17(unittest.TestCase):
    def test_policy(self):
        a = dict(attr_id="110000", value_id="a", evidence="киа")
        m = dict(attr_id="110001", value_id="m", evidence="жук")
        b = dict(attr_id="110000", value_id="b", evidence="ниссан")
        own = make_index([dict(family=str(i), filters=[b, m]) for i in range(2)])
        self.assertEqual(refine("киа жук", [a], [[m]], own), [a])
        self.assertEqual(refine("ниссан жук", [b], [[m]], own), [b, m])
        self.assertEqual(refine("ниссан жук", [], [[m]], own), [])
        self.assertEqual(
            refine("ниссан жук", [b], [[m], [dict(m, value_id="x")]], own), [b]
        )
        self.assertEqual(
            refine(
                "киа 2015 2017",
                [a],
                [[dict(attr_id="164669", min=2015, max=2015, evidence="2015")]],
                own,
            ),
            [a],
        )

    def test_explicit(self):
        from run_text2filter_n17 import explicit

        a = dict(
            attr_id="110000", start=0, end=5, evidence="камри", value_name="Toyota"
        )
        m = dict(attr_id="110001", start=0, end=5, evidence="камри")
        self.assertEqual(explicit([a, m]), [m])
        self.assertEqual(explicit([a]), [a])
        self.assertEqual(explicit([a, dict(m, start=6)]), [a, dict(m, start=6)])

    def test_prefilter(self):
        from predict_n17 import Indexed
        from n17_frame import Engine

        rows = [
            dict(attr_id="110000", value="Test", kind="pattern", text=t)
            for t in ["фи[ао]т", "[aа]б[ -]?де", "abcd?efg", "а?бвг", "ме[а-я]в?ый"]
        ]
        rows += [
            dict(
                attr_id="110012",
                value="$1",
                kind="pattern",
                text="([0-9]{1,2}[.,][0-9]) ?л",
            )
        ]
        engine = Engine(rows, {("110000", "test"): {"2"}})
        fast = Indexed(engine)
        for q in [
            "мелвый",
            "аб де",
            "абде",
            "аб-де",
            "1,6 л",
            "не фиат",
            "фИот",
            "abcdefg",
            "abcefg",
            "бвг",
            "абвг",
        ]:
            self.assertEqual(fast(q), engine(q)["filters"])

    def test_gate_and_sampling(self):
        from evaluate_n17 import scores, decision

        f = dict(attr_id="110000", value_id="x")

        def row(group, b, g, p):
            return dict(
                base=b,
                filters=g,
                rules=p,
                explicit=b,
                combined=p,
                group=group,
                intent="car",
                study={"family_count": 2},
            )

        rows = [
            row("unlock", [], [f], [f]),
            row("same", [], [], []),
            row("same", [f], [f], [f]),
        ]
        with self.assertRaises(ValueError):
            scores(rows, {"unlock": [3, 1], "same": [2, 2]}, 50)
        v = scores(rows, {"unlock": [1, 1], "same": [2, 2]}, 50)
        self.assertAlmostEqual(v["clean"]["base"]["recall"], 0.5)
        self.assertTrue(decision(v, 40))
        self.assertFalse(decision(v, 41))
        self.assertFalse(decision(dict(v, risk_upper=0.0101), 40))
        self.assertAlmostEqual(
            scores(rows, {"unlock": [1, 1], "same": [8, 2]}, 50)["clean"]["base"][
                "recall"
            ],
            0.8,
        )

    def test_n18_make(self):
        from n18_model import Repair, sp

        obj = Repair.__new__(Repair)
        obj.aliases = {"c": {sp("ситроен")}, "g": {sp("газель")}}
        m = dict(
            attr_id="110000",
            value_id="c",
            value_name="Citroen",
            evidence="ситроен",
            start=0,
            end=7,
        )
        v = dict(
            attr_id="110001",
            value_id="4",
            value_name="C4",
            evidence="ситроен с4",
            start=0,
            end=10,
        )
        self.assertEqual(obj.restore("ситроен с4", [m, v], [m, v]), [m, v])
        g = dict(m, value_id="g", value_name="ГАЗ", evidence="газель", end=6)
        self.assertEqual(obj.adjust("газель", [g], {}), [])
        self.assertEqual(obj.adjust("газ газель", [g], {}), [g])
        body = dict(v, attr_id="110003")
        self.assertEqual(obj.adjust("пикап", [v, body], {}), [body])

    def test_generation_audit(self):
        from seal_n19 import restrict
        from evaluate_n19 import sign

        g = dict(attr_id="110005", value_id="g")
        m = dict(attr_id="110001", value_id="m")
        self.assertEqual(restrict([g], [m, g]), [m, g])
        self.assertEqual(restrict([m], [m, g]), [m])
        self.assertAlmostEqual(sign(6, 1), 0.0625)
        self.assertAlmostEqual(sign(7, 0), 1 / 128)
        self.assertEqual(sign(0, 0), 1)

    def test_incompatible_nested(self):
        from seal_n20 import nested
        from types import SimpleNamespace

        repair = SimpleNamespace(catalog=SimpleNamespace(_v4_model_makes={}))
        m = dict(attr_id="110000", value_id="r", start=6, end=11)
        v = dict(
            attr_id="110001", value_id="rr", value_name="Range Rover", start=0, end=11
        )
        self.assertEqual(nested([m, v], repair, {"rr": "lr"}), [v])
        for owner in ({}, {"rr": "r"}):
            self.assertEqual(nested([m, v], repair, owner), [m, v])
        for outside in [dict(m, start=0), dict(m, end=12)]:
            self.assertEqual(nested([outside, v], repair, {"rr": "lr"}), [outside, v])

    def test_badges_and_volume(self):
        from n22_model import refine

        a = dict(attr_id="110001", value_name="9-5", start=0, end=3, evidence="9.5")
        v = dict(attr_id="110012", min=9.5, max=9.5, start=0, end=3)
        self.assertEqual(refine("9.5", [a, v]), [a, v])
        g = dict(a, value_name="ГАЗель 33023", evidence="газель фермер")
        self.assertEqual(refine("газель фермер", [g]), [])
        self.assertEqual(refine("газель фермер 33023", [g]), [g])

    def test_qualifier(self):
        from n23_model import refine
        from unittest.mock import patch

        a = dict(attr_id="110001", value_name="Test", start=0, end=4, evidence="Test")
        with patch(
            "n23_model.model_index", return_value={"testprime": {"p": "Test Prime"}}
        ):
            self.assertEqual(refine("Test прайм", [a])[0]["value_id"], "p")
            self.assertEqual(refine("Test 2024", [a]), [a])
