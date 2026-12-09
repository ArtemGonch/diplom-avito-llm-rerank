import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from avito_text2filter import Catalog
from avito_text2filter.n8_linker import CAP, IdentityIndex
from avito_text2filter.n9 import augment, collect_aliases, exact_alias_proposals, fit_gate, training_examples


MAKE, MODEL = "110000", "110001"


def field(query, evidence, attr, value, name):
    start = query.index(evidence)
    return {"start": start, "end": start + len(evidence), "evidence": evidence,
            "attr_id": attr, "attr_name": attr, "value_id": value, "value_name": name}


def prediction(query, *filters, unresolved=()):
    return {"query": query, "filters": list(filters), "unresolved": list(unresolved)}


class SafeAdditionalFilterTest(unittest.TestCase):
    def setUp(self):
        fields = [(MAKE, "1", "Audi"), (MODEL, "2", "A3"), (MODEL, "3", "A4"),
                  (MAKE, "4", "Toyota"), (MODEL, "5", "Corolla"), (MODEL, "330365", "M35")]
        self.rows = [dict(zip(("attribute_id", "value_id", "value_name"), row)) |
                     {"attribute_name": row[0]} for row in fields]
        self.catalog = Catalog(self.rows)
        self.index = IdentityIndex(self.catalog, self.rows)

    def test_existing_filter_and_evidence_are_preserved(self):
        query = "Audi A3 и A4"
        make = field(query, "Audi", MAKE, "1", "Audi")
        model = field(query, "A3", MODEL, "2", "A3")
        base = prediction(query, make, model)
        result, trace = augment(base, prediction(query, field(query, "A4", MODEL, "3", "A4")), self.catalog)
        self.assertEqual(result, base)
        self.assertEqual(trace[0]["reason"], "occupied_attribute")

    def test_rules_protect_existing_fragment(self):
        query = "Audi"
        base = prediction(query, field(query, "Audi", MAKE, "1", "Audi"))
        other = prediction(query, field(query, "Audi", MODEL, "2", "A3"))
        self.assertEqual(augment(base, other, self.catalog)[0], base)
        self.assertEqual(len(augment(base, other, self.catalog, rules=False)[0]["filters"]), 2)

    def test_conflicting_parents_and_bare_ids_are_declined(self):
        query = "Toyota A4"
        base = prediction(query, field(query, "Toyota", MAKE, "4", "Toyota"))
        other = prediction(query, field(query, "A4", MODEL, "3", "A4"))
        self.assertEqual(augment(base, other, self.catalog)[1][0]["reason"], "parent_conflict")
        query = "330365"
        base = prediction(query)
        self.assertEqual(augment(base, prediction(query, field(query, query, MODEL, "330365", "M35")),
                                 self.catalog)[0], base)

    def test_rejected_make_proposal_cannot_override_the_v3_make(self):
        query = "Audi Toyota Corolla"
        audi = field(query, "Audi", MAKE, "1", "Audi")
        toyota = field(query, "Toyota", MAKE, "4", "Toyota")
        model = field(query, "Corolla", MODEL, "5", "Corolla")
        base = prediction(query, audi)
        result, trace = augment(base, prediction(query, toyota, model), self.catalog,
                                proposals=[audi, toyota, model])
        self.assertEqual(result, base)
        self.assertIn("parent_conflict", [event["reason"] for event in trace])

    def test_control_respects_numeric_evidence_in_schema(self):
        query = "2018"
        year = dict(field(query, query, "110010", "2018", "2018"), min=2018, max=2018)
        del year["value_id"]
        base = prediction(query, year)
        other = prediction(query, field(query, query, MODEL, "2", "A3"))
        self.assertEqual(augment(base, other, self.catalog, rules=False)[0], base)

    def test_parts_and_negations_do_not_add_identity(self):
        for query in ("диски на Audi A3", "не Audi A3", "Audi моторс"):
            with self.subTest(query=query):
                base = prediction(query)
                other = prediction(query, field(query, "Audi", MAKE, "1", "Audi"))
                self.assertEqual(augment(base, other, self.catalog)[0], base)

    def test_adopt_evidence_without_stale_abstention(self):
        query = "Toyota Corolla цвет"
        span = {"evidence": "Corolla цвет", "start": 7, "end": len(query), "reason": "unrecognized"}
        base = prediction(query, field(query, "Toyota", MAKE, "4", "Toyota"), unresolved=[span])
        correct = field(query, "Corolla", MODEL, "5", "Corolla")
        result, trace = augment(base, prediction(query, correct), self.catalog)
        self.assertEqual(result["filters"], [base["filters"][0], correct])
        self.assertEqual([r["evidence"] for r in result["unresolved"]], ["цвет"])
        self.assertEqual(trace[0]["reason"], "accepted")
        self.assertEqual(augment(result, prediction(query, correct), self.catalog)[0], result)

    def test_partial_model_abstention_preserves_unexplained_text(self):
        query = "хочу Corolla цвет"
        span = {"evidence": query, "start": 0, "end": len(query), "reason": "model_abstained"}
        correct = field(query, "Corolla", MODEL, "5", "Corolla")
        result, _ = augment(prediction(query, unresolved=[span]), prediction(query, correct), self.catalog)
        self.assertEqual([(r["evidence"], r["reason"]) for r in result["unresolved"]],
                         [("хочу", "model_abstained"), ("цвет", "model_abstained")])

    def test_aliases_require_distinct_families_exact_spelling_and_remaining_budget(self):
        queries = ["Toyota королыч", "Toyota королыч зелёная"]
        rows = [prediction(q, field(q, "королыч", MODEL, "5", "Corolla")) for q in queries]
        self.assertEqual(collect_aliases(rows, self.index, dict.fromkeys(queries, "family")), {})
        aliases = collect_aliases(rows, self.index, dict(zip(queries, queries)))
        self.assertEqual(len(aliases), 1)
        query = queries[0]
        self.assertEqual([r["value_id"] for r in exact_alias_proposals(
            query, prediction(query), [], self.index, aliases)], ["5"])
        self.assertEqual(exact_alias_proposals("Toyota королычч", prediction("Toyota королычч"),
                                              [], self.index, aliases), [])
        options = [field(query, "Toyota", MAKE, str(k), "Toyota") for k in range(CAP)]
        self.assertEqual(exact_alias_proposals(query, prediction(query), options, self.index, aliases),
                         options)

    def test_gate_learns_blind_confirmed_and_rejected_pairs(self):
        query = "Toyota Corolla"
        base = prediction(query, field(query, "Toyota", MAKE, "4", "Toyota"))
        match = field(query, "Corolla", MODEL, "5", "Corolla")
        candidate = prediction(query, match)
        positive = training_examples(base, candidate, candidate, self.catalog)
        negative = training_examples(base, candidate, prediction(query), self.catalog)
        self.assertEqual([positive[0][1], negative[0][1]], [1, 0])
        self.assertIsNone(fit_gate(positive))
        gate = fit_gate(positive + negative)
        self.assertEqual(augment(base, candidate, self.catalog, gate=gate, threshold=.99)[0], base)


if __name__ == "__main__":
    unittest.main()
