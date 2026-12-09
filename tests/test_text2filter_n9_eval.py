import unittest

from src.avito_text2filter.n9_eval import (
    allocate_panel, assign_strata, compare, exact_count_interval, make_panel, sample_panel,
)


def field(name):
    return {"attr_id": "110001", "value_id": name, "start": 0, "end": 1, "evidence": "a"}


def row(uid, fields=(), **extra):
    return {"id": uid, "query": "a", "filters": list(fields), "unresolved": [], **extra}


def manifest(uid, stratum, probability=1, frequency=1):
    return {"id": uid, "query": "a", "split": "test",
            "study": {"stratum": stratum, "family_count": frequency, "probability": probability}}


class N9EvaluationTest(unittest.TestCase):
    def test_panel_excludes_connected_variants_and_is_repeatable(self):
        counts = {"лада веста": 50, "lada vesta": 10, "ваз красный": 10, "уаз": 2}
        panel = make_panel(counts, {"lada vesta"}, seed=15)
        self.assertEqual(panel, make_panel(dict(reversed(list(counts.items()))), {"лада веста"}, seed=15))
        self.assertEqual({row["query"] for row in panel}, {"уаз", "ваз красный"})
        self.assertEqual(sum(r["study"]["family_count"] for r in panel), 12)

    def test_strata_use_filter_values_and_allocate_without_replacement(self):
        panel = [manifest(str(i), "tail", frequency=i + 1) for i in range(10)]
        v3 = [row(str(i)) for i in range(10)]
        n8 = [row(str(i), [field("q")] if i < 4 else []) for i in range(10)]
        n9 = [row(str(i), [field("q")] if i < 2 else [], trace=i) for i in range(10)]
        assigned = assign_strata(panel, {"v3": v3, "n8": n8, "n9": n9})
        self.assertEqual([r["study"]["stratum"] for r in assigned],
                         ["tail:risk"] * 2 + ["tail:disagree"] * 2 + ["tail:equal"] * 6)
        design = allocate_panel(assigned, 6, minimum=1)
        sample = sample_panel(assigned, design, seed=2)
        self.assertEqual(len({r["id"] for r in sample}), 6)
        for record in sample:
            d = design[record["study"]["stratum"]]
            self.assertEqual(record["study"]["probability"], d["test"] / d["families"])

    def test_exact_finite_population_bounds_cover_zero_and_census(self):
        self.assertEqual(exact_count_interval(5, 5, 0), (0, 0))
        self.assertEqual(exact_count_interval(5, 5, 5), (5, 5))
        low, high = exact_count_interval(100, 50, 0)
        self.assertEqual(low, 0)
        self.assertGreater(high, 0)
        self.assertLess(high, 10)
        self.assertEqual(exact_count_interval(50, 0, 0), (0, 50))

    def test_clean_domain_and_census_with_zero_disagreements(self):
        uid = [str(n) for n in range(4)]
        panel = [manifest(i, "head:equal") for i in uid[:3]]
        panel.append(manifest(uid[3], "head:disagree", frequency=5))
        gold = [row(uid[0], [field("q")], intent="car"), row(uid[1], intent="car"),
                row(uid[2], intent="car"), row(uid[3], [field("q")], intent="parts")]
        v3 = [row(uid[0], [field("q")]), *[row(i) for i in uid[1:]]]
        n9 = [*v3[:-1], row(uid[3], [field("q")])]
        design = {"head:equal": {"families": 3, "test": 3},
                  "head:disagree": {"families": 1, "test": 1}}
        result = compare(gold, {"v3": v3, "n8": v3, "n9": n9}, panel, design, draws=15)
        self.assertEqual(result["clean"]["support"], 3)
        self.assertEqual(result["clean"]["models"]["n9"]["families"]["filter_recall"], 1)
        original = result["original"]["deltas_vs_v3"]["n9"]["families"]
        self.assertEqual(original["filter_recall"]["ci95"], [.5, .5])
        self.assertEqual(result["clean"]["false_apply_upper"], 0)

    def test_empty_risk_has_positive_bound_even_when_no_sampled_harm(self):
        design = {"head:equal": {"families": 60, "test": 60},
                  "tail:risk": {"families": 50, "test": 10}}
        panel = [manifest(str(i), "head:equal") for i in range(60)]
        panel += [manifest(str(i), "tail:risk", .2) for i in range(60, 70)]
        gold = [row(r["id"], intent="car") for r in panel[:60]]
        gold += [row(r["id"], [field("q")], intent="car") for r in panel[60:]]
        v3 = [row(r["id"]) for r in panel]
        n9 = [*v3[:60], *[row(r["id"], [field("q")]) for r in panel[60:]]]
        clean = compare(gold, {"v3": v3, "n8": v3, "n9": n9}, panel, design, draws=15)["clean"]
        observed = clean["deltas_vs_v3"]["n9"]["families"]["false_apply_on_empty"]
        self.assertEqual(observed["delta"], 0)
        self.assertIsNone(observed["ci95"])
        self.assertGreater(clean["false_apply_upper"], .01)
        self.assertFalse(clean["decision"]["checks"]["false_apply_on_empty"])

    def test_power_checks_empty_guard_in_joint_projection(self):
        from src.avito_text2filter.n9_eval import power_projection

        panel = [manifest(str(i), "tail", frequency=i + 1) for i in range(100)]
        v3 = [row(str(i)) for i in range(100)]
        n9 = [row(str(i), [field("q")] if i < 50 else []) for i in range(100)]
        gold = [row(str(i), [field("q")] if i < 50 else [], intent="car") for i in range(100)]
        arms = {"v3": v3, "n8": v3, "n9": n9}
        design = {"tail:risk": {"families": 80, "test": 20},
                  "tail:equal": {"families": 80, "test": 40}}
        projection = power_projection(gold, arms, panel, design, draws=15)
        self.assertIn("higher_empty_risk", projection["scenarios"])
        self.assertEqual(projection["joint_pass"], 0)
        self.assertEqual(projection["scenarios"]["expected"]["pass_by_metric"]["false_apply_on_empty"], 0)
