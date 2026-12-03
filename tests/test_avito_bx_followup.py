import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from avito_bx_experiment import pair_weights, row_features, short_orders


class BXFollowupTests(unittest.TestCase):
    def setUp(self):
        self.row = {
            "candidates": [
                {"item": 1, "baseline": 3.0, "brand": None},
                {"item": 2, "baseline": 2.0, "brand": None},
            ],
            "events": [{"item": 1, "days": 0.1}],
            "btc_activity": [{"item": 2, "days": 2, "count_1d": 0,
                              "count_7d": 2, "count_30d": 3}],
        }

    def test_feature_ablation_and_empty_history(self):
        control = row_features(self.row, "btc_control")
        repeats = row_features(self.row, "btc_repeat")
        recency = row_features(self.row, "btc_recency")
        self.assertEqual(control[:, 3].tolist(), [0., 1.])
        self.assertEqual(repeats[:, :6].tolist(), control.tolist())
        self.assertEqual(recency[:, :7].tolist(), repeats.tolist())
        self.assertGreater(recency[1, 8], 0)
        self.row["btc_activity"] = []
        self.assertEqual(short_orders(self.row, {"student_btc_control": [0] * 6})["student_btc_control"], [0, 1])

    def test_teacher_weight_is_fixed_fraction_of_fixed_total(self):
        for fraction in (0., .05, .15, .30, .50):
            weights = pair_weights(60, 12, fraction)
            self.assertAlmostEqual(sum(weights), 60)
            self.assertAlmostEqual(sum(weights[60:]), fraction * 60)
        with self.assertRaises(ValueError):
            pair_weights(60, 0, .30)

    def test_activity_time_boundaries_types_duplicates_and_guest(self):
        import duckdb
        from tempfile import TemporaryDirectory
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "avito"))
        from run_bx_rerank import build_btc_activity

        with TemporaryDirectory() as work, duckdb.connect() as db:
            db.execute("""
                CREATE TABLE serps AS SELECT
                    'test' AS split, 'known' AS serp_x, 10 AS external_user_id,
                    TIMESTAMP '2026-10-25 12:00' AS search_at,
                    TIMESTAMP '2026-10-18 12:00' AS history_from
                UNION ALL SELECT 'test', 'guest', 0,
                    TIMESTAMP '2026-10-25 12:00', TIMESTAMP '2026-10-18 12:00';
                CREATE TABLE events AS SELECT * FROM (VALUES
                    (1, 10, 2, TIMESTAMP '2026-10-25 11:00', 'btc', NULL),
                    (2, 10, 2, TIMESTAMP '2026-10-24 12:00', 'btc', 1),
                    (3, 10, 2, TIMESTAMP '2026-10-18 12:00', 'btc', 1),
                    (4, 10, 2, TIMESTAMP '2026-10-18 11:59', 'btc', 1),
                    (5, 10, 2, TIMESTAMP '2026-10-25 12:00', 'btc', 1),
                    (6, 10, 2, TIMESTAMP '2026-10-25 10:00', 'contact', 1),
                    (7, 10, 2, TIMESTAMP '2026-10-25 10:00', 'dtb', 1),
                    (8, 0, 2, TIMESTAMP '2026-10-25 10:00', 'btc', 1)
                ) AS e(event_id, user_id, item_id, event_at, interaction_type, snapshot_id);
                CREATE TABLE snapshots AS SELECT 1 AS snapshot_id, 2 AS item_id, 100 AS attr_price,
                    TIMESTAMP '2026-10-01' AS price_at, TIMESTAMP '2026-10-01' AS price_loaded_at;
            """)
            output = Path(work) / "activity.parquet"
            build_btc_activity(db, output)
            group, activity = db.from_parquet(str(output)).project("serp_x, btc_activity").fetchall()[0]
            self.assertEqual(group, "known")
            self.assertEqual(len(activity), 1)
            event = activity[0]
            self.assertEqual((event["count_1d"], event["count_7d"], event["count_30d"]), (2, 3, 3))
            self.assertAlmostEqual(event["days"], 1 / 24)
            self.assertIsNone(event["strict_price"])
            db.execute("INSERT INTO events SELECT * FROM events WHERE event_id = 1")
            with self.assertRaisesRegex(ValueError, "unique nonnull BTC event IDs"):
                build_btc_activity(db, output)

    def test_reconciles_values_and_denominators(self):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "avito"))
        from verify_bx_rerank import reconcile

        local = {"metrics": {"target": {"eligible": 2, "baseline": .5,
                                         "variants": {"model": {"ndcg": .6}}}}}
        produced = {"eligible_groups": 2, "baseline": .5, "experiment": .6}
        summaries = {"model": {"NDCG_b0.8(target)": produced}}
        self.assertEqual(reconcile(local, summaries)["pairs"], 1)
        produced["eligible_groups"] = 3
        with self.assertRaisesRegex(ValueError, "denominator"):
            reconcile(local, summaries)
        produced["eligible_groups"] = 2
        produced["experiment"] = .7
        with self.assertRaisesRegex(ValueError, "metric mismatch"):
            reconcile(local, summaries)
