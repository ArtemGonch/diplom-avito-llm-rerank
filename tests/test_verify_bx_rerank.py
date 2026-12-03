import importlib.util
import json
from pathlib import Path
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "avito" / "verify_bx_rerank.py"
SPEC = importlib.util.spec_from_file_location("verify_bx_rerank", SCRIPT)
verification = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(verification)


@unittest.skipUnless(importlib.util.find_spec("duckdb") is not None, "DuckDB unavailable")
class VerifyRerankTests(unittest.TestCase):
    def test_requires_safe_unique_method_names(self):
        for methods in (["foo", "foo"], ['foo"'], []):
            with self.assertRaises(ValueError):
                verification.verify(None, None, methods)

    def test_reconciles_legal_permutation_and_rejects_moving_tail(self):
        import duckdb

        with tempfile.TemporaryDirectory() as name, duckdb.connect() as db:
            data = Path(name)
            # The supplied evaluator is a private delivery artifact. Use a minimal
            # fixture here and reconcile the real metrics against it separately.
            (data / "evaluate_notext.py").write_text(
                "def evaluate(candidates, configuration, predictions):\n"
                "    if not predictions.exists():\n"
                "        raise ValueError('Missing predictions')\n"
                "    return {'eligible_groups': 1}\n",
                encoding="utf-8",
            )
            (data / "notext-metrics.json").write_text(json.dumps({}), encoding="utf-8")
            db.execute("""
                COPY (SELECT 'g' AS serp_x, i AS source_row_index, -i AS baseline_score
                      FROM range(1,8) AS r(i)) TO ? (FORMAT PARQUET)
            """, [str(data / "test-candidates.parquet")])
            scores = data / "changed.parquet"
            db.execute("""
                COPY (SELECT i AS source_row_index,
                      CASE WHEN i=2 THEN 0 ELSE -i END AS valid,
                      CASE WHEN i=7 THEN 0 ELSE -i END AS invalid
                      FROM range(1,8) AS r(i)) TO ? (FORMAT PARQUET)
            """, [str(scores)])
            self.assertEqual(verification.verify(data, scores, ["valid"]),
                             {"valid": {"eligible_groups": 1}})
            with self.assertRaisesRegex(ValueError, "outside the top five"):
                verification.verify(data, scores, ["invalid"])


if __name__ == "__main__":
    unittest.main()
