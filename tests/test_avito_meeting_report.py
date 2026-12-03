import importlib.util
from pathlib import Path
import unittest


_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "avito" / "build_meeting_report.py"
_SPEC = importlib.util.spec_from_file_location("build_meeting_report", _SCRIPT)
report = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(report)


class MeetingReportTests(unittest.TestCase):
    def test_external_content_is_escaped_in_tables_and_examples(self):
        malicious = '<img src="local" onerror="bad()">'
        page = report.render({
            "updated": "02.12.2026",
            "sections": {"filters": {
                "tables": [{"title": "Сравнение", "columns": ["Метод"], "rows": [[malicious]]}],
                "examples": [{"title": "Пример", "items": [["Запрос", malicious]]}],
            }},
        })
        self.assertIn("&lt;img", page)
        self.assertNotIn(malicious, page)
        self.assertIn("Полный тест BX", page)
        self.assertIn("Данные готовятся", page)

    def test_missing_metric_is_a_dash(self):
        self.assertIn("<td>—</td>", report.render_table({
            "title": "Сравнение", "columns": ["NDCG"], "rows": [[None]],
        }))

    def test_wrong_table_shape_fails(self):
        with self.assertRaises(ValueError):
            report.render_table({"title": "Сравнение", "columns": ["NDCG"], "rows": [["x", "y"]]})
