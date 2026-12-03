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

    def test_error_rows_are_searchable_and_escaped(self):
        page = report.render({
            "updated": "03.12.2026",
            "sections": {"errors": {"errors": {
                "columns": ["Запрос"],
                "rows": [{"kinds": ["generator", "extra"], "cells": ["<необработанный>"]}],
            }}},
        })
        self.assertIn('href="#errors"', page)
        self.assertIn('data-kinds="generator extra"', page)
        self.assertIn("&lt;необработанный&gt;", page)
        self.assertNotIn("<необработанный>", page)

    def test_empty_reference_section_renders_custom_filter_options(self):
        page = report.render({
            "updated": "03.12.2026",
            "sections": {"no-filters": {"errors": {
                "options": [("", "Все запросы"), ("hidden", "Есть скрытое пожелание")],
                "columns": ["Запрос"],
                "rows": [{"kinds": ["empty", "hidden"], "cells": ["без ДТП"]}],
            }}},
        })
        self.assertIn('href="#no-filters"', page)
        self.assertIn('<option value="">Все запросы</option>', page)
        self.assertIn('data-kinds="empty hidden"', page)

    def test_wrong_table_shape_fails(self):
        with self.assertRaises(ValueError):
            report.render_table({"title": "Сравнение", "columns": ["NDCG"], "rows": [["x", "y"]]})
