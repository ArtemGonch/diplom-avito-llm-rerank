import importlib.util
import unittest
from pathlib import Path

spec = importlib.util.spec_from_file_location('n10_qwen', Path(__file__).parents[1] / 'scripts/avito/n10_qwen.py')
qwen = importlib.util.module_from_spec(spec)
spec.loader.exec_module(qwen)


class DecodeTest(unittest.TestCase):
    catalog = {('110000', 'ваз'): {'88': 'ВАЗ'}, ('110001', 'сомнительная'): {'90': 'а', '91': 'б'}}

    def test_strict_grounding(self):
        for raw in ['x', '[["110000","ВАЗ","нет"]]', '[["110000","88","ваз"]]',
                    '[["110001","сомнительная","ваз"]]', '[["110012","NaN","ваз"]]']:
            self.assertEqual(qwen.decode('ваз', raw, self.catalog)['status'], 'model_error', raw)
        self.assertEqual(qwen.decode('а', '[]', self.catalog)['status'], 'ok')

    def test_offsets_year_numeric_and_geo(self):
        row = qwen.decode('ваз до 2019 в москве', '[["110000","ВАЗ","ваз"],["164669","<=2019","до 2019"],["city","Москва","москве"]]', self.catalog)
        self.assertEqual(row['filters'][0]['value_id'], '88')
        self.assertEqual(row['filters'][1]['max'], 2019)
        self.assertIsNone(row['filters'][1]['min'])
        self.assertEqual(row['extra'][0]['start'], 14)

    def test_reversed_range_and_hallucinated_flag(self):
        for raw in ['[["price","500..200","500"]]', '[["used","maybe","500"]]']:
            self.assertEqual(qwen.decode('500', raw, self.catalog)['status'], 'model_error')

    def test_partial(self):
        row = qwen.decode('ваз 2019', '[["110000","ВАЗ","VAZ"],["110000","ВАЗ","ваз"],["164669","2019","2019"]]', self.catalog)
        self.assertEqual(row['status'], 'partial')
        self.assertEqual(len(row['filters']), 2)

    def test_catalog_exact(self):
        row = qwen.decode('москва', '[["110002","МСК","москва"]]', {('110002', 'мск'): {'1':'МСК'}})
        self.assertEqual(row['status'], 'model_error')

    def test_phone_masks_and_ordinals(self):
        for phrase in ('9111111111', '911 111-11-11', '911.111.11.11'):
            self.assertEqual(qwen.mask_phone('дорога ' + phrase), 'дорога [скрыто]')
        self.assertEqual(qwen.mask_phone('уаз 330365'), 'уаз 330365')

    def test_long_query_isolation(self):
        rows = [{'text': 'ваз'}, {'text': 'уаз'}, {'text': 'а'*2849}]
        self.assertEqual([len(x) for x in qwen.batches(rows, 128, True)], [2, 1])
        self.assertEqual([len(x) for x in qwen.batches(rows, 128, False)], [3])
