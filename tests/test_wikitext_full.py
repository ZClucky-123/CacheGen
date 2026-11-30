"""Server-only checks for the expanded study's sampling and statistics."""
import unittest
import tempfile
from pathlib import Path
from tools.wikitext_full import window_positions, evaluation_bucket, aggregate, read_rows


class ExpandedStudyTests(unittest.TestCase):
    def test_interrupted_append_keeps_completed_rows(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'rows.jsonl'
            path.write_bytes(b'{"done": 1}\n{"unfinished":')
            self.assertEqual(read_rows(path, recover=True), [{'done': 1}])
            self.assertEqual(path.read_bytes(), b'{"done": 1}\n')
            self.assertEqual(path.with_suffix('.interrupted-tail').read_bytes(), b'{"unfinished":')

    def test_target_windows_are_disjoint_and_fit(self):
        self.assertEqual(window_positions(5632), [4096, 4608, 5120])
        self.assertEqual(window_positions(5631), [])
        positions = window_positions(20000)
        self.assertTrue(all(b-a >= 512 for a, b in zip(positions, positions[1:])))
        self.assertEqual(positions[-1]+512, 20000)

    def test_partition_uses_normalized_title(self):
        self.assertEqual(evaluation_bucket('  Example TITLE '), evaluation_bucket('example title'))

    def test_statistics_cluster_windows_by_article(self):
        rows = [{'article_id': a, 'context_tokens': 4096, 'method': 'uniform8',
                 'token_nll': [2., 2.], 'token_delta_nll': [.2, .2]}
                for a in (1, 2) for _ in range(3)]
        result = aggregate(rows, bootstrap=20)[0]
        self.assertEqual(result['articles'], 2)
        self.assertEqual(result['windows'], 6)
        self.assertAlmostEqual(result['delta_nll'], .2)
        for value in result['delta_nll_article_bootstrap_ci95']:
            self.assertAlmostEqual(value, .2)


if __name__ == '__main__':
    unittest.main()
