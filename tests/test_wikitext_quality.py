"""Run on the server: protect article boundaries and token-weighted metrics."""
import math
import unittest
from tools.wikitext_quality import articles, summarize


class WikiTextQualityTests(unittest.TestCase):
    def test_nested_headings_do_not_split_articles(self):
        lines = ['\n', ' = First article = \n', 'intro\n',
                 ' = = History = = \n', 'body\n', ' = Second article = \n', 'tail\n']
        result = list(articles(lines))
        self.assertEqual(len(result), 2)
        self.assertEqual(result[0], ('First article', ''.join(lines[1:5])))
        self.assertEqual(result[1][0], 'Second article')
        with self.assertRaises(ValueError):
            list(articles(['unattributed text\n']))

    def test_ppl_and_delta_are_weighted_by_target_tokens(self):
        rows = [{'context_tokens': 1024, 'method': 'uniform8', 'token_nll': [1.],
                 'token_delta_nll': [.1]},
                {'context_tokens': 1024, 'method': 'uniform8', 'token_nll': [3., 3., 3.],
                 'token_delta_nll': [.3, .3, .3]}]
        result = summarize(rows)[0]
        self.assertAlmostEqual(result['nll'], 2.5)
        self.assertAlmostEqual(result['delta_nll'], .25)
        self.assertAlmostEqual(result['ppl'], math.exp(2.5))
        self.assertAlmostEqual(result['ppl_ratio_to_raw'], math.exp(.25))


if __name__ == '__main__':
    unittest.main()
