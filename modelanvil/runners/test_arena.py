from django.test import SimpleTestCase
from modelanvil.runners.arena import Battle, leaderboard


class ArenaLeaderboardTests(SimpleTestCase):
    def test_wins_ties_and_elo_rank_models(self):
        battles = [Battle('a', 'b', 'first', 1), Battle('a', 'b', 'first', 2), Battle('b', 'c', 'tie', 3), Battle('c', 'a', 'neither', 4)]
        result = leaderboard(battles, {'a': 'Alpha', 'b': 'Beta', 'c': 'Gamma'})
        rows = {row['model']: row for row in result['models']}
        self.assertEqual(result['votes'], 4)
        self.assertEqual([row['name'] for row in result['models']][0], 'Alpha')
        self.assertEqual((rows['a']['wins'], rows['a']['losses'], rows['a']['neither']), (2, 0, 1))
        self.assertEqual(rows['a']['win_rate'], round(2.5 / 3, 4))
        self.assertEqual(rows['b']['ties'], 1)
        self.assertGreater(rows['a']['rating'], 1000); self.assertLess(rows['b']['rating'], 1000)
        self.assertTrue(rows['a']['provisional'])
        self.assertEqual(rows['a']['head_to_head'][0], {'model': 'b', 'name': 'Beta', 'battles': 2, 'score': 1.0})

    def test_ratings_conserve_total_and_ignore_bad_rows(self):
        battles = [Battle('a', 'b', 'second', 2), Battle('a', 'a', 'first', 1), Battle('a', 'b', 'maybe', 3)]
        result = leaderboard(battles, {})
        self.assertEqual(result['votes'], 1)
        self.assertEqual(sum(row['rating'] for row in result['models']), 2000)
        self.assertEqual(result['models'][0]['model'], 'b')
        self.assertEqual(leaderboard([], {})['models'], [])
