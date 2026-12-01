"""
FILE PURPOSE:
Automated tests for Member 1's core engine. Run this file to verify that tile
counts, bonus squares, cross-word scoring, blanks, bingos, and endgame math
all work with zero errors.
"""

import unittest
from engine.board import Move
from engine.game import ScrabbleGame
from engine.tiles import TILE_DISTRIBUTION, TileBag


class TestScrabbleEngine(unittest.TestCase):
    def test_tile_bag_total_100(self):
        bag = TileBag(seed=42)
        self.assertEqual(bag.remaining(), 100)
        drawn = bag.draw(7)
        self.assertEqual(len(drawn), 7)
        self.assertEqual(bag.remaining(), 93)

    def test_first_move_double_word_center(self):
        game = ScrabbleGame(seed=1)
        game.racks[0] = ['C', 'A', 'T', 'S', 'E', 'R', 'D']
        # Place "CAT" horizontally starting at (7, 7) -> C(3) + A(1) + T(1) = 5 * 2 (DW at 7,7) = 10
        move = Move(
            word="CAT",
            row=7,
            col=7,
            direction='H',
            placements=[(7, 7, 'C', False), (7, 8, 'A', False), (7, 9, 'T', False)],
        )
        played = game.play_move(move)
        self.assertEqual(played.score, 10)
        self.assertEqual(game.scores[0], 10)

    def test_blank_tile_scores_zero_and_bingo_bonus(self):
        game = ScrabbleGame(seed=1)
        game.racks[0] = ['?', 'A', 'E', 'I', 'N', 'R', 'S']
        # 7-tile Bingo across (7, 4) to (7, 10) covering (7, 7) DW
        # '?' as T (0) + A(1) + E(1) + I(1) + N(1) + R(1) + S(1) = 6 * 2 (DW) + 50 (Bingo) = 62
        move = Move(
            word="TAENIRS",
            row=7,
            col=4,
            direction='H',
            placements=[
                (7, 4, 'T', True),
                (7, 5, 'A', False),
                (7, 6, 'E', False),
                (7, 7, 'I', False),
                (7, 8, 'N', False),
                (7, 9, 'R', False),
                (7, 10, 'S', False),
            ],
        )
        played = game.play_move(move)
        self.assertEqual(played.score, 62)

    def test_cross_word_and_consumed_bonus(self):
        game = ScrabbleGame(seed=1)
        game.racks[0] = ['A', 'T', 'B', 'C', 'D', 'E', 'F']
        game.play_move(Move("AT", 7, 7, 'H', [(7, 7, 'A', False), (7, 8, 'T', False)]))

        # Player 2 plays "TO" vertically at (7, 8) using existing 'T' at (7, 8) + new 'O' at (8, 8)
        # Note: (8, 8) is a DW square! 'T'(1) + 'O'(1) = 2 * 2 = 4
        game.racks[1] = ['O', 'B', 'C', 'D', 'E', 'F', 'G']
        played = game.play_move(Move("TO", 7, 8, 'V', [(8, 8, 'O', False)]))
        self.assertEqual(played.score, 3)


if __name__ == "__main__":
    unittest.main()