"""
FILE PURPOSE:
Comprehensive automated test suite for core Scrabble engine.
Verifies all official rules and edge cases: bonus squares, stacked multipliers,
cross-words, blanks, +50 bingos, endgame scoring, stalemates, and illegal moves.
"""

import unittest
from engine.board import Move
from engine.game import ScrabbleGame
from engine.tiles import TileBag


class TestScrabbleEngine(unittest.TestCase):
    def test_tile_bag_total_100_and_exchange(self):
        bag = TileBag(seed=42)
        self.assertEqual(bag.remaining(), 100)
        drawn = bag.draw(7)
        self.assertEqual(len(drawn), 7)
        self.assertEqual(bag.remaining(), 93)

        swapped = bag.exchange(drawn[:3])
        self.assertEqual(len(swapped), 3)
        self.assertEqual(bag.remaining(), 93)

    def test_exchange_blocked_when_under_7_tiles(self):
        bag = TileBag(seed=42)
        bag.draw(95)  # Only 5 left
        with self.assertRaises(ValueError):
            bag.exchange(['A'])

    def test_first_move_double_word_center(self):
        game = ScrabbleGame(seed=1)
        game.racks[0] = ['C', 'A', 'T', 'S', 'E', 'R', 'D']
        # C(3) + A(1) + T(1) = 5 * 2 (DW at 7,7) = 10
        move = Move("CAT", 7, 7, 'H', [(7, 7, 'C', False), (7, 8, 'A', False), (7, 9, 'T', False)])
        played = game.play_move(move)
        self.assertEqual(played.score, 10)

    def test_blank_tile_scores_zero_and_bingo_bonus(self):
        game = ScrabbleGame(seed=1)
        game.racks[0] = ['?', 'A', 'E', 'I', 'N', 'R', 'S']
        # '?' as T (0) + A(1) + E(1) + I(1) + N(1) + R(1) + S(1) = 6 * 2 (DW at 7,7) + 50 = 62
        move = Move(
            "TAENIRS", 7, 4, 'H',
            [
                (7, 4, 'T', True), (7, 5, 'A', False), (7, 6, 'E', False),
                (7, 7, 'I', False), (7, 8, 'N', False), (7, 9, 'R', False), (7, 10, 'S', False),
            ],
        )
        played = game.play_move(move)
        self.assertEqual(played.score, 62)

    def test_cross_word_and_bonus_square_on_new_tile(self):
        game = ScrabbleGame(seed=1)
        game.racks[0] = ['A', 'T', 'B', 'C', 'D', 'E', 'F']
        game.play_move(Move("AT", 7, 7, 'H', [(7, 7, 'A', False), (7, 8, 'T', False)]))

        # Player 2 plays "TO" vertically at (7, 8) using existing 'T' + new 'O' on (8, 8) DL
        # T(1) + O(1 * 2 DL) = 3
        game.racks[1] = ['O', 'B', 'C', 'D', 'E', 'F', 'G']
        played = game.play_move(Move("TO", 7, 8, 'V', [(8, 8, 'O', False)]))
        self.assertEqual(played.score, 3)
        self.assertEqual(played.cross_words, [])

    def test_simultaneous_main_and_perpendicular_cross_words(self):
        game = ScrabbleGame(seed=1)
        game.racks[0] = ['C', 'A', 'T', 'B', 'D', 'E', 'F']
        game.play_move(Move("CAT", 7, 7, 'H', [(7, 7, 'C', False), (7, 8, 'A', False), (7, 9, 'T', False)]))

        # Player 2 plays "DO" horizontally at (8, 7) -> forms main word "DO" AND two cross-words: "CD" and "AO"
        # Main "DO": D(2) + O(1*2 DL at 8,8) = 4
        # Cross "CD": C(3) + D(2) = 5  (7,7 DW was already consumed on turn 1)
        # Cross "AO": A(1) + O(1*2 DL at 8,8) = 3
        # Total = 12
        game.racks[1] = ['D', 'O', 'B', 'E', 'F', 'G', 'H']
        played = game.play_move(Move("DO", 8, 7, 'H', [(8, 7, 'D', False), (8, 8, 'O', False)]))
        self.assertEqual(played.score, 12)
        self.assertEqual(played.cross_words, ["CD", "AO"])

    def test_stacked_triple_word_squares(self):
        from engine.board import PlacedTile
        game = ScrabbleGame(seed=1)
        # Mark center (7, 7) as occupied so Turn 1 center rule is satisfied, and place 'A' at (0, 1)
        game.board.grid[7][7] = PlacedTile('X', False)
        game.board.grid[0][1] = PlacedTile('A', False)

        game.racks[0] = ['B', 'C', 'D', 'E', 'F', 'G', 'H']
        # Place 7 tiles across (0,0), (0,2), (0,3 DL), (0,4), (0,5), (0,6), (0,7 TW)
        # B(3) + A(1) + C(3) + D(2*2 DL=4) + E(1) + F(4) + G(2) + H(4) = 22
        # Multiplied by TW (0,0) * 3 and TW (0,7) * 3 = 22 * 9 = 198 + 50 bingo = 248
        move = Move(
            "BACDEFGH", 0, 0, 'H',
            [
                (0, 0, 'B', False), (0, 2, 'C', False), (0, 3, 'D', False),
                (0, 4, 'E', False), (0, 5, 'F', False), (0, 6, 'G', False), (0, 7, 'H', False),
            ],
        )
        played = game.play_move(move)
        self.assertEqual(played.score, 248)

        
    def test_endgame_empty_rack_transfers_opponent_points(self):
        game = ScrabbleGame(seed=1)
        game.bag.tiles = []  # Empty bag
        game.racks[0] = ['A', 'T']
        game.racks[1] = ['Q', 'Z']  # 10 + 10 = 20 points left on opponent's rack

        # Player 0 plays "AT" on center (7,7) -> (1 + 1) * 2 = 4 points
        # Endgame: Player 0 gets +20 from Player 1; Player 1 loses 20 -> P0=24, P1=-20
        game.play_move(Move("AT", 7, 7, 'H', [(7, 7, 'A', False), (7, 8, 'T', False)]))
        self.assertTrue(game.game_over)
        self.assertEqual(game.scores[0], 24)
        self.assertEqual(game.scores[1], -20)
        self.assertEqual(game.winner, 0)

    def test_six_consecutive_passes_ends_game(self):
        game = ScrabbleGame(seed=1)
        game.racks[0] = ['A']  # 1 pt
        game.racks[1] = ['B']  # 3 pts
        for _ in range(6):
            game.pass_turn()
        self.assertTrue(game.game_over)
        self.assertEqual(game.scores[0], -1)
        self.assertEqual(game.scores[1], -3)
        self.assertEqual(game.winner, 0)

    def test_illegal_moves_rejected(self):
        game = ScrabbleGame(seed=1)
        game.racks[0] = ['C', 'A', 'T', 'S', 'E', 'R', 'D']

        # 1. First move missing center square (7, 7)
        valid, _ = game.validate_move(0, Move("CAT", 0, 0, 'H', [(0, 0, 'C', False), (0, 1, 'A', False), (0, 2, 'T', False)]))
        self.assertFalse(valid)

        # 2. Gap between placed tiles
        valid, _ = game.validate_move(0, Move("CT", 7, 7, 'H', [(7, 7, 'C', False), (7, 9, 'T', False)]))
        self.assertFalse(valid)

        # 3. Letter not on rack
        valid, _ = game.validate_move(0, Move("ZAP", 7, 7, 'H', [(7, 7, 'Z', False), (7, 8, 'A', False), (7, 9, 'P', False)]))
        self.assertFalse(valid)


if __name__ == "__main__":
    unittest.main()