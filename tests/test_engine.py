"""
FILE PURPOSE:
Automated unit tests for the core Scrabble engine.
Takes: No external inputs (run via 'python -m unittest discover -s tests').
Work: Verifies the 100-tile bag, bonus squares, stacked multipliers, cross-words,
      blank tiles, +50 bingos, direction checks, dictionary validation, board
      transposition, SimState cloning, endgame scoring, and 6-pass stalemates.
Returns: Pass/fail test report in the terminal.
"""

import unittest
from engine.board import Board, Move, PlacedTile
from engine.game import ScrabbleGame, SimState, calculate_move_score
from engine.tiles import TileBag


class TestScrabbleEngine(unittest.TestCase):
    def test_tile_bag_total_100_and_exchange(self):
        """Verifies the bag starts with 100 tiles and swaps tiles without changing total count."""
        bag = TileBag(seed=42)
        self.assertEqual(bag.remaining(), 100)
        drawn = bag.draw(7)
        self.assertEqual(len(drawn), 7)
        self.assertEqual(bag.remaining(), 93)

        swapped = bag.exchange(drawn[:3])
        self.assertEqual(len(swapped), 3)
        self.assertEqual(bag.remaining(), 93)

    def test_exchange_blocked_when_under_7_tiles(self):
        """Verifies exchanging tiles raises ValueError when fewer than 7 tiles remain in the bag."""
        bag = TileBag(seed=42)
        bag.draw(95)
        with self.assertRaises(ValueError):
            bag.exchange(['A'])

    def test_first_move_double_word_center(self):
        """Verifies Turn 1 on center (7, 7) doubles the word score."""
        game = ScrabbleGame(seed=1)
        game.racks[0] = ['C', 'A', 'T', 'S', 'E', 'R', 'D']
        move = Move("CAT", 7, 7, 'H', [(7, 7, 'C', False), (7, 8, 'A', False), (7, 9, 'T', False)])
        played = game.play_move(move)
        self.assertEqual(played.score, 10)
        self.assertEqual(calculate_move_score(Board(), move), 10)

    def test_blank_tile_scores_zero_and_bingo_bonus(self):
        """Verifies blank tiles score 0 points and using all 7 tiles adds the +50 Bingo bonus."""
        game = ScrabbleGame(seed=1)
        game.racks[0] = ['?', 'A', 'E', 'I', 'N', 'R', 'S']
        move = Move(
            "TAENIRS", 7, 4, 'H',
            [
                (7, 4, 'T', True), (7, 5, 'A', False), (7, 6, 'E', False),
                (7, 7, 'I', False), (7, 8, 'N', False), (7, 9, 'R', False), (7, 10, 'S', False),
            ],
        )
        played = game.play_move(move)
        self.assertEqual(played.score, 62)

    def test_simultaneous_main_and_perpendicular_cross_words(self):
        """Verifies main word and all perpendicular cross-words are scored together accurately."""
        game = ScrabbleGame(seed=1)
        game.racks[0] = ['C', 'A', 'T', 'B', 'D', 'E', 'F']
        game.play_move(Move("CAT", 7, 7, 'H', [(7, 7, 'C', False), (7, 8, 'A', False), (7, 9, 'T', False)]))

        game.racks[1] = ['D', 'O', 'B', 'E', 'F', 'G', 'H']
        played = game.play_move(Move("DO", 8, 7, 'H', [(8, 7, 'D', False), (8, 8, 'O', False)]))
        self.assertEqual(played.score, 12)
        self.assertEqual(played.cross_words, ["CD", "AO"])

    def test_stacked_triple_word_squares(self):
        """Verifies spanning two Triple Word squares multiplies the word score by 9."""
        game = ScrabbleGame(seed=1)
        game.board.grid[7][7] = PlacedTile('X', False)
        game.board.grid[0][1] = PlacedTile('A', False)
        game.racks[0] = ['B', 'C', 'D', 'E', 'F', 'G', 'H']
        move = Move(
            "BACDEFGH", 0, 0, 'H',
            [
                (0, 0, 'B', False), (0, 2, 'C', False), (0, 3, 'D', False),
                (0, 4, 'E', False), (0, 5, 'F', False), (0, 6, 'G', False), (0, 7, 'H', False),
            ],
        )
        played = game.play_move(move)
        self.assertEqual(played.score, 248)

    def test_direction_mismatch_rejected(self):
        """Verifies horizontal placements labeled direction='V' are rejected by validate_move."""
        game = ScrabbleGame(seed=1)
        game.racks[0] = ['C', 'A', 'T', 'S', 'E', 'R', 'D']
        bad_dir = Move("CAT", 7, 7, 'V', [(7, 7, 'C', False), (7, 8, 'A', False), (7, 9, 'T', False)])
        valid, reason = game.validate_move(0, bad_dir)
        self.assertFalse(valid)
        self.assertIn("direction", reason)

    def test_lexicon_rejects_invalid_human_words(self):
        """Verifies optional lexicon check blocks invalid words while allowing valid dictionary words."""
        mini_dict = {"CAT", "AT", "TO", "DO", "CD", "AO"}
        game = ScrabbleGame(seed=1, lexicon=mini_dict)
        game.racks[0] = ['X', 'Q', 'Z', 'C', 'A', 'T', 'S']

        valid_xqz, _ = game.validate_move(0, Move("XQZ", 7, 7, 'H', [(7, 7, 'X', False), (7, 8, 'Q', False), (7, 9, 'Z', False)]))
        self.assertFalse(valid_xqz)

        valid_cat, _ = game.validate_move(0, Move("CAT", 7, 7, 'H', [(7, 7, 'C', False), (7, 8, 'A', False), (7, 9, 'T', False)]))
        self.assertTrue(valid_cat)

    def test_board_transpose_and_sim_state(self):
        """Verifies Board.transpose() swaps coordinates and SimState clones without mutating original board."""
        board = Board()
        board.apply_move(Move("AT", 7, 7, 'H', [(7, 7, 'A', False), (7, 8, 'T', False)]))
        t_board = board.transpose()
        self.assertEqual(t_board.get_tile(7, 7).letter, 'A')
        self.assertEqual(t_board.get_tile(8, 7).letter, 'T')

        pool = SimState.unseen_tiles_from_game(board, ['C', 'A', 'R', 'S', 'E', 'T', 'O'])
        self.assertEqual(len(pool), 91)
        sim = SimState(board=board, my_rack=['C', 'A', 'R'], opp_rack=['D', 'O', 'G'], unseen_pool=pool)
        sim_copy = sim.clone()
        sim_copy.apply_move(Move("CAR", 6, 7, 'V', [(6, 7, 'C', False), (8, 7, 'R', False)]), is_my_turn=True)
        self.assertIsNone(board.get_tile(6, 7))

    def test_endgame_empty_rack_transfers_opponent_points(self):
        """Verifies emptying the final rack transfers the opponent's remaining tile points to the finisher."""
        game = ScrabbleGame(seed=1)
        game.bag.tiles = []
        game.racks[0] = ['A', 'T']
        game.racks[1] = ['Q', 'Z']
        game.play_move(Move("AT", 7, 7, 'H', [(7, 7, 'A', False), (7, 8, 'T', False)]))
        self.assertTrue(game.game_over)
        self.assertEqual(game.scores[0], 24)
        self.assertEqual(game.scores[1], -20)
        self.assertEqual(game.winner, 0)

    def test_six_consecutive_passes_ends_game(self):
        """Verifies 6 consecutive scoreless turns end the game and deduct leftover rack points."""
        game = ScrabbleGame(seed=1)
        game.racks[0] = ['A']
        game.racks[1] = ['B']
        for _ in range(6):
            game.pass_turn()
        self.assertTrue(game.game_over)
        self.assertEqual(game.scores[0], -1)
        self.assertEqual(game.scores[1], -3)
        self.assertEqual(game.winner, 0)


if __name__ == "__main__":
    unittest.main()