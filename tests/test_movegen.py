# tests/test_movegen.py
import unittest
from engine.board import Board
from engine.game import ScrabbleGame
from engine.lexicon import load_dictionary
from engine.movegen import find_all_moves


class TestMoveGenerator(unittest.TestCase):
    def test_dictionary_and_first_move(self):
        words, prefixes = load_dictionary("data/enable1.txt")
        self.assertGreater(len(words), 100000)

        board = Board()
        rack = ["C", "A", "T", "S", "E", "R", "D"]
        moves = find_all_moves(board, rack, words, prefixes)
        self.assertGreater(len(moves), 0)

        # Every first move must touch center square (7, 7)
        for move in moves:
            covers_center = False
            for r, c, _, _ in move.placements:
                if r == 7 and c == 7:
                    covers_center = True
            self.assertTrue(covers_center)

    def test_works_with_scrabble_game(self):
        words, prefixes = load_dictionary("data/enable1.txt")
        game = ScrabbleGame(seed=1)
        game.racks[0] = ["C", "A", "T", "S", "E", "R", "?"]

        moves = find_all_moves(game.board, game.racks[0], words, prefixes)
        self.assertGreater(len(moves), 0)

        # Play the first move inside Member 1's ScrabbleGame
        played = game.play_move(moves[0])
        self.assertGreater(played.score, 0)


if __name__ == "__main__":
    unittest.main()