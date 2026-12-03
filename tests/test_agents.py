import unittest
from agents.greedy_agent import GreedyAgent
from agents.random_agent import RandomAgent
from engine.board import Board, Move


class TestBasicAgents(unittest.TestCase):
    def setUp(self):
        self.board = Board()
        self.rack = ["C", "A", "T", "S", "Z", "P", "?"]
        self.sample_moves = [
            Move("AT", 7, 7, "H", [(7, 7, "A", False), (7, 8, "T", False)], score=4, cross_words=[]),
            Move("CAT", 7, 6, "H", [(7, 6, "C", False), (7, 7, "A", False), (7, 8, "T", False)], score=10, cross_words=[]),
            Move("ZAP", 7, 7, "V", [(7, 7, "Z", False), (8, 7, "A", False), (9, 7, "P", False)], score=28, cross_words=[]),
            Move("CATS", 7, 6, "H", [(7, 6, "C", False), (7, 7, "A", False), (7, 8, "T", False), (7, 9, "S", False)], score=12, cross_words=[]),
        ]

    def test_random_agent_plays_valid_move_and_builds_tree(self):
        agent = RandomAgent(seed=42)
        action = agent.choose_action(self.board, self.rack, self.sample_moves, bag_remaining=80)
        self.assertEqual(action.action_type, "PLAY")
        self.assertIn(action.move, self.sample_moves)
        self.assertEqual(action.candidates_evaluated, len(self.sample_moves))
        self.assertEqual(action.search_tree[0].word, "ROOT")

    def test_greedy_agent_picks_highest_score(self):
        agent = GreedyAgent(seed=42)
        action = agent.choose_action(self.board, self.rack, self.sample_moves, bag_remaining=80)
        self.assertEqual(action.action_type, "PLAY")
        self.assertEqual(action.move.word, "ZAP")
        self.assertEqual(action.move.score, 28)
        chosen_nodes = [n for n in action.search_tree if n.depth == 1 and n.status == "chosen"]
        self.assertEqual(len(chosen_nodes), 1)
        self.assertEqual(chosen_nodes[0].word, "ZAP")

    def test_agents_exchange_or_pass_when_no_moves(self):
        for agent in (RandomAgent(seed=1), GreedyAgent(seed=1)):
            action_exchange = agent.choose_action(self.board, self.rack, [], bag_remaining=20)
            self.assertEqual(action_exchange.action_type, "EXCHANGE")

            action_pass = agent.choose_action(self.board, self.rack, [], bag_remaining=3)
            self.assertEqual(action_pass.action_type, "PASS")

    def test_heuristic_prefers_keeping_s_and_blank_over_tiny_point_gain(self):
        from agents.heuristic_agent import HeuristicAgent

        agent = HeuristicAgent(seed=42)
        rack = ["C", "A", "T", "S", "?", "D", "O"]
        # "CAT" scores 10 and keeps 'S' and '?' (+35 leave value)
        # "CATS" scores 12 (+2 raw pts) but wastes the 'S'
        moves = [
            Move("CAT", 7, 7, "H", [(7, 7, "C", False), (7, 8, "A", False), (7, 9, "T", False)], score=10),
            Move("CATS", 7, 7, "H", [(7, 7, "C", False), (7, 8, "A", False), (7, 9, "T", False), (7, 10, "S", False)], score=12),
        ]
        action = agent.choose_action(self.board, rack, moves, bag_remaining=70)
        self.assertEqual(action.move.word, "CAT")

    def test_heuristic_avoids_opening_triple_word_square(self):
        from agents.heuristic_agent import HeuristicAgent

        agent = HeuristicAgent(seed=42)
        rack = ["A", "T", "E", "R", "N", "L", "D"]
        # Move 1 sits at (0, 6), right next to the (0, 7) Triple Word square!
        risky_move = Move("AT", 0, 5, "H", [(0, 5, "A", False), (0, 6, "T", False)], score=10)
        # Move 2 sits safely in the middle away from TW/DW squares
        safe_move = Move("AT", 7, 6, "H", [(7, 6, "A", False), (7, 7, "T", False)], score=9)

        action = agent.choose_action(self.board, rack, [risky_move, safe_move], bag_remaining=70)
        self.assertEqual(action.move, safe_move)


if __name__ == "__main__":
    unittest.main()