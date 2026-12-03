import random
import time
from agents.base import AgentAction, BaseAgent, SearchNode


class GreedyAgent(BaseAgent):
    def __init__(self, name="Greedy", seed=None):
        super().__init__(name=name)
        self.rng = random.Random(seed)

    def choose_action(self, board, rack, legal_moves, bag_remaining):
        start = time.perf_counter()

        if not legal_moves:
            ms = (time.perf_counter() - start) * 1000
            if bag_remaining >= 7 and rack:
                return AgentAction("EXCHANGE", exchange_tiles=self.rng.sample(rack, min(3, len(rack))), compute_time_ms=ms)
            return AgentAction("PASS", compute_time_ms=ms)

        # Find highest score and break ties randomly
        best_score = max(m.score for m in legal_moves)
        best_moves = [m for m in legal_moves if m.score == best_score]
        chosen = self.rng.choice(best_moves)

        # Show top 5 highest-scoring moves in the UI tree
        ranked = sorted(legal_moves, key=lambda m: m.score, reverse=True)
        shown_moves = [chosen] + [m for m in ranked if m is not chosen][:4]

        tree = [SearchNode(0, None, 0, "ROOT", 0, 0.0, "chosen")]
        for i, move in enumerate(shown_moves, start=1):
            status = "chosen" if move is chosen else "explored"
            tree.append(SearchNode(i, 0, 1, move.word, move.score, float(move.score), status))

        ms = (time.perf_counter() - start) * 1000
        return AgentAction("PLAY", move=chosen, candidates_evaluated=len(legal_moves), compute_time_ms=ms, search_tree=tree)