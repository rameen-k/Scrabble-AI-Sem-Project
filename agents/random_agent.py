import random
import time
from agents.base import AgentAction, BaseAgent, SearchNode


class RandomAgent(BaseAgent):
    def __init__(self, name="Random", seed=None):
        super().__init__(name=name)
        self.rng = random.Random(seed)

    def choose_action(self, board, rack, legal_moves, bag_remaining):
        start = time.perf_counter()

        # If no valid moves exist, exchange tiles or pass
        if not legal_moves:
            ms = (time.perf_counter() - start) * 1000
            if bag_remaining >= 7 and rack:
                return AgentAction("EXCHANGE", exchange_tiles=self.rng.sample(rack, min(3, len(rack))), compute_time_ms=ms)
            return AgentAction("PASS", compute_time_ms=ms)

        chosen = self.rng.choice(legal_moves)

        # Build simple 1-level tree for the UI visualizer
        tree = [SearchNode(0, None, 0, "ROOT", 0, 0.0, "chosen")]
        shown_moves = [chosen] + [m for m in legal_moves if m is not chosen][:4]

        for i, move in enumerate(shown_moves, start=1):
            status = "chosen" if move is chosen else "explored"
            tree.append(SearchNode(i, 0, 1, move.word, move.score, float(move.score), status))

        ms = (time.perf_counter() - start) * 1000
        return AgentAction("PLAY", move=chosen, candidates_evaluated=len(legal_moves), compute_time_ms=ms, search_tree=tree)