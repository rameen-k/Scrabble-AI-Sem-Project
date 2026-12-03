"""
FILE PURPOSE:
Heuristic AI agent that balances immediate word score, remaining rack quality
(rack leave), and defensive bonus-square control (avoiding open TW/DW hooks).
"""

import random
import time
from agents.base import AgentAction, BaseAgent, SearchNode

# Value of keeping each tile in your rack for future turns
TILE_LEAVE_VALUES = {
    "?": 25.0,
    "S": 10.0,
    "E": 4.0,
    "R": 3.0,
    "T": 3.0,
    "N": 2.0,
    "L": 2.0,
    "A": 1.5,
    "I": 1.5,
    "O": 1.0,
    "D": 1.0,
    "U": -2.0,
    "W": -4.0,
    "V": -6.0,
    "Q": -12.0,
}

VOWELS = {"A", "E", "I", "O", "U"}


class HeuristicAgent(BaseAgent):
    def __init__(self, name="Heuristic", seed=None):
        super().__init__(name=name)
        self.rng = random.Random(seed)

    def get_remaining_rack(self, rack, move):
        """Returns the tiles left in 'rack' after playing 'move'."""
        leftover = list(rack)
        for _, _, letter, is_blank in move.placements:
            token = "?" if is_blank else letter.upper()
            if token in leftover:
                leftover.remove(token)
        return leftover

    def evaluate_move(self, board, rack, move, bag_remaining):
        """Scores a move using: immediate points + rack leave - open bonus risk."""
        # 1. Immediate Scrabble points
        score_part = float(move.score)

        # 2. Remaining rack quality (Rack Leave)
        leftover = self.get_remaining_rack(rack, move)
        rack_part = sum(TILE_LEAVE_VALUES.get(tile, 0.0) for tile in leftover)

        # Penalize duplicate tiles (e.g., holding two I's or two V's)
        for tile in set(leftover):
            count = leftover.count(tile)
            if count > 1:
                rack_part -= 4.0 * (count - 1)

        # Penalize holding Q without U
        if "Q" in leftover and "U" not in leftover:
            rack_part -= 10.0

        # Penalize all-vowel or all-consonant racks while tiles remain in the bag
        if bag_remaining > 0 and len(leftover) >= 2:
            non_blanks = [t for t in leftover if t != "?"]
            if non_blanks:
                vowel_count = sum(1 for t in non_blanks if t in VOWELS)
                if vowel_count == 0 or vowel_count == len(non_blanks):
                    rack_part -= 4.0

        # 3. Bonus-square control (penalize opening empty TW/DW squares next to placed tiles)
        danger_penalty = 0.0
        # Pre-fill with the move's own squares so we don't penalize bonus squares we just captured
        checked_squares = {(r, c) for r, c, _, _ in move.placements}

        for r, c, _, _ in move.placements:
            for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                nr, nc = r + dr, c + dc
                if (nr, nc) in checked_squares:
                    continue
                checked_squares.add((nr, nc))

                if board.in_bounds(nr, nc) and board.get_tile(nr, nc) is None:
                    bonus = board.get_bonus(nr, nc)
                    if bonus == "TW":
                        danger_penalty += 12.0
                    elif bonus == "DW":
                        danger_penalty += 6.0

        return score_part + rack_part - danger_penalty

    def choose_action(self, board, rack, legal_moves, bag_remaining):
        start = time.perf_counter()

        if not legal_moves:
            ms = (time.perf_counter() - start) * 1000.0
            if bag_remaining >= 7 and rack:
                return AgentAction(
                    action_type="EXCHANGE",
                    exchange_tiles=self.rng.sample(rack, min(3, len(rack))),
                    compute_time_ms=ms,
                )
            return AgentAction(action_type="PASS", compute_time_ms=ms)

        # Evaluate every legal move and sort highest eval first
        scored_moves = [
            (self.evaluate_move(board, rack, move, bag_remaining), move)
            for move in legal_moves
        ]
        scored_moves.sort(key=lambda pair: pair[0], reverse=True)

        best_eval = scored_moves[0][0]
        top_ties = [m for ev, m in scored_moves if abs(ev - best_eval) < 1e-6]
        chosen = self.rng.choice(top_ties)

        # Build 1-ply SearchNode tree for the UI visualizer
        shown = [(best_eval, chosen)] + [
            (ev, m) for ev, m in scored_moves if m is not chosen
        ][:4]

        tree = [SearchNode(0, None, 0, "ROOT", 0, 0.0, "chosen")]
        for idx, (ev, move) in enumerate(shown, start=1):
            status = "chosen" if move is chosen else "explored"
            tree.append(
                SearchNode(
                    node_id=idx,
                    parent_id=0,
                    depth=1,
                    word=move.word,
                    raw_score=move.score,
                    eval_score=round(ev, 2),
                    status=status,
                )
            )

        ms = (time.perf_counter() - start) * 1000.0
        return AgentAction(
            action_type="PLAY",
            move=chosen,
            candidates_evaluated=len(legal_moves),
            branches_pruned=0,
            compute_time_ms=ms,
            search_tree=tree,
        )