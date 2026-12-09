"""
FILE PURPOSE:
Heuristic AI agent that balances immediate word score, remaining rack quality
(rack leave), and defensive bonus-square control (avoiding open TW/DW hooks).

Changes from the first version:
  - Leave table is centred near zero (average tile ~0) so the agent is no longer
    rewarded just for keeping many tiles. Most tiles used to be positive, which
    biased it toward short plays over turning its rack over.
  - Every letter has a value (C, F, G, H, J, K, M, P, X, Y, Z used to count as 0).
  - Vowel/consonant balance is graded instead of all-or-nothing.
  - Endgame (empty bag): leave is replaced by a penalty for tile points still held.
  - Danger penalty is smaller and scaled by a weight.
  - LEAVE_WEIGHT / DANGER_WEIGHT / ENDGAME_WEIGHT are easy to tune.

The leave values are approximate, in the usual shape for English Scrabble
(blank and S high, Q/V/J/U/W low). They are a starting point to tune by self-play.
"""

import math
import random
import time
from agents.base import AgentAction, BaseAgent, SearchNode

# Value of keeping each tile in your rack for future turns (approximate, centred near 0)
TILE_LEAVE_VALUES = {
    "?": 25.0,
    "S": 8.0,
    "Z": 5.0,
    "X": 3.0,
    "R": 1.5,
    "H": 1.0,
    "E": 0.5,
    "D": 0.5,
    "C": 0.5,
    "M": 0.5,
    "T": 0.0,
    "N": 0.0,
    "L": 0.0,
    "P": -0.5,
    "A": -0.5,
    "Y": -1.0,
    "O": -1.5,
    "I": -1.5,
    "G": -2.0,
    "B": -2.0,
    "F": -2.0,
    "K": -2.0,
    "J": -2.5,
    "W": -3.0,
    "U": -3.5,
    "V": -5.5,
    "Q": -7.5,
}

# Standard English tile point values (used only for the endgame term)
TILE_POINTS = {
    "?": 0, "A": 1, "B": 3, "C": 3, "D": 2, "E": 1, "F": 4, "G": 2, "H": 4,
    "I": 1, "J": 8, "K": 5, "L": 1, "M": 3, "N": 1, "O": 1, "P": 3, "Q": 10,
    "R": 1, "S": 1, "T": 1, "U": 1, "V": 4, "W": 4, "X": 8, "Y": 4, "Z": 10,
}

VOWELS = {"A", "E", "I", "O", "U"}

# Tunable weights
LEAVE_WEIGHT = 1.0      # multiplier on the whole leave term while the bag has tiles
DANGER_WEIGHT = 1.0     # multiplier on the open-bonus-square penalty
ENDGAME_WEIGHT = 1.0    # multiplier on points of tiles still held when the bag is empty
GO_OUT_BONUS = 8.0      # rough bonus for emptying the rack with an empty bag

TW_RISK = 5.0           # expected cost of leaving a TW square reachable
DW_RISK = 2.0           # expected cost of leaving a DW square reachable


class HeuristicAgent(BaseAgent):
    def __init__(
        self,
        name="Heuristic",
        seed=None,
        leave_weight=LEAVE_WEIGHT,
        danger_weight=DANGER_WEIGHT,
        endgame_weight=ENDGAME_WEIGHT,
    ):
        super().__init__(name=name)
        self.rng = random.Random(seed)
        self.leave_weight = leave_weight
        self.danger_weight = danger_weight
        self.endgame_weight = endgame_weight

    def get_remaining_rack(self, rack, move):
        """Returns the tiles left in 'rack' after playing 'move'."""
        leftover = list(rack)
        for _, _, letter, is_blank in move.placements:
            token = "?" if is_blank else letter.upper()
            if token in leftover:
                leftover.remove(token)
        return leftover

    def _leave_value(self, leftover, bag_remaining):
        """Quality of the tiles kept for the next turn."""
        if not leftover:
            return 0.0

        value = sum(TILE_LEAVE_VALUES.get(tile, 0.0) for tile in leftover)

        # Duplicate tiles: small penalty, none for S or blank, softer for E
        for tile in set(leftover):
            count = leftover.count(tile)
            if count > 1 and tile not in ("S", "?"):
                per_extra = 1.5 if tile == "E" else (3.0 if tile in VOWELS else 2.0)
                value -= per_extra * (count - 1)

        # Q without U or a blank is very hard to play
        if "Q" in leftover and "U" not in leftover and "?" not in leftover:
            value -= 6.0

        # Graded vowel/consonant balance while tiles remain in the bag
        if bag_remaining > 0:
            non_blanks = [t for t in leftover if t != "?"]
            n = len(non_blanks)
            if n >= 3:
                vowels = sum(1 for t in non_blanks if t in VOWELS)
                if vowels == 0 or vowels == n:
                    value -= 5.0
                else:
                    high = math.ceil(0.6 * n)
                    low = math.floor(0.25 * n)
                    if vowels > high:
                        value -= 2.5 * (vowels - high)
                    elif vowels < low:
                        value -= 2.5 * (low - vowels)

        return value

    def _danger_penalty(self, board, move):
        """Penalize opening empty TW/DW squares next to the tiles just placed."""
        penalty = 0.0
        # Pre-fill with the move's own squares so we don't penalize squares we just used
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
                        penalty += TW_RISK
                    elif bonus == "DW":
                        penalty += DW_RISK
        return penalty

    def evaluate_move(self, board, rack, move, bag_remaining):
        """Scores a move using: immediate points + rack leave - open bonus risk."""
        # 1. Immediate Scrabble points
        score_part = float(move.score)

        leftover = self.get_remaining_rack(rack, move)

        if bag_remaining > 0:
            # 2. Remaining rack quality (rack leave)
            rack_part = self.leave_weight * self._leave_value(leftover, bag_remaining)
            # 3. Bonus-square control
            danger = self.danger_weight * self._danger_penalty(board, move)
            return score_part + rack_part - danger

        # Endgame: no more draws. Tiles still held cost their points, going out is good.
        held_points = sum(TILE_POINTS.get(t, 0) for t in leftover)
        endgame = -self.endgame_weight * held_points
        if not leftover:
            endgame += GO_OUT_BONUS
        return score_part + endgame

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