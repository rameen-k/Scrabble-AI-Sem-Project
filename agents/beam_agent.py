"""
FILE PURPOSE:
Beam Search with Determinization (Sampled Opponent Racks) plus an exact
endgame search.

Midgame: expands the top-B candidate moves at Depth 1 using HeuristicAgent (plus
the top raw-score moves so Greedy's picks are always considered), samples
several plausible opponent racks from unseen tiles, and simulates opponent
replies at Depth 2.

Endgame: once the bag is empty the opponent's rack is known exactly (every tile
not on the board and not in our rack), so no sampling is needed. The agent runs
an iterative-deepening alpha-beta search over the real racks and plays the move
with the best expected final point difference. If the search runs out of time or
anything unexpected happens, it falls back to the normal beam search.
"""

import random
import time
from typing import Callable, List, Optional, Tuple
from agents.base import AgentAction, BaseAgent, SearchNode
from agents.heuristic_agent import HeuristicAgent, TILE_POINTS
from engine.board import Board, Move
from engine.game import SimState

# When a player goes out they gain the opponent's remaining tile points and the
# opponent loses the same amount (tournament rule): a swing of 2x in the point
# difference. Set to 1.0 if your engine only awards the points to the player
# who goes out, and 0.0 if it applies no end-of-game adjustment at all.
GO_OUT_SWING = 2.0

INF = float("inf")


class _EndgameTimeout(Exception):
    pass


def _rack_points(rack: List[str]) -> int:
    return sum(TILE_POINTS.get(t, 0) for t in rack)


class BeamSearchAgent(BaseAgent):
    def __init__(
        self,
        move_generator: Optional[Callable[[Board, List[str]], List[Move]]] = None,
        beam_width: int = 4,
        name: str = "Beam Search",
        seed: Optional[int] = None,
        num_samples: int = 4,
        opp_weight: float = 0.4,
        raw_picks: int = 2,
        heuristic_kwargs: Optional[dict] = None,
        endgame: bool = True,
        endgame_depth: int = 4,
        endgame_width: int = 6,
        endgame_root_width: int = 12,
        endgame_time_limit: float = 2.0,
        endgame_debug: bool = False,
    ):
        super().__init__(name=name)
        self.move_generator = move_generator
        self.beam_width = beam_width
        self.num_samples = max(1, num_samples)
        self.opp_weight = opp_weight
        self.raw_picks = max(0, raw_picks)
        self.heuristic = HeuristicAgent(seed=seed, **(heuristic_kwargs or {}))
        self.rng = random.Random(seed)

        self.endgame = endgame
        self.endgame_depth = max(1, endgame_depth)
        self.endgame_width = max(1, endgame_width)
        self.endgame_root_width = max(1, endgame_root_width)
        self.endgame_time_limit = endgame_time_limit
        self.endgame_debug = endgame_debug

        # Counters, handy when inspecting a run
        self.endgame_used = 0
        self.endgame_timeouts = 0
        self.endgame_errors = 0
        self._deadline = 0.0

    # ------------------------------------------------------------------ #
    # Endgame search
    # ------------------------------------------------------------------ #
    def _apply_move(self, board, move, mover_rack, other_rack, mover_is_root):
        """Returns the board after 'move'. No tiles are drawn: the bag is empty."""
        if mover_is_root:
            my_rack, opp_rack = mover_rack, other_rack
        else:
            my_rack, opp_rack = other_rack, mover_rack
        sim = SimState(
            board=board.clone(),
            my_rack=list(my_rack),
            opp_rack=list(opp_rack),
            unseen_pool=[],
        )
        sim.apply_move(move, is_my_turn=mover_is_root)
        return sim.board

    def _check_time(self):
        if time.perf_counter() > self._deadline:
            raise _EndgameTimeout()

    def _negamax(self, board, mover_rack, other_rack, depth, alpha, beta,
                 passes, mover_is_root):
        """Best (mover's points - other's points) from here on, for the player to move."""
        self._check_time()

        moves = self.move_generator(board, mover_rack)
        moves = sorted(moves, key=lambda m: m.score, reverse=True)[: self.endgame_width]

        if not moves:
            if passes >= 1:
                # Both players are stuck: each loses their own remaining tile points
                return float(_rack_points(other_rack) - _rack_points(mover_rack))
            c = self._negamax(board, other_rack, mover_rack, depth, -beta, -alpha,
                              passes + 1, not mover_is_root)
            return -c

        best = -INF
        for mv in moves:
            gain = float(mv.score)
            new_mover = self.heuristic.get_remaining_rack(mover_rack, mv)

            if not new_mover:
                val = gain + GO_OUT_SWING * _rack_points(other_rack)
            elif depth <= 1:
                # Horizon: estimate by the tile points each side is still stuck with
                val = gain + _rack_points(other_rack) - _rack_points(new_mover)
            else:
                new_board = self._apply_move(board, mv, mover_rack, other_rack, mover_is_root)
                c = self._negamax(new_board, other_rack, new_mover, depth - 1,
                                  gain - beta, gain - max(alpha, best),
                                  0, not mover_is_root)
                val = gain - c

            if val > best:
                best = val
                if best >= beta:
                    break
        return best

    def _endgame_choose(self, board, rack, opp_rack, legal_moves):
        """
        Iterative-deepening search at the root. Returns (best_move, best_value,
        root_values, depth_reached) or None if not even the first depth finished.
        """
        self._deadline = time.perf_counter() + self.endgame_time_limit

        root_moves = sorted(legal_moves, key=lambda m: m.score, reverse=True)
        root_moves = root_moves[: self.endgame_root_width]

        best_result = None
        previous_best = None

        for depth in range(1, self.endgame_depth + 1):
            if depth > 1 and depth % 2 == 1:
                continue  # even depths only: the opponent always gets the last reply
            try:
                ordered = list(root_moves)
                if previous_best is not None and previous_best in ordered:
                    ordered.remove(previous_best)
                    ordered.insert(0, previous_best)

                alpha = -INF
                best_val = -INF
                best_mv = None
                values = []

                for mv in ordered:
                    self._check_time()
                    gain = float(mv.score)
                    new_mine = self.heuristic.get_remaining_rack(rack, mv)

                    if not new_mine:
                        val = gain + GO_OUT_SWING * _rack_points(opp_rack)
                    elif depth <= 1:
                        val = gain + _rack_points(opp_rack) - _rack_points(new_mine)
                    else:
                        new_board = self._apply_move(board, mv, rack, opp_rack, True)
                        c = self._negamax(new_board, opp_rack, new_mine, depth - 1,
                                          gain - INF, gain - alpha, 0, False)
                        val = gain - c

                    values.append((val, mv))
                    if val > best_val:
                        best_val = val
                        best_mv = mv
                        alpha = max(alpha, val)

                best_result = (best_mv, best_val, values, depth)
                previous_best = best_mv
            except _EndgameTimeout:
                self.endgame_timeouts += 1
                break

        return best_result

    # ------------------------------------------------------------------ #
    # Main entry point
    # ------------------------------------------------------------------ #
    def choose_action(
        self,
        board: Board,
        rack: List[str],
        legal_moves: List[Move],
        bag_remaining: int,
    ) -> AgentAction:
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

        unseen_pool = SimState.unseen_tiles_from_game(board, rack)

        # ---- Endgame: bag empty, so the opponent's rack is known exactly ----
        if (
            self.endgame
            and bag_remaining == 0
            and self.move_generator is not None
            and 0 < len(unseen_pool) <= 7
        ):
            try:
                result = self._endgame_choose(board, rack, list(unseen_pool), legal_moves)
            except Exception as exc:  # fall back to the normal search
                self.endgame_errors += 1
                result = None
                if self.endgame_debug:
                    print(f"[Beam endgame] error, falling back: {exc!r}", flush=True)

            if result is not None:
                best_move, best_val, values, depth_reached = result
                self.endgame_used += 1
                tree = [SearchNode(0, None, 0, "ROOT", 0, 0.0, "chosen")]
                for idx, (val, mv) in enumerate(
                    sorted(values, key=lambda p: p[0], reverse=True)[:6], start=1
                ):
                    tree.append(
                        SearchNode(
                            node_id=idx,
                            parent_id=0,
                            depth=1,
                            word=mv.word,
                            raw_score=mv.score,
                            eval_score=round(val, 2),
                            status="chosen" if mv is best_move else "explored",
                        )
                    )
                ms = (time.perf_counter() - start) * 1000.0
                return AgentAction(
                    action_type="PLAY",
                    move=best_move,
                    candidates_evaluated=len(legal_moves),
                    branches_pruned=max(0, len(legal_moves) - len(values)),
                    compute_time_ms=ms,
                    search_tree=tree,
                )

        # ---- Midgame beam search (also the fallback) ----

        # Depth 1: Rank all moves using HeuristicAgent and keep top-B beam
        scored_d1 = [
            (self.heuristic.evaluate_move(board, rack, m, bag_remaining), m)
            for m in legal_moves
        ]
        scored_d1.sort(key=lambda pair: pair[0], reverse=True)

        beam = scored_d1[: self.beam_width]

        # Also include the top raw-score moves (Greedy's choices) so the beam
        # can never miss them, even if the heuristic ranks them lower.
        if self.raw_picks > 0:
            in_beam = {id(m) for _, m in beam}
            by_raw = sorted(scored_d1, key=lambda pair: pair[1].score, reverse=True)
            for pair in by_raw[: self.raw_picks]:
                if id(pair[1]) not in in_beam:
                    beam.append(pair)
                    in_beam.add(id(pair[1]))

        beam_ids = {id(m) for _, m in beam}
        outside_beam = [pair for pair in scored_d1 if id(pair[1]) not in beam_ids]
        pruned_count = len(outside_beam)

        # Determinization: sample plausible opponent racks from unseen tiles.
        # If 7 or fewer tiles are unseen, the opponent's rack is exactly that pool,
        # so every sample would be identical: use it once.
        opp_racks: List[List[str]] = []
        if unseen_pool:
            if len(unseen_pool) <= 7:
                opp_racks.append(list(unseen_pool))
            else:
                for _ in range(self.num_samples):
                    opp_racks.append(self.rng.sample(unseen_pool, 7))

        tree: List[SearchNode] = [
            SearchNode(0, None, 0, "ROOT", 0, 0.0, "chosen")
        ]
        node_id = 1
        best_final_eval = float("-inf")
        best_move = beam[0][1]
        best_d1_id = 1
        best_d2_id: Optional[int] = None
        total_evaluated = len(legal_moves)

        # Depth 2: Simulate opponent's best response for each move inside the beam
        for my_eval, move in beam:
            d1_id = node_id
            node_id += 1

            reply_scores: List[int] = []
            best_replies: List[Move] = []

            if self.move_generator is not None:
                for opp_rack in opp_racks:
                    sim = SimState(
                        board=board.clone(),
                        my_rack=list(rack),
                        opp_rack=list(opp_rack),
                        unseen_pool=list(unseen_pool),
                    )
                    sim.apply_move(move, is_my_turn=True)
                    opp_moves = self.move_generator(sim.board, sim.opp_rack)
                    total_evaluated += len(opp_moves)

                    if opp_moves:
                        best = max(opp_moves, key=lambda m: m.score)
                        reply_scores.append(best.score)
                        best_replies.append(best)
                    else:
                        reply_scores.append(0)

            opp_expected = sum(reply_scores) / max(1, len(reply_scores))
            top_replies = sorted(best_replies, key=lambda m: m.score, reverse=True)[:2]

            final_eval = my_eval - (self.opp_weight * opp_expected)

            tree.append(
                SearchNode(
                    node_id=d1_id,
                    parent_id=0,
                    depth=1,
                    word=move.word,
                    raw_score=move.score,
                    eval_score=round(final_eval, 2),
                    status="explored",
                )
            )

            first_reply_id: Optional[int] = None
            for reply in top_replies:
                reply_id = node_id
                if first_reply_id is None:
                    first_reply_id = reply_id
                node_id += 1
                tree.append(
                    SearchNode(
                        node_id=reply_id,
                        parent_id=d1_id,
                        depth=2,
                        word=reply.word,
                        raw_score=reply.score,
                        eval_score=round(my_eval - (self.opp_weight * reply.score), 2),
                        status="explored",
                    )
                )

            if final_eval > best_final_eval:
                best_final_eval = final_eval
                best_move = move
                best_d1_id = d1_id
                best_d2_id = first_reply_id

        # Highlight the chosen Depth-1 (and Depth-2) path in the UI tree
        for node in tree:
            if node.node_id == best_d1_id or (best_d2_id is not None and node.node_id == best_d2_id):
                node.status = "chosen"

        # Include up to 3 outside-beam candidates marked 'pruned' for UI visualization
        for ev, move in outside_beam[:3]:
            tree.append(
                SearchNode(
                    node_id=node_id,
                    parent_id=0,
                    depth=1,
                    word=move.word,
                    raw_score=move.score,
                    eval_score=round(ev, 2),
                    status="pruned",
                )
            )
            node_id += 1

        ms = (time.perf_counter() - start) * 1000.0
        return AgentAction(
            action_type="PLAY",
            move=best_move,
            candidates_evaluated=total_evaluated,
            branches_pruned=pruned_count,
            compute_time_ms=ms,
            search_tree=tree,
        )