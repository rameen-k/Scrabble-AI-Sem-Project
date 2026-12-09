"""
FILE PURPOSE:
Provides a placeholder AI agent that returns realistic multi-depth SearchNode
trees so the Pygame split-screen visualizer can be built and tested in parallel
before Beam Search is finished.
Takes: Current Board, player rack, list of legal Moves, and remaining bag count.
Work: Picks the top-scoring legal move and builds a sample 2-ply SearchNode tree
      marking chosen, explored, and out-of-beam nodes.
Returns: AgentAction populated with sample search-tree telemetry.
"""

from agents.base import AgentAction, BaseAgent, SearchNode
from engine.board import Board, Move


class MockAgent(BaseAgent):
    def __init__(self, name: str = "Mock Beam Search", beam_width: int = 3):
        """
        Creates a mock AI agent with a configurable simulated beam width.
        How it works: Stores agent name and beam_width for fake tree expansion.
        Returns: None.
        """
        super().__init__(name=name)
        self.beam_width = beam_width

    def choose_action(
        self,
        board: Board,
        rack: list[str],
        legal_moves: list[Move],
        bag_remaining: int,
    ) -> AgentAction:
        """
        Selects the highest-scoring legal move and builds a sample 2-ply search tree.
        How it works: Ranks legal_moves by score, keeps top beam_width candidates at depth 1,
                      adds two simulated opponent replies at depth 2, and marks others pruned.
        Returns: AgentAction with move and SearchNode list for UI testing.
        """
        if not legal_moves:
            if bag_remaining >= 7 and rack:
                return AgentAction(action_type="EXCHANGE", exchange_tiles=rack[:2])
            return AgentAction(action_type="PASS")

        ranked = sorted(legal_moves, key=lambda m: m.score, reverse=True)
        best_move = ranked[0]
        top_candidates = ranked[: min(6, len(ranked))]

        tree: list[SearchNode] = [
            SearchNode(node_id=0, parent_id=None, depth=0, word="ROOT", raw_score=0, eval_score=0.0, status="chosen")
        ]

        next_id = 1
        pruned_count = max(0, len(ranked) - self.beam_width)

        for idx, move in enumerate(top_candidates):
            in_beam = idx < self.beam_width
            status = "chosen" if idx == 0 else ("explored" if in_beam else "pruned")
            parent_node_id = next_id
            tree.append(
                SearchNode(
                    node_id=parent_node_id,
                    parent_id=0,
                    depth=1,
                    word=move.word,
                    raw_score=move.score,
                    eval_score=float(move.score) + (2.5 if in_beam else -1.0),
                    status=status,
                )
            )
            next_id += 1

            # NOTE: Simulates Depth-2 determinized opponent replies for moves inside the beam.
            if in_beam:
                for reply_idx, reply_word in enumerate(("OPP_A", "OPP_B")):
                    reply_status = "chosen" if (idx == 0 and reply_idx == 0) else "explored"
                    tree.append(
                        SearchNode(
                            node_id=next_id,
                            parent_id=parent_node_id,
                            depth=2,
                            word=reply_word,
                            raw_score=12 + reply_idx * 4,
                            eval_score=float(move.score - (12 + reply_idx * 4)),
                            status=reply_status,
                        )
                    )
                    next_id += 1

        return AgentAction(
            action_type="PLAY",
            move=best_move,
            candidates_evaluated=len(ranked),
            branches_pruned=pruned_count,
            compute_time_ms=14.2,
            search_tree=tree,
        )