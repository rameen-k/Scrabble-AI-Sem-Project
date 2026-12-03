"""
FILE PURPOSE:
Defines the standard interface that every AI agent (Random, Greedy, Heuristic,
Beam Search) must follow so the game loop, benchmark runner, and UI visualizer
can talk to any agent identically.
Takes: Current Board, player rack, list of legal Moves, and bag tile count.
Work: Structures AgentAction ('PLAY', 'EXCHANGE', 'PASS') and SearchNode telemetry
      so the split-screen UI can draw the live search tree graph.
Returns: AgentAction objects containing the chosen play and search-tree nodes.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from engine.board import Board, Move


@dataclass
class SearchNode:
    """One node inside the right-hand UI search tree graph."""
    node_id: int
    parent_id: int | None
    depth: int                        # 0 = root, 1 = candidate move, 2+ = lookahead ply
    word: str                         # Word evaluated at this node
    raw_score: int                    # Immediate Scrabble points
    eval_score: float                 # Heuristic evaluation score
    status: str = "explored"          # 'chosen' | 'explored' | 'pruned' (outside beam)


@dataclass
class AgentAction:
    """Standard decision + search telemetry returned by every AI agent."""
    action_type: str                              # 'PLAY', 'EXCHANGE', or 'PASS'
    move: Move | None = None                      # Populated when action_type == 'PLAY'
    exchange_tiles: list[str] | None = None       # Populated when action_type == 'EXCHANGE'

    # Telemetry fields for the split-screen UI visualizer and benchmark logs
    candidates_evaluated: int = 0
    branches_pruned: int = 0
    compute_time_ms: float = 0.0
    search_tree: list[SearchNode] = field(default_factory=list)


class BaseAgent(ABC):
    def __init__(self, name: str):
        """
        Stores the display name of the AI agent.
        How it works: Assigns self.name for UI buttons and benchmark tables.
        Returns: None.
        """
        self.name = name

    @abstractmethod
    def choose_action(
        self,
        board: Board,
        rack: list[str],
        legal_moves: list[Move],
        bag_remaining: int,
    ) -> AgentAction:
        """
        Chooses the best action ('PLAY', 'EXCHANGE', or 'PASS') for the current turn.
        How it works: Implemented by each specific AI strategy subclass.
        Returns: AgentAction with the chosen move and SearchNode telemetry.
        """
        pass