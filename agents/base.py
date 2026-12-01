"""
FILE PURPOSE:
Defines the shared contract for all AI search agents (Random, Greedy, Heuristic,
Beam Search) including AgentAction (PLAY, EXCHANGE, PASS) and search-tree
telemetry nodes for the split-screen UI visualizer.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import List, Optional
from engine.board import Board, Move


@dataclass
class SearchNode:
    """Represents a single expanded or pruned node in the UI search tree panel."""
    node_id: int
    parent_id: Optional[int]
    depth: int                        # 0 = root, 1 = candidate move, 2+ = lookahead ply
    word: str                         # Word considered at this node
    raw_score: int                    # Immediate Scrabble points
    eval_score: float                 # Heuristic evaluation score
    status: str = "explored"          # 'chosen' | 'explored' | 'pruned'


@dataclass
class AgentAction:
    """Standard return object from every AI agent and Human Hint request."""
    action_type: str                              # 'PLAY', 'EXCHANGE', or 'PASS'
    move: Optional[Move] = None                   # Populated when action_type == 'PLAY'
    exchange_tiles: Optional[List[str]] = None    # Populated when action_type == 'EXCHANGE'

    # Search telemetry for the right-hand visualizer panel & benchmarks
    candidates_evaluated: int = 0
    branches_pruned: int = 0
    compute_time_ms: float = 0.0
    search_tree: List[SearchNode] = field(default_factory=list)


class BaseAgent(ABC):
    def __init__(self, name: str):
        self.name = name

    @abstractmethod
    def choose_action(
        self,
        board: Board,
        rack: List[str],
        legal_moves: List[Move],
        bag_remaining: int,
    ) -> AgentAction:
        """Selects PLAY, EXCHANGE, or PASS and attaches search-tree telemetry."""
        pass