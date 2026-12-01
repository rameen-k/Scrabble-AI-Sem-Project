"""
FILE PURPOSE:
Represents the 15x15 Scrabble board, static bonus square layout, and the shared
Move structure passed between the engine, move generator, AI agents, and UI.
"""

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

BOARD_SIZE = 15
CENTER_SQUARE = (7, 7)

BONUS_COORDS = {
    'TW': {(0, 0), (0, 7), (0, 14), (7, 0), (7, 14), (14, 0), (14, 7), (14, 14)},
    'DW': {
        (1, 1), (2, 2), (3, 3), (4, 4), (7, 7),
        (1, 13), (2, 12), (3, 11), (4, 10),
        (13, 1), (12, 2), (11, 3), (10, 4),
        (13, 13), (12, 12), (11, 11), (10, 10),
    },
    'TL': {
        (1, 5), (1, 9), (5, 1), (5, 5), (5, 9), (5, 13),
        (9, 1), (9, 5), (9, 9), (9, 13), (13, 5), (13, 9),
    },
    'DL': {
        (0, 3), (0, 11), (2, 6), (2, 8), (3, 0), (3, 7), (3, 14),
        (6, 2), (6, 6), (6, 8), (6, 12), (7, 3), (7, 11),
        (8, 2), (8, 6), (8, 8), (8, 12), (11, 0), (11, 7), (11, 14),
        (12, 6), (12, 8), (14, 3), (14, 11),
    },
}

# Built once at module import and shared across all Board instances and clones
STATIC_BONUS_GRID: Tuple[Tuple[Optional[str], ...], ...] = tuple(
    tuple(
        next((b_type for b_type, coords in BONUS_COORDS.items() if (r, c) in coords), None)
        for c in range(BOARD_SIZE)
    )
    for r in range(BOARD_SIZE)
)


@dataclass(frozen=True)
class PlacedTile:
    letter: str             # Uppercase 'A'-'Z'
    is_blank: bool = False  # True if played using a '?' blank tile


@dataclass
class Move:
    word: str                                            # Full main word formed
    row: int                                             # Starting row of main word (0-14)
    col: int                                             # Starting col of main word (0-14)
    direction: str                                       # 'H' (Horizontal) or 'V' (Vertical)
    placements: List[Tuple[int, int, str, bool]]         # Newly placed tiles: (row, col, letter, is_blank)
    score: int = 0                                         # Total points earned by this move
    cross_words: List[str] = field(default_factory=list) # Perpendicular words formed


class Board:
    def __init__(self, grid: Optional[List[List[Optional[PlacedTile]]]] = None):
        """Initializes a 15x15 board referencing the shared STATIC_BONUS_GRID."""
        if grid is not None:
            self.grid = grid
        else:
            self.grid: List[List[Optional[PlacedTile]]] = [
                [None for _ in range(BOARD_SIZE)] for _ in range(BOARD_SIZE)
            ]
        self.bonuses = STATIC_BONUS_GRID

    def is_empty(self) -> bool:
        """Returns True if no tile has been placed on the center square (7, 7) yet."""
        return self.grid[CENTER_SQUARE[0]][CENTER_SQUARE[1]] is None

    def in_bounds(self, row: int, col: int) -> bool:
        """Checks whether (row, col) sits inside the 15x15 grid."""
        return 0 <= row < BOARD_SIZE and 0 <= col < BOARD_SIZE

    def get_tile(self, row: int, col: int) -> Optional[PlacedTile]:
        """Returns the PlacedTile at (row, col), or None if empty or out of bounds."""
        if self.in_bounds(row, col):
            return self.grid[row][col]
        return None

    def get_bonus(self, row: int, col: int) -> Optional[str]:
        """Returns the active bonus code ('TW', 'DW', 'TL', 'DL') only if the square is unoccupied."""
        if self.in_bounds(row, col) and self.grid[row][col] is None:
            return self.bonuses[row][col]
        return None

    def apply_move(self, move: Move) -> None:
        """Places each new tile from 'move' onto the board."""
        for r, c, letter, is_blank in move.placements:
            if not self.in_bounds(r, c):
                raise ValueError(f"Out of bounds placement at ({r}, {c}).")
            if self.grid[r][c] is not None:
                raise ValueError(f"Square ({r}, {c}) is already occupied.")
            self.grid[r][c] = PlacedTile(letter=letter.upper(), is_blank=is_blank)

    def clone(self) -> "Board":
        """Fast shallow-row copy for AI lookahead search (PlacedTile is immutable)."""
        return Board(grid=[row[:] for row in self.grid])

    def transpose(self) -> "Board":
        """Returns a new Board with rows and columns swapped so vertical moves can reuse horizontal search."""
        transposed_grid = [
            [self.grid[r][c] for r in range(BOARD_SIZE)]
            for c in range(BOARD_SIZE)
        ]
        return Board(grid=transposed_grid)