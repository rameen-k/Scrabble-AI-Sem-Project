"""
FILE PURPOSE:
Represents the 15x15 Scrabble board, bonus square layout, and shared Move object.
Takes: Row/column coordinates (0-14) and Move objects containing new tile placements.
Work: Tracks which tiles sit on the 15x15 grid, tells callers which bonus squares
      ('TW', 'DW', 'TL', 'DL') are still active, and provides fast board cloning
      and transposition for AI search and move generation.
Returns: PlacedTile objects, active bonus strings, or cloned/transposed Board instances.
"""

from dataclasses import dataclass, field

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

# NOTE: Built once when imported and shared across all Board clones so AI search stays fast.
STATIC_BONUS_GRID: tuple[tuple[str | None, ...], ...] = tuple(
    tuple(
        next((b_type for b_type, coords in BONUS_COORDS.items() if (r, c) in coords), None)
        for c in range(BOARD_SIZE)
    )
    for r in range(BOARD_SIZE)
)


@dataclass(frozen=True)
class PlacedTile:
    """Represents one tile permanently placed on the board."""
    letter: str             # Uppercase 'A'-'Z'
    is_blank: bool = False  # True if played using a '?' blank tile


@dataclass
class Move:
    """Shared move package passed between move generator, engine, AI agents, and UI."""
    word: str                                            # Full main word formed (e.g., "CAT")
    row: int                                             # Starting row of main word (0-14)
    col: int                                             # Starting col of main word (0-14)
    direction: str                                       # 'H' (Horizontal) or 'V' (Vertical)
    placements: list[tuple[int, int, str, bool]]         # Newly placed tiles: (row, col, letter, is_blank)
    score: int = 0                                       # Total points earned by this move
    cross_words: list[str] = field(default_factory=list) # Extra perpendicular words formed


class Board:
    def __init__(self, grid: list[list[PlacedTile | None]] | None = None):
        """
        Creates a 15x15 Scrabble board.
        How it works: Uses the provided 2D grid or builds an empty 15x15 grid of None.
        Returns: None.
        """
        if grid is not None:
            self.grid = grid
        else:
            self.grid: list[list[PlacedTile | None]] = [
                [None for _ in range(BOARD_SIZE)] for _ in range(BOARD_SIZE)
            ]
        self.bonuses = STATIC_BONUS_GRID

    def is_empty(self) -> bool:
        """
        Checks if the game is still on Turn 1.
        How it works: Checks whether the center star square (7, 7) is still empty.
        Returns: bool (True if center square is empty, False otherwise).
        """
        return self.grid[CENTER_SQUARE[0]][CENTER_SQUARE[1]] is None

    def in_bounds(self, row: int, col: int) -> bool:
        """
        Checks if a coordinate lies inside the 15x15 board.
        How it works: Verifies 0 <= row < 15 and 0 <= col < 15.
        Returns: bool (True if inside the board, False otherwise).
        """
        return 0 <= row < BOARD_SIZE and 0 <= col < BOARD_SIZE

    def get_tile(self, row: int, col: int) -> PlacedTile | None:
        """
        Fetches the tile at (row, col).
        How it works: Checks bounds first, then reads self.grid[row][col].
        Returns: PlacedTile if occupied, or None if empty/out of bounds.
        """
        if self.in_bounds(row, col):
            return self.grid[row][col]
        return None

    def get_bonus(self, row: int, col: int) -> str | None:
        """
        Fetches the active bonus multiplier on an empty square.
        How it works: Returns the bonus code ONLY if the square has no tile on it yet.
        Returns: 'TW', 'DW', 'TL', 'DL', or None.
        """
        # NOTE: Once a tile covers a bonus square, it never triggers again on later turns.
        if self.in_bounds(row, col) and self.grid[row][col] is None:
            return self.bonuses[row][col]
        return None

    def apply_move(self, move: Move) -> None:
        """
        Places all new tiles from a Move onto the board grid.
        How it works: Loops through move.placements, checks emptiness, and writes PlacedTile objects.
        Returns: None.
        """
        for r, c, letter, is_blank in move.placements:
            if not self.in_bounds(r, c):
                raise ValueError(f"Out of bounds placement at ({r}, {c}).")
            if self.grid[r][c] is not None:
                raise ValueError(f"Square ({r}, {c}) is already occupied.")
            self.grid[r][c] = PlacedTile(letter=letter.upper(), is_blank=is_blank)

    def clone(self) -> "Board":
        """
        Makes a fast independent copy of the board for AI lookahead simulations.
        How it works: Copies each row list (PlacedTile is frozen/immutable so tiles can be shared).
        Returns: A new Board instance with the same tile positions.
        """
        return Board(grid=[row[:] for row in self.grid])

    def transpose(self) -> "Board":
        """
        Flips rows and columns of the board so vertical moves can reuse horizontal move generation.
        How it works: Swaps grid[r][c] into grid[c][r].
        Returns: A new transposed Board instance.
        """
        # NOTE: Scrabble's bonus layout is symmetric across the diagonal, so bonuses stay identical.
        transposed_grid = [
            [self.grid[r][c] for r in range(BOARD_SIZE)]
            for c in range(BOARD_SIZE)
        ]
        return Board(grid=transposed_grid)