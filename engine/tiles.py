"""
FILE PURPOSE:
Manages the 100-tile English Scrabble bag and letter point values.
Takes: An optional random seed, a count of tiles to draw, or a list of tiles to swap.
Work: Creates all 100 standard tiles (including two '?' blanks worth 0 points),
      shuffles them, deals tiles to refill racks, and handles tile exchanges.
Returns: Lists of drawn/swapped letter strings, remaining tile counts, or integer point values.
"""

import random

# Standard 100-tile English Scrabble distribution: 'LETTER': (count_in_bag, point_value)
# NOTE: '?' represents a blank tile (2 in the bag, always worth 0 points).
TILE_DISTRIBUTION = {
    'A': (9, 1),  'B': (2, 3),  'C': (2, 3),  'D': (4, 2),
    'E': (12, 1), 'F': (2, 4),  'G': (3, 2),  'H': (2, 4),
    'I': (9, 1),  'J': (1, 8),  'K': (1, 5),  'L': (4, 1),
    'M': (2, 3),  'N': (6, 1),  'O': (8, 1),  'P': (2, 3),
    'Q': (1, 10), 'R': (6, 1),  'S': (4, 1),  'T': (6, 1),
    'U': (4, 1),  'V': (2, 4),  'W': (2, 4),  'X': (1, 8),
    'Y': (2, 4),  'Z': (1, 10), '?': (2, 0),
}

LETTER_POINTS = {letter: points for letter, (_, points) in TILE_DISTRIBUTION.items()}


def get_tile_points(letter: str, is_blank: bool = False) -> int:
    """
    Returns the point value of a single Scrabble tile.
    How it works: Checks if the tile is a blank first; otherwise looks up its letter score.
    Returns: int (0 for blanks, or 1-10 for standard letters).
    """
    if is_blank or letter == '?':
        return 0
    return LETTER_POINTS.get(letter.upper(), 0)


class TileBag:
    def __init__(self, seed: int | None = None):
        """
        Creates a shuffled 100-tile Scrabble bag.
        How it works: Expands TILE_DISTRIBUTION into a list of 100 letters and shuffles it.
        Returns: None.
        """
        self.rng = random.Random(seed)
        self.tiles: list[str] = []
        for letter, (count, _) in TILE_DISTRIBUTION.items():
            self.tiles.extend([letter] * count)
        self.rng.shuffle(self.tiles)

    def draw(self, count: int) -> list[str]:
        """
        Takes up to 'count' tiles from the top of the bag.
        How it works: Slices the front of self.tiles without going past what is left.
        Returns: list[str] of drawn letters (empty list if bag is empty or count <= 0).
        """
        if count <= 0:
            return []
        actual_count = min(count, len(self.tiles))
        drawn = self.tiles[:actual_count]
        self.tiles = self.tiles[actual_count:]
        return drawn

    def exchange(self, tiles_to_return: list[str]) -> list[str]:
        """
        Swaps unwanted rack tiles for fresh ones from the bag.
        How it works: Draws replacement tiles first, then puts returned tiles back and reshuffles.
        Returns: list[str] of newly drawn replacement letters.
        """
        # NOTE: Official Scrabble rules forbid exchanging when fewer than 7 tiles remain in the bag.
        if len(self.tiles) < 7:
            raise ValueError("Cannot exchange tiles when fewer than 7 remain in the bag.")
        if not tiles_to_return:
            raise ValueError("Must select at least 1 tile to exchange.")
        if len(tiles_to_return) > len(self.tiles):
            raise ValueError("Cannot exchange more tiles than remain in the bag.")

        # NOTE: Draw new tiles BEFORE returning old ones so the player cannot redraw their own tiles.
        new_tiles = self.draw(len(tiles_to_return))
        self.tiles.extend([t.upper() for t in tiles_to_return])
        self.rng.shuffle(self.tiles)
        return new_tiles

    def remaining(self) -> int:
        """
        Counts how many tiles are still left inside the bag.
        How it works: Returns the current length of self.tiles.
        Returns: int (0 to 100).
        """
        return len(self.tiles)

    def is_empty(self) -> bool:
        """
        Checks whether the tile bag has run out of tiles.
        How it works: Checks if self.tiles has length 0.
        Returns: bool (True if empty, False otherwise).
        """
        return len(self.tiles) == 0