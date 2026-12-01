"""
FILE PURPOSE:
This file acts as the Scrabble tile bag. It knows how many of each letter exist
in a standard 100-tile English set, how many points each letter is worth, and
handles drawing or swapping tiles fairly.
"""

import random
from typing import List, Optional

# Standard 100-tile English Scrabble distribution: 'LETTER': (count_in_bag, point_value)
# '?' represents a blank tile (2 in the bag, worth 0 points).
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
    """Returns the point score of a single tile (always 0 if it is a blank tile)."""
    if is_blank or letter == '?':
        return 0
    return LETTER_POINTS.get(letter.upper(), 0)


class TileBag:
    def __init__(self, seed: Optional[int] = None):
        """Creates a shuffled 100-tile bag; pass a seed for repeatable AI tests."""
        self.rng = random.Random(seed)
        self.tiles: List[str] = []
        for letter, (count, _) in TILE_DISTRIBUTION.items():
            self.tiles.extend([letter] * count)
        self.rng.shuffle(self.tiles)

    def draw(self, count: int) -> List[str]:
        """Draws up to 'count' tiles from the bag (returns fewer if bag is nearly empty)."""
        if count <= 0:
            return []
        actual_count = min(count, len(self.tiles))
        drawn = self.tiles[:actual_count]
        self.tiles = self.tiles[actual_count:]
        return drawn

    def exchange(self, tiles_to_return: List[str]) -> List[str]:
        """Swaps a player's unwanted tiles for new ones (only allowed if 7+ tiles remain in bag)."""
        if len(self.tiles) < 7:
            raise ValueError("Rule violation: Cannot exchange tiles when fewer than 7 remain in the bag.")
        if not tiles_to_return:
            raise ValueError("Must select at least 1 tile to exchange.")

        new_tiles = self.draw(len(tiles_to_return))
        self.tiles.extend([t.upper() for t in tiles_to_return])
        self.rng.shuffle(self.tiles)
        return new_tiles

    def remaining(self) -> int:
        """Returns how many tiles are still left inside the bag."""
        return len(self.tiles)

    def is_empty(self) -> bool:
        """Returns True when zero tiles remain in the bag."""
        return len(self.tiles) == 0