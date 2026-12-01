"""
FILE PURPOSE:
This file is the Scrabble referee and scorekeeper. It validates whether a move
follows all board and rack rules, calculates exact scores (including cross-words,
bonus squares, blanks, and +50 bingos), manages turns, and handles game-over math.
"""

from typing import Dict, List, Optional, Set, Tuple
from engine.board import BOARD_SIZE, CENTER_SQUARE, Board, Move, PlacedTile
from engine.tiles import TileBag, get_tile_points

BINGO_BONUS = 50
MAX_CONSECUTIVE_SCORELESS_TURNS = 6


def _extract_word_along_line(
    board: Board,
    placement_map: Dict[Tuple[int, int], PlacedTile],
    start_r: int,
    start_c: int,
    dr: int,
    dc: int,
) -> Tuple[str, List[Tuple[int, int, PlacedTile]]]:
    """Walks backward and forward along (dr, dc) to read the full contiguous word and its coordinates."""
    r, c = start_r, start_c
    while board.in_bounds(r - dr, c - dc) and (
        board.get_tile(r - dr, c - dc) is not None or (r - dr, c - dc) in placement_map
    ):
        r -= dr
        c -= dc

    letters: List[str] = []
    cells: List[Tuple[int, int, PlacedTile]] = []
    while board.in_bounds(r, c):
        tile = placement_map.get((r, c)) or board.get_tile(r, c)
        if tile is None:
            break
        letters.append(tile.letter)
        cells.append((r, c, tile))
        r += dr
        c += dc

    return "".join(letters), cells


def _score_word_cells(
    board: Board,
    cells: List[Tuple[int, int, PlacedTile]],
    new_positions: Set[Tuple[int, int]],
) -> int:
    """Scores a single word: applies DL/TL to newly placed tiles first, then DW/TW to the total."""
    word_sum = 0
    word_multiplier = 1

    for r, c, tile in cells:
        pts = get_tile_points(tile.letter, tile.is_blank)
        if (r, c) in new_positions:
            bonus = board.get_bonus(r, c)
            if bonus == 'DL':
                pts *= 2
            elif bonus == 'TL':
                pts *= 3
            elif bonus == 'DW':
                word_multiplier *= 2
            elif bonus == 'TW':
                word_multiplier *= 3
        word_sum += pts

    return word_sum * word_multiplier


def calculate_move_score(board: Board, move: Move) -> Tuple[int, List[str]]:
    """
    Calculates total points for 'move' (main word + all perpendicular cross-words + 50-point bingo).
    Also returns the list of perpendicular cross-words formed.
    """
    if not move.placements:
        return 0, []

    placement_map: Dict[Tuple[int, int], PlacedTile] = {
        (r, c): PlacedTile(letter=letter.upper(), is_blank=is_blank)
        for r, c, letter, is_blank in move.placements
    }
    new_positions = set(placement_map.keys())

    # Direction vectors: main direction and perpendicular cross direction
    if move.direction == 'H':
        main_dr, main_dc = 0, 1
        cross_dr, cross_dc = 1, 0
    elif move.direction == 'V':
        main_dr, main_dc = 1, 0
        cross_dr, cross_dc = 0, 1
    else:
        raise ValueError(f"Invalid move direction: {move.direction}")

    total_score = 0
    cross_words_formed: List[str] = []

    # 1. Score the main word (only counts if length >= 2)
    first_r, first_c, _, _ = move.placements[0]
    main_word, main_cells = _extract_word_along_line(
        board, placement_map, first_r, first_c, main_dr, main_dc
    )
    if len(main_cells) >= 2:
        total_score += _score_word_cells(board, main_cells, new_positions)

    # 2. Score every perpendicular cross-word created by each newly placed tile
    for r, c, _, _ in move.placements:
        c_word, c_cells = _extract_word_along_line(
            board, placement_map, r, c, cross_dr, cross_dc
        )
        if len(c_cells) >= 2:
            total_score += _score_word_cells(board, c_cells, new_positions)
            cross_words_formed.append(c_word)

    # 3. Single-tile opening edge case (if ever tested) or +50 Bingo bonus for using all 7 rack tiles
    if len(move.placements) == 7:
        total_score += BINGO_BONUS

    return total_score, cross_words_formed


class ScrabbleGame:
    def __init__(self, player_names: Tuple[str, str] = ("Player 1", "Player 2"), seed: Optional[int] = None):
        """Sets up a fresh 2-player game, deals 7 tiles to each player, and sets turn to Player 0."""
        self.board = Board()
        self.bag = TileBag(seed=seed)
        self.player_names = list(player_names)
        self.racks: List[List[str]] = [self.bag.draw(7), self.bag.draw(7)]
        self.scores: List[int] = [0, 0]
        self.current_player: int = 0
        self.consecutive_scoreless_turns: int = 0
        self.game_over: bool = False
        self.winner: Optional[int] = None  # 0, 1, or None if tie / ongoing
        self.move_history: List[dict] = []

    def validate_move(self, player_idx: int, move: Move) -> Tuple[bool, str]:
        """Checks geometry, connectivity, first-turn center rule, and player rack ownership."""
        if self.game_over:
            return False, "Game is already over."
        if player_idx != self.current_player:
            return False, "Not this player's turn."
        if not move.placements:
            return False, "Move places zero tiles."

        # Check bounds, empty target squares, and collect coordinates
        coords = []
        for r, c, letter, _ in move.placements:
            if not self.board.in_bounds(r, c):
                return False, f"Coordinate ({r}, {c}) is out of bounds."
            if self.board.get_tile(r, c) is not None:
                return False, f"Square ({r}, {c}) is already occupied."
            if not ('A' <= letter.upper() <= 'Z'):
                return False, f"Invalid letter '{letter}'."
            coords.append((r, c))

        if len(set(coords)) != len(coords):
            return False, "Duplicate coordinates in move placements."

        # Check straight line alignment
        rows = {r for r, _ in coords}
        cols = {c for _, c in coords}
        if len(rows) > 1 and len(cols) > 1:
            return False, "Tiles must be placed in a single row or single column."

        # Check player actually owns the required letters/blanks in their rack
        temp_rack = self.racks[player_idx][:]
        for _, _, letter, is_blank in move.placements:
            needed = '?' if is_blank else letter.upper()
            if needed not in temp_rack:
                return False, f"Player rack lacks tile '{needed}'."
            temp_rack.remove(needed)

        # Check continuity (no empty gaps between min and max coordinate along line)
        placement_set = set(coords)
        if len(rows) == 1:
            r = next(iter(rows))
            min_c, max_c = min(cols), max(cols)
            for c in range(min_c, max_c + 1):
                if (r, c) not in placement_set and self.board.get_tile(r, c) is None:
                    return False, "Gaps are not allowed between placed tiles."
        else:
            c = next(iter(cols))
            min_r, max_r = min(rows), max(rows)
            for r in range(min_r, max_r + 1):
                if (r, c) not in placement_set and self.board.get_tile(r, c) is None:
                    return False, "Gaps are not allowed between placed tiles."

        # Check Turn 1 center star coverage OR adjacency to at least one existing board tile
        if self.board.is_empty():
            if CENTER_SQUARE not in placement_set:
                return False, "First move must cover the center square (7, 7)."
            if len(move.placements) < 2:
                return False, "First word must be at least 2 letters long."
        else:
            touches_existing = False
            for r, c in coords:
                for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                    if self.board.get_tile(r + dr, c + dc) is not None:
                        touches_existing = True
                        break
                if touches_existing:
                    break
            if not touches_existing:
                return False, "Move must connect to at least one existing tile on the board."

        return True, "Valid move."

    def play_move(self, move: Move) -> Move:
        """Executes a validated move, updates score and board, refills rack, and checks game end."""
        is_valid, reason = self.validate_move(self.current_player, move)
        if not is_valid:
            raise ValueError(f"Illegal move: {reason}")

        score, cross_words = calculate_move_score(self.board, move)
        move.score = score
        move.cross_words = cross_words

        # Remove played tiles from player's rack
        for _, _, letter, is_blank in move.placements:
            token = '?' if is_blank else letter.upper()
            self.racks[self.current_player].remove(token)

        # Place tiles on board and award points
        self.board.apply_move(move)
        self.scores[self.current_player] += score
        self.consecutive_scoreless_turns = 0

        # Refill rack from bag
        needed = 7 - len(self.racks[self.current_player])
        self.racks[self.current_player].extend(self.bag.draw(needed))

        self.move_history.append({
            "player": self.current_player,
            "type": "PLAY",
            "word": move.word,
            "score": score,
            "cross_words": cross_words,
        })

        # Endgame condition 1: Bag is empty and active player emptied their rack
        if self.bag.is_empty() and len(self.racks[self.current_player]) == 0:
            self._finalize_endgame(finisher_idx=self.current_player)
        else:
            self.current_player = 1 - self.current_player

        return move

    def exchange_tiles(self, tiles_to_exchange: List[str]) -> None:
        """Exchanges chosen rack tiles for new bag tiles and counts as a scoreless turn."""
        if self.game_over:
            raise ValueError("Game is already over.")

        temp_rack = self.racks[self.current_player][:]
        for t in tiles_to_exchange:
            upper_t = t.upper()
            if upper_t not in temp_rack:
                raise ValueError(f"Cannot exchange '{upper_t}': not in player's rack.")
            temp_rack.remove(upper_t)

        new_tiles = self.bag.exchange(tiles_to_exchange)
        self.racks[self.current_player] = temp_rack + new_tiles
        self.consecutive_scoreless_turns += 1

        self.move_history.append({
            "player": self.current_player,
            "type": "EXCHANGE",
            "count": len(tiles_to_exchange),
        })

        if self.consecutive_scoreless_turns >= MAX_CONSECUTIVE_SCORELESS_TURNS:
            self._finalize_endgame(finisher_idx=None)
        else:
            self.current_player = 1 - self.current_player

    def pass_turn(self) -> None:
        """Passes the current turn; 6 consecutive scoreless turns ends the game."""
        if self.game_over:
            raise ValueError("Game is already over.")

        self.consecutive_scoreless_turns += 1
        self.move_history.append({
            "player": self.current_player,
            "type": "PASS",
        })

        if self.consecutive_scoreless_turns >= MAX_CONSECUTIVE_SCORELESS_TURNS:
            self._finalize_endgame(finisher_idx=None)
        else:
            self.current_player = 1 - self.current_player

    def _finalize_endgame(self, finisher_idx: Optional[int]) -> None:
        """
        Applies official Scrabble endgame scoring:
        - Each player loses the sum of unplayed tiles left on their rack.
        - If a player went out (emptied rack), they also gain the opponent's remaining tile points.
        """
        rack_penalties = [
            sum(get_tile_points(t, is_blank=(t == '?')) for t in rack)
            for rack in self.racks
        ]

        for idx in (0, 1):
            self.scores[idx] -= rack_penalties[idx]

        if finisher_idx is not None:
            opponent_idx = 1 - finisher_idx
            self.scores[finisher_idx] += rack_penalties[opponent_idx]

        self.game_over = True
        if self.scores[0] > self.scores[1]:
            self.winner = 0
        elif self.scores[1] > self.scores[0]:
            self.winner = 1
        else:
            self.winner = None  # Tie game