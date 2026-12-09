"""
FILE PURPOSE:
Acts as the Scrabble referee, scorekeeper, and fast lookahead simulator.
Takes: A Board, TileBag, optional dictionary lexicon, and player moves/actions.
Work: Validates placement geometry, direction alignment, rack ownership, connectivity,
      and dictionary words; computes exact scores (main word + cross-words + active
      bonus squares + 50-point bingos); manages turns/endgame math; and provides
      SimState for fast AI search rollouts.
Returns: Validation results (bool, reason), integer scores, updated Move objects,
         and cloned SimState instances.
"""

from dataclasses import dataclass
from engine.board import CENTER_SQUARE, Board, Move, PlacedTile
from engine.tiles import TILE_DISTRIBUTION, TileBag, get_tile_points

BINGO_BONUS = 50
MAX_CONSECUTIVE_SCORELESS_TURNS = 6


def _is_valid_word(lexicon, word: str) -> bool:
    """
    Checks if a word is valid according to the provided dictionary.
    How it works: Supports a Trie object (with .is_word) or a plain Python set/list of words.
    Returns: bool (True if valid or no lexicon was given, False otherwise).
    """
    if lexicon is None:
        return True
    upper_word = word.upper()
    if hasattr(lexicon, "is_word"):
        return bool(lexicon.is_word(upper_word))
    return upper_word in lexicon


def _extract_word_along_line(
    board: Board,
    placement_map: dict[tuple[int, int], PlacedTile],
    start_r: int,
    start_c: int,
    dr: int,
    dc: int,
) -> tuple[str, list[tuple[int, int, PlacedTile]]]:
    """
    Reads one complete contiguous word passing through (start_r, start_c) along (dr, dc).
    How it works: Steps backward to the first connected tile, then walks forward collecting letters.
    Returns: (word_string, list of (row, col, PlacedTile) cells).
    """
    r, c = start_r, start_c
    while board.in_bounds(r - dr, c - dc) and (
        board.get_tile(r - dr, c - dc) is not None or (r - dr, c - dc) in placement_map
    ):
        r -= dr
        c -= dc

    letters: list[str] = []
    cells: list[tuple[int, int, PlacedTile]] = []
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
    cells: list[tuple[int, int, PlacedTile]],
    new_positions: set[tuple[int, int]],
) -> int:
    """
    Calculates points for a single formed word.
    How it works: Applies DL/TL multipliers to newly placed tiles first, then DW/TW to the sum.
    Returns: int score for this single word.
    """
    word_sum = 0
    word_multiplier = 1

    for r, c, tile in cells:
        pts = get_tile_points(tile.letter, tile.is_blank)
        # NOTE: Bonus squares ONLY trigger for tiles placed on the current turn.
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


def _collect_formed_words(
    board: Board, move: Move
) -> tuple[
    dict[tuple[int, int], PlacedTile],
    tuple[str, list[tuple[int, int, PlacedTile]]] | None,
    list[tuple[str, list[tuple[int, int, PlacedTile]]]],
]:
    """
    Finds the main word and all perpendicular cross-words formed by a move.
    How it works: Scans along move.direction for the main word and perpendicular to it for each new tile.
    Returns: (placement_map, main_word_entry_or_None, list_of_cross_word_entries).
    """
    sorted_placements = sorted(move.placements, key=lambda item: (item[0], item[1]))
    placement_map: dict[tuple[int, int], PlacedTile] = {
        (r, c): PlacedTile(letter=letter.upper(), is_blank=is_blank)
        for r, c, letter, is_blank in sorted_placements
    }

    if move.direction == 'H':
        main_dr, main_dc = 0, 1
        cross_dr, cross_dc = 1, 0
    elif move.direction == 'V':
        main_dr, main_dc = 1, 0
        cross_dr, cross_dc = 0, 1
    else:
        raise ValueError(f"Invalid move direction: {move.direction}")

    first_r, first_c, _, _ = sorted_placements[0]
    main_word, main_cells = _extract_word_along_line(
        board, placement_map, first_r, first_c, main_dr, main_dc
    )
    main_entry = (main_word, main_cells) if len(main_cells) >= 2 else None

    cross_entries: list[tuple[str, list[tuple[int, int, PlacedTile]]]] = []
    for r, c, _, _ in sorted_placements:
        c_word, c_cells = _extract_word_along_line(
            board, placement_map, r, c, cross_dr, cross_dc
        )
        if len(c_cells) >= 2:
            cross_entries.append((c_word, c_cells))

    return placement_map, main_entry, cross_entries


def calculate_move_details(board: Board, move: Move) -> tuple[int, list[str]]:
    """
    Computes both the total score and the list of perpendicular cross-words for a move.
    How it works: Scores the main word, adds all perpendicular cross-words, and adds +50 if 7 tiles used.
    Returns: (total_score: int, cross_words_formed: list[str]).
    """
    if not move.placements:
        return 0, []

    placement_map, main_entry, cross_entries = _collect_formed_words(board, move)
    new_positions = set(placement_map.keys())
    total_score = 0

    if main_entry is not None:
        _, main_cells = main_entry
        total_score += _score_word_cells(board, main_cells, new_positions)

    cross_words_formed: list[str] = []
    for c_word, c_cells in cross_entries:
        total_score += _score_word_cells(board, c_cells, new_positions)
        cross_words_formed.append(c_word)

    # NOTE: Playing all 7 tiles from the rack in one turn awards a +50 Bingo bonus.
    if len(move.placements) == 7:
        total_score += BINGO_BONUS

    return total_score, cross_words_formed


def calculate_move_score(board: Board, move: Move) -> int:
    """
    Computes the integer point score of a move on the given board.
    How it works: Calls calculate_move_details and returns only the integer score.
    Returns: int total points scored by the move.
    """
    score, _ = calculate_move_details(board, move)
    return score


@dataclass
class SimState:
    """Lightweight game snapshot used for fast Beam Search lookahead branching."""
    board: Board
    my_rack: list[str]
    opp_rack: list[str]
    unseen_pool: list[str]
    my_score: int = 0
    opp_score: int = 0

    def clone(self) -> "SimState":
        """
        Creates a fast independent copy of this simulation state.
        How it works: Clones the board and copies rack/pool lists without copying game history.
        Returns: A new SimState instance.
        """
        return SimState(
            board=self.board.clone(),
            my_rack=self.my_rack[:],
            opp_rack=self.opp_rack[:],
            unseen_pool=self.unseen_pool[:],
            my_score=self.my_score,
            opp_score=self.opp_score,
        )

    def apply_move(self, move: Move, is_my_turn: bool) -> int:
        """
        Applies a move inside a simulated rollout and updates rack and score.
        How it works: Places tiles on self.board, removes used tiles from active rack, and adds points.
        Returns: int points scored by the move.
        """
        pts = move.score if move.score > 0 else calculate_move_score(self.board, move)
        self.board.apply_move(move)
        active_rack = self.my_rack if is_my_turn else self.opp_rack

        for _, _, letter, is_blank in move.placements:
            token = '?' if is_blank else letter.upper()
            if token in active_rack:
                active_rack.remove(token)

        if is_my_turn:
            self.my_score += pts
        else:
            self.opp_score += pts
        return pts

    @staticmethod
    def unseen_tiles_from_game(board: Board, my_rack: list[str]) -> list[str]:
        """
        Finds all tiles not currently on the board or in the active player's rack.
        How it works: Starts from the 100-tile distribution and subtracts visible board and rack tiles.
        Returns: list[str] of unseen tiles (bag + opponent's hidden rack) for sampling.
        """
        counts = {letter: count for letter, (count, _) in TILE_DISTRIBUTION.items()}
        for r in range(15):
            for c in range(15):
                tile = board.get_tile(r, c)
                if tile is not None:
                    token = '?' if tile.is_blank else tile.letter
                    if counts.get(token, 0) > 0:
                        counts[token] -= 1
        for token in my_rack:
            upper_t = token.upper()
            if counts.get(upper_t, 0) > 0:
                counts[upper_t] -= 1

        pool: list[str] = []
        for letter, rem in counts.items():
            pool.extend([letter] * rem)
        return pool


class ScrabbleGame:
    def __init__(
        self,
        player_names: tuple[str, str] = ("Player 1", "Player 2"),
        seed: int | None = None,
        lexicon=None,
    ):
        """
        Starts a fresh 2-player Scrabble match.
        How it works: Creates a Board and TileBag, deals 7 tiles to each player, and sets turn to 0.
        Returns: None.
        """
        self.board = Board()
        self.bag = TileBag(seed=seed)
        self.lexicon = lexicon
        self.player_names = list(player_names)
        self.racks: list[list[str]] = [self.bag.draw(7), self.bag.draw(7)]
        self.scores: list[int] = [0, 0]
        self.current_player: int = 0
        self.consecutive_scoreless_turns: int = 0
        self.game_over: bool = False
        self.winner: int | None = None
        self.move_history: list[dict] = []

    def validate_move(self, player_idx: int, move: Move) -> tuple[bool, str]:
        """
        Checks whether a proposed move obeys all Scrabble placement and dictionary rules.
        How it works: Verifies turn order, direction match, bounds, rack tiles, continuity,
                      center/adjacency connection, and dictionary validity (if lexicon is set).
        Returns: (is_valid: bool, message: str).
        """
        if self.game_over:
            return False, "Game is already over."
        if player_idx != self.current_player:
            return False, "Not this player's turn."
        if move.direction not in ('H', 'V'):
            return False, f"Invalid direction '{move.direction}'; must be 'H' or 'V'."
        if not move.placements:
            return False, "Move places zero tiles."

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

        # NOTE: Ensure multi-tile placements form a straight line matching move.direction.
        rows = {r for r, _ in coords}
        cols = {c for _, c in coords}
        if len(rows) > 1 and len(cols) > 1:
            return False, "Tiles must be placed in a single row or single column."
        if len(cols) > 1 and move.direction != 'H':
            return False, "Horizontal tile placements must set direction='H'."
        if len(rows) > 1 and move.direction != 'V':
            return False, "Vertical tile placements must set direction='V'."

        # Verify player owns every tile (or '?' blank) used in placements
        temp_rack = self.racks[player_idx][:]
        for _, _, letter, is_blank in move.placements:
            needed = '?' if is_blank else letter.upper()
            if needed not in temp_rack:
                return False, f"Player rack lacks tile '{needed}'."
            temp_rack.remove(needed)

        # Verify there are no empty gaps between the first and last placed tile
        placement_set = set(coords)
        if len(rows) == 1 and len(cols) > 1:
            r = next(iter(rows))
            for c in range(min(cols), max(cols) + 1):
                if (r, c) not in placement_set and self.board.get_tile(r, c) is None:
                    return False, "Gaps are not allowed between placed tiles."
        elif len(cols) == 1 and len(rows) > 1:
            c = next(iter(cols))
            for r in range(min(rows), max(rows) + 1):
                if (r, c) not in placement_set and self.board.get_tile(r, c) is None:
                    return False, "Gaps are not allowed between placed tiles."

        # Turn 1 must cover (7, 7) with 2+ letters; later turns must touch an existing tile
        if self.board.is_empty():
            if CENTER_SQUARE not in placement_set:
                return False, "First move must cover the center square (7, 7)."
            if len(move.placements) < 2:
                return False, "First word must be at least 2 letters long."
        else:
            touches_existing = any(
                self.board.get_tile(r + dr, c + dc) is not None
                for r, c in coords
                for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]
            )
            if not touches_existing:
                return False, "Move must connect to at least one existing tile on the board."

        # NOTE: Validates main word and all cross-words when a lexicon is provided (essential for Human plays).
        if self.lexicon is not None:
            _, main_entry, cross_entries = _collect_formed_words(self.board, move)
            formed_words = []
            if main_entry is not None:
                formed_words.append(main_entry[0])
            formed_words.extend(c_word for c_word, _ in cross_entries)

            if not formed_words:
                return False, "Move does not form any valid 2+ letter word."
            for word in formed_words:
                if not _is_valid_word(self.lexicon, word):
                    return False, f"'{word}' is not in the dictionary."

        return True, "Valid move."

    def play_move(self, move: Move) -> Move:
        """
        Executes a legal move on the board and advances the turn.
        How it works: Validates move, scores it, updates board & rack, refills from bag, and checks game end.
        Returns: The executed Move object with .score and .cross_words populated.
        """
        is_valid, reason = self.validate_move(self.current_player, move)
        if not is_valid:
            raise ValueError(f"Illegal move: {reason}")

        score, cross_words = calculate_move_details(self.board, move)
        move.score = score
        move.cross_words = cross_words

        for _, _, letter, is_blank in move.placements:
            token = '?' if is_blank else letter.upper()
            self.racks[self.current_player].remove(token)

        self.board.apply_move(move)
        self.scores[self.current_player] += score
        self.consecutive_scoreless_turns = 0

        needed = 7 - len(self.racks[self.current_player])
        self.racks[self.current_player].extend(self.bag.draw(needed))

        self.move_history.append({
            "player": self.current_player,
            "type": "PLAY",
            "word": move.word,
            "score": score,
            "cross_words": cross_words,
        })

        # NOTE: Game ends immediately if the bag is empty and the current player empties their rack.
        if self.bag.is_empty() and len(self.racks[self.current_player]) == 0:
            self._finalize_endgame(finisher_idx=self.current_player)
        else:
            self.current_player = 1 - self.current_player

        return move

    def exchange_tiles(self, tiles_to_exchange: list[str]) -> None:
        """
        Swaps selected tiles from the current player's rack with the bag.
        How it works: Removes tiles from rack, swaps via TileBag, increments scoreless turns, and switches player.
        Returns: None.
        """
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
        """
        Passes the current player's turn without placing or swapping tiles.
        How it works: Increments scoreless turn counter and ends game if 6 consecutive scoreless turns occur.
        Returns: None.
        """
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

    def _finalize_endgame(self, finisher_idx: int | None) -> None:
        """
        Applies official end-of-game rack point adjustments and sets the winner.
        How it works: Subtracts leftover rack points from each player; if one player emptied their rack,
                      adds the opponent's leftover points to the finisher's score.
        Returns: None.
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
            self.winner = None