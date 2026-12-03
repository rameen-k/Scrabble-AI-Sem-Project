# engine/movegen.py
from engine.board import Move
from engine.lexicon import is_valid_word, is_valid_prefix

ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def find_all_moves(board, rack, words, prefixes):
    all_moves = []
    empty = board.is_empty()

    # Check every row (0 to 14) and column (0 to 14) as a starting square
    for r in range(15):
        for c in range(15):

            # 1. Try building a HORIZONTAL word starting at (r, c)
            # Only start here if we are at the left edge OR the square to the left is empty
            if c == 0 or board.grid[r][c - 1] is None:
                build_word(
                    board, words, prefixes,
                    r, c, r, c, "H",
                    list(rack), "", [], False, empty, all_moves
                )

            # 2. Try building a VERTICAL word starting at (r, c)
            # Only start here if we are at the top edge OR the square above is empty
            if r == 0 or board.grid[r - 1][c] is None:
                build_word(
                    board, words, prefixes,
                    r, c, r, c, "V",
                    list(rack), "", [], False, empty, all_moves
                )

    return all_moves


def build_word(board, words, prefixes, start_r, start_c, curr_r, curr_c,
               direction, rack, current_word, placed_tiles, touches_board,
               board_empty, all_moves):

    # Step 1: Check if we formed a valid word (at least 2 letters, and placed at least 1 rack tile)
    if len(current_word) >= 2 and len(placed_tiles) > 0:

        # Make sure the square right after our word is empty or off the board
        at_end = False
        if curr_r >= 15 or curr_c >= 15:
            at_end = True
        else:
            if board.grid[curr_r][curr_c] is None:
                at_end = True

        if at_end == True and is_valid_word(current_word, words):
            cross_words = check_side_words(board, placed_tiles, direction, words)

            # cross_words is None if any side word formed was not a real English word
            if cross_words is not None:
                valid_spot = False

                if board_empty == True:
                    # First turn of the game must cover center square (7, 7)
                    for tile in placed_tiles:
                        if tile[0] == 7 and tile[1] == 7:
                            valid_spot = True
                else:
                    # Later turns must touch an existing board tile or make a valid side word
                    if touches_board == True or len(cross_words) > 0:
                        valid_spot = True

                if valid_spot == True:
                    move = Move(
                        word=current_word,
                        row=start_r,
                        col=start_c,
                        direction=direction,
                        placements=list(placed_tiles),
                        cross_words=cross_words
                    )
                    all_moves.append(move)

    # Step 2: Stop if we walked off the 15x15 board
    if curr_r >= 15 or curr_c >= 15:
        return

    # Step 3: Find the next square coordinates using simple if / else
    if direction == "H":
        next_r = curr_r
        next_c = curr_c + 1
    else:
        next_r = curr_r + 1
        next_c = curr_c

    # Step 4A: If the board ALREADY has a tile at (curr_r, curr_c), use that letter
    if board.grid[curr_r][curr_c] is not None:
        letter_on_board = board.grid[curr_r][curr_c].letter
        new_word = current_word + letter_on_board

        if is_valid_prefix(new_word, prefixes):
            build_word(
                board, words, prefixes,
                start_r, start_c, next_r, next_c, direction,
                rack, new_word, placed_tiles, True, board_empty, all_moves
            )

    # Step 4B: If the square is EMPTY, try placing a tile from our rack
    else:
        tried_letters = []

        for i in range(len(rack)):
            tile = rack[i]

            # Avoid trying the exact same letter twice at the same square
            if tile in tried_letters:
                continue
            tried_letters.append(tile)

            # Make a copy of the rack without this tile
            remaining_rack = list(rack)
            remaining_rack.pop(i)

            # If the tile is a blank '?', try every letter A-Z
            if tile == "?":
                for letter in ALPHABET:
                    new_word = current_word + letter
                    if is_valid_prefix(new_word, prefixes):
                        placed_tiles.append((curr_r, curr_c, letter, True))
                        build_word(
                            board, words, prefixes,
                            start_r, start_c, next_r, next_c, direction,
                            remaining_rack, new_word, placed_tiles,
                            touches_board, board_empty, all_moves
                        )
                        placed_tiles.pop()

            # Otherwise, use the normal letter on the tile
            else:
                new_word = current_word + tile
                if is_valid_prefix(new_word, prefixes):
                    placed_tiles.append((curr_r, curr_c, tile, False))
                    build_word(
                        board, words, prefixes,
                        start_r, start_c, next_r, next_c, direction,
                        remaining_rack, new_word, placed_tiles,
                        touches_board, board_empty, all_moves
                    )
                    placed_tiles.pop()


def check_side_words(board, placed_tiles, direction, words):
    """Checks all perpendicular words created. Returns None if any side word is fake."""
    side_words = []

    for tile in placed_tiles:
        r = tile[0]
        c = tile[1]
        letter = tile[2]

        if direction == "H":
            # Main word is Horizontal, so check UP and DOWN
            top = r
            while top > 0 and board.grid[top - 1][c] is not None:
                top = top - 1

            bottom = r
            while bottom < 14 and board.grid[bottom + 1][c] is not None:
                bottom = bottom + 1

            if top != bottom:
                side_word = ""
                for row in range(top, bottom + 1):
                    if row == r:
                        side_word = side_word + letter
                    else:
                        side_word = side_word + board.grid[row][c].letter

                if not is_valid_word(side_word, words):
                    return None
                side_words.append(side_word)

        else:
            # Main word is Vertical, so check LEFT and RIGHT
            left = c
            while left > 0 and board.grid[r][left - 1] is not None:
                left = left - 1

            right = c
            while right < 14 and board.grid[r][right + 1] is not None:
                right = right + 1

            if left != right:
                side_word = ""
                for col in range(left, right + 1):
                    if col == c:
                        side_word = side_word + letter
                    else:
                        side_word = side_word + board.grid[r][col].letter

                if not is_valid_word(side_word, words):
                    return None
                side_words.append(side_word)

    return side_words