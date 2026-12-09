
from engine.board import Board

def render_board(board: Board) -> str:
    lines = ["    " + " ".join(f"{c:2}" for c in range(15))]
    for r in range(15):
        row = []
        for c in range(15):
            tile = board.grid[r][c]            # ASSUMPTION: grid of None / PlacedTile
            if tile is not None:
                ch = tile.letter.lower() if tile.is_blank else tile.letter
                row.append(f" {ch}")           # lowercase = blank tile
            else:
                bonus = board.get_bonus(r, c)  # None or "TW"/"DW"/"TL"/"DL"  # ASSUMPTION
                row.append(bonus if bonus else " .")
        lines.append(f"{r:2}  " + " ".join(row))
    return "\n".join(lines)

def render_rack(rack) -> str:
    return "Rack: " + " ".join(rack)

if __name__ == "__main__":
    b = Board()
    print(render_board(b))
    print(render_rack(["C", "A", "T", "S", "E", "R", "?"]))# ui/cli.py
from engine.board import Board

def render_board(board: Board) -> str:
    lines = ["    " + " ".join(f"{c:2}" for c in range(15))]
    for r in range(15):
        row = []
        for c in range(15):
            tile = board.grid[r][c]            # ASSUMPTION: grid of None / PlacedTile
            if tile is not None:
                ch = tile.letter.lower() if tile.is_blank else tile.letter
                row.append(f" {ch}")           # lowercase = blank tile
            else:
                bonus = board.get_bonus(r, c)  # None or "TW"/"DW"/"TL"/"DL"  # ASSUMPTION
                row.append(bonus if bonus else " .")
        lines.append(f"{r:2}  " + " ".join(row))
    return "\n".join(lines)

def render_rack(rack) -> str:
    return "Rack: " + " ".join(rack)

if __name__ == "__main__":
    b = Board()
    print(render_board(b))
    print(render_rack(["C", "A", "T", "S", "E", "R", "?"]))