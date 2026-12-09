"""
FILE PURPOSE:
Split-screen Pygame workbench for the Scrabble AI project.
LEFT  : 15x15 board, bonus squares, tiles, both racks, hint ghost-tiles.
RIGHT : live AI search tree + telemetry boxes + move log.
TOP   : mode / algorithm / playback / hint / human-turn controls.
Takes: Nothing. Run from the PROJECT ROOT:   python -m ui.pygame_app
Work : Uses the real engine (ScrabbleGame, movegen, lexicon) and the real agents.
       AI thinking runs in a background thread so the window never freezes.
Returns: Nothing (opens a window).

Human turn controls (AI vs Human mode):
  click a rack tile -> click an empty board square to place it
  click a placed (orange-edged) tile to take it back
  blank '?' tile: place it, then press a letter key A-Z
  Enter = Submit,  Backspace = Recall last tile,  Esc = cancel blank choice
"""

import math
import os
import random
import sys
import threading
import time

import pygame

from agents.base import AgentAction
from agents.greedy_agent import GreedyAgent
from agents.mock_agent import MockAgent
from agents.random_agent import RandomAgent
from engine.board import BOARD_SIZE, Move
from engine.game import ScrabbleGame, _collect_formed_words, calculate_move_details
from engine.lexicon import load_dictionary
from engine.movegen import find_all_moves
from engine.tiles import get_tile_points

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# --------------------------------------------------------------------------- #
# Layout + colours
# --------------------------------------------------------------------------- #
W, H = 1280, 780
CELL = 38
BX, BY = 20, 98
PX = 660
TREE_AREA = (PX, 120, 1260, 420)
RACK_X = (20, 350)
RACK_Y, RACK_TILE = 706, 36
GOLD = (240, 180, 40)
ORANGE = (255, 140, 0)
BG, PANEL, TEXT, DIM = (22, 24, 30), (33, 36, 46), (230, 232, 240), (140, 146, 160)
BONUS_COL = {"TW": (196, 58, 58), "DW": (232, 150, 165), "TL": (48, 108, 190), "DL": (140, 196, 228), None: (46, 94, 70)}
TILE_COL, TILE_EDGE = (238, 214, 150), (160, 128, 70)


# --------------------------------------------------------------------------- #
# Dictionary + move generation (real engine)
# --------------------------------------------------------------------------- #
WORDS: set = set()
PREFIXES: set = set()


def generate_moves(board, rack):
    """Real movegen + real scoring (movegen returns score=0, so we score every move here)."""
    moves = find_all_moves(board, rack, WORDS, PREFIXES)
    for m in moves:
        m.score, m.cross_words = calculate_move_details(board, m)
    return moves


# --------------------------------------------------------------------------- #
# Agents. Real ones are used when importable; otherwise MockAgent keeps the UI alive.
# ASSUMPTION: agents/heuristic_agent.py -> HeuristicAgent(), agents/beam_agent.py -> BeamSearchAgent()
# If your constructors need arguments, edit the two lambdas below.
# --------------------------------------------------------------------------- #
def _real_or_mock(module, cls, mock_name, beam):
    def factory():
        try:
            mod = __import__(module, fromlist=[cls])
            return getattr(mod, cls)()
        except Exception:
            return MockAgent(mock_name, beam)
    return factory


ALGOS = {
    "Random": lambda: RandomAgent(),
    "Greedy": lambda: GreedyAgent(),
    "Heuristic": _real_or_mock("agents.heuristic_agent", "HeuristicAgent", "Heuristic (mock)", 2),
    "Beam Search": _real_or_mock("agents.beam_agent", "BeamSearchAgent", "Beam Search (mock)", 3),
}


# --------------------------------------------------------------------------- #
# Small UI helpers
# --------------------------------------------------------------------------- #
class Button:
    def __init__(self, rect, label, on_click, state=lambda: 0, visible=lambda: True):
        self.rect, self.label, self.on_click = pygame.Rect(rect), label, on_click
        self.state, self.visible = state, visible

    def draw(self, surf, font):
        if not self.visible():
            return
        st = self.state()
        col = (60, 110, 200) if st == 1 else (200, 120, 40) if st == 2 else (52, 56, 70)
        if st == 0 and self.rect.collidepoint(pygame.mouse.get_pos()):
            col = (72, 78, 96)
        pygame.draw.rect(surf, col, self.rect, border_radius=7)
        img = font.render(self.label, True, TEXT)
        surf.blit(img, img.get_rect(center=self.rect.center))


class App:
    def __init__(self):
        pygame.init()
        self.screen = pygame.display.set_mode((W, H),pygame.SCALED|pygame.RESIZABLE)
        pygame.display.set_caption("Scrabble AI Workbench")
        mk = lambda n, b=False: pygame.font.SysFont("arial", n, bold=b)
        self.f_s, self.f_m, self.f_b, self.f_t, self.f_xs = mk(13), mk(15, True), mk(20, True), mk(22, True), mk(10, True)
        self.clock = pygame.time.Clock()
        self._load_dictionary()

        self.mode = "aivai"                          # 'aivai' | 'human'
        self.algo = ["Beam Search", "Greedy"]        # algorithm name per player
        self.agents = [ALGOS[a]() for a in self.algo]
        self.playing, self.delay, self.last = False, 700, 0
        self.shown, self.shown_label, self.hint = None, "", None
        self.gen_ms = 0.0
        self.status = ""
        self.pending, self.sel, self.blank_at = [], None, None   # human tile placement state
        self.last_cells = set()
        self.dragging = False
        self.busy, self.job, self.job_cb, self.gen = None, None, None, 0
        self.game = None
        self.new_game()
        self._buttons()

    def _load_dictionary(self):
        global WORDS, PREFIXES
        self.screen.fill(BG)
        img = self.f_t.render("Loading dictionary...", True, TEXT)
        self.screen.blit(img, img.get_rect(center=(W // 2, H // 2)))
        pygame.display.flip()
        WORDS, PREFIXES = load_dictionary(os.path.join(ROOT, "data", "enable1.txt"))

    # ---- game / controls --------------------------------------------------- #
    def new_game(self):
        self.gen += 1                                # invalidates any AI thread still running
        self.game = ScrabbleGame(("Player 1", "Player 2"), seed=random.randrange(10 ** 6), lexicon=WORDS)
        self.playing, self.shown, self.hint, self.busy = False, None, None, None
        self.pending, self.sel, self.blank_at, self.last_cells = [], None, None, set()
        self.status = ""
        self.last = pygame.time.get_ticks()

    def _buttons(self):
        human = lambda: self.mode == "human"
        B = [
            Button((20, 10, 100, 34), "AI vs AI", lambda b: self.set_mode("aivai"), lambda: 1 if self.mode == "aivai" else 0),
            Button((126, 10, 120, 34), "AI vs Human", lambda b: self.set_mode("human"), lambda: 1 if human() else 0),
        ]
        for name, x, w in (("Random", 290, 80), ("Greedy", 376, 80), ("Heuristic", 462, 92), ("Beam Search", 560, 100)):
            B.append(Button((x, 10, w, 34), name, lambda b, n=name: self.pick_algo(n, b),
                            lambda n=name: 2 if self.algo[1] == n else (1 if (self.algo[0] == n and not human()) else 0)))
        B += [
            Button((690, 10, 70, 34), "Play", lambda b: self.toggle_play(), lambda: 1 if self.playing else 0),
            Button((766, 10, 70, 34), "Step", lambda b: self.step()),
            Button((842, 10, 70, 34), "Reset", lambda b: self.new_game()),
        ]
        for label, name, x, w in (("Hint: Greedy", "Greedy", 20, 100), ("Hint: Heuristic", "Heuristic", 126, 120),
                                  ("Hint: Beam", "Beam Search", 252, 96)):
            B.append(Button((x, 52, w, 34), label, lambda b, n=name: self.get_hint(n), visible=human))
        B += [
            Button((354, 52, 82, 34), "Play Hint", lambda b: self.play_hint(), visible=human),
            Button((442, 52, 70, 34), "Submit", lambda b: self.submit(), visible=human),
            Button((518, 52, 70, 34), "Recall", lambda b: self.recall_all(), visible=human),
            Button((594, 52, 56, 34), "Pass", lambda b: self.human_pass(), visible=human),
        ]
        self.buttons = B

    def set_mode(self, m):
        self.mode = m
        self.new_game()

    def pick_algo(self, name, btn):
        i = 1 if (self.mode == "human" or btn == 3) else 0      # left-click = P1, right-click = P2
        self.algo[i] = name
        self.agents[i] = ALGOS[name]()

    def toggle_play(self):
        self.playing = not self.playing

    def my_turn(self):
        g = self.game
        return self.mode == "human" and g.current_player == 0 and not g.game_over and not self.busy

    # ---- background jobs ----------------------------------------------------- #
    def start_job(self, fn, done, label):
        job = {"gen": self.gen, "result": None, "error": None, "done": False}

        def run():
            try:
                job["result"] = fn()
            except Exception as e:                    # noqa: BLE001 - surface any agent error in the UI
                job["error"] = e
            job["done"] = True

        self.busy, self.job, self.job_cb = label, job, done
        threading.Thread(target=run, daemon=True).start()

    def poll_job(self):
        if not self.busy or not self.job["done"]:
            return
        job, cb = self.job, self.job_cb
        self.busy = None
        if job["gen"] != self.gen:
            return
        if job["error"]:
            self.status, self.playing = f"Error: {job['error']}", False
        else:
            cb(job["result"])

    def _think(self, agent, board, rack, bag_remaining):
        t0 = time.perf_counter()
        moves = generate_moves(board, rack)
        gen_ms = (time.perf_counter() - t0) * 1000
        t1 = time.perf_counter()
        act = agent.choose_action(board, rack, moves, bag_remaining)
        if act.compute_time_ms in (0.0, 14.2):       # MockAgent fakes its timing -> use the real one
            act.compute_time_ms = (time.perf_counter() - t1) * 1000
        return act, gen_ms

    # ---- turns ----------------------------------------------------------------- #
    def ai_turn(self):
        g = self.game
        if self.busy or g.game_over:
            return
        p, agent = g.current_player, self.agents[g.current_player]
        board, rack, bag = g.board.clone(), list(g.racks[p]), g.bag.remaining()
        self.start_job(lambda: self._think(agent, board, rack, bag),
                       lambda res, p=p, agent=agent: self.finish_ai(res, p, agent),
                       f"P{p + 1} ({agent.name}) is thinking...")

    def finish_ai(self, res, p, agent):
        act, self.gen_ms = res
        self.shown, self.shown_label, self.hint = act, f"P{p + 1} · {agent.name}", None
        self.apply_action(act)

    def apply_action(self, act: AgentAction):
        g = self.game
        try:
            if act.action_type == "PLAY" and act.move:
                g.play_move(act.move)
                self.last_cells = {(r, c) for r, c, _, _ in act.move.placements}
            elif act.action_type == "EXCHANGE" and act.exchange_tiles:
                g.exchange_tiles(act.exchange_tiles)
            else:
                g.pass_turn()
        except ValueError:
            g.pass_turn()                            # illegal / impossible action -> safe fallback
        self.last = pygame.time.get_ticks()

    def step(self):
        if self.mode == "aivai" or self.game.current_player == 1:
            self.ai_turn()

    def get_hint(self, name):
        if not self.my_turn():
            return
        g, agent = self.game, ALGOS[name]()
        board, rack, bag = g.board.clone(), list(g.racks[0]), g.bag.remaining()

        def done(res):
            act, self.gen_ms = res
            self.hint, self.shown, self.shown_label = act, act, f"HINT · {agent.name}"
            self.status = "Hint ready: orange ghost tiles. Press 'Play Hint' to use it." if act.move else "No word found for this rack."

        self.start_job(lambda: self._think(agent, board, rack, bag), done, "Searching for a hint...")

    def play_hint(self):
        if self.my_turn() and self.hint and self.hint.move:
            self.recall_all()
            self.apply_action(self.hint)
            self.hint = None

    def human_pass(self):
        if self.my_turn():
            self.recall_all()
            self.apply_action(AgentAction("PASS"))

    # ---- human tile placement ------------------------------------------------------ #
    def recall_all(self):
        self.pending, self.sel, self.blank_at, self.status = [], None, None, ""

    def pending_at(self, r, c):
        return next((p for p in self.pending if (p[0], p[1]) == (r, c)), None)

    def board_cell(self, pos):
        c, r = (pos[0] - BX) // CELL, (pos[1] - BY) // CELL
        return (r, c) if 0 <= r < BOARD_SIZE and 0 <= c < BOARD_SIZE and pos[0] >= BX and pos[1] >= BY else None

    def rack_index(self, pos):
        if not (RACK_Y <= pos[1] <= RACK_Y + RACK_TILE):
            return None
        i = (pos[0] - RACK_X[0]) // (RACK_TILE + 2)
        return i if 0 <= i < len(self.game.racks[0]) and pos[0] >= RACK_X[0] else None

    def free_rack_indices(self):
        used = {p[4] for p in self.pending}
        return [i for i in range(len(self.game.racks[0])) if i not in used]

    def human_click(self, pos):
        i = self.rack_index(pos)
        if i is not None and i in self.free_rack_indices():
            self.sel = None if self.sel == i else i
            return
        cell = self.board_cell(pos)
        if not cell:
            return
        r, c = cell
        existing = self.pending_at(r, c)
        if existing:
            self.pending.remove(existing)
            self.status = ""
        elif self.sel is not None and self.game.board.get_tile(r, c) is None:
            letter = self.game.racks[0][self.sel]
            if letter == "?":
                self.blank_at = (self.sel, r, c)
                self.status = "Blank tile: press a letter key A-Z (Esc cancels)."
            else:
                self.pending.append((r, c, letter, False, self.sel))
                self.sel = None
                self.status = ""

    def human_key(self, e):
        if self.blank_at:
            if e.key == pygame.K_ESCAPE:
                self.blank_at, self.status = None, ""
            elif e.unicode and e.unicode.isalpha() and e.unicode.isascii():
                idx, r, c = self.blank_at
                self.pending.append((r, c, e.unicode.upper(), True, idx))
                self.blank_at, self.sel, self.status = None, None, ""
            return
        if e.key == pygame.K_RETURN:
            self.submit()
        elif e.key == pygame.K_BACKSPACE and self.pending:
            self.pending.pop()

    def submit(self):
        if not self.my_turn():
            return
        if not self.pending:
            self.status = "Place at least one tile first."
            return
        rows = {p[0] for p in self.pending}
        cols = {p[1] for p in self.pending}
        placements = [(r, c, l, b) for r, c, l, b, _ in self.pending]
        if len(rows) == 1 and len(cols) > 1:
            direction = "H"
        elif len(cols) == 1 and len(rows) > 1:
            direction = "V"
        elif len(self.pending) == 1:                 # single tile: pick the direction that has a neighbour
            r, c = placements[0][:2]
            direction = "H" if (self.game.board.get_tile(r, c - 1) or self.game.board.get_tile(r, c + 1)) else "V"
        else:
            self.status = "Tiles must all be in one row or one column."
            return
        move = Move(word="", row=min(rows), col=min(cols), direction=direction, placements=placements)
        try:
            _, main, cross = _collect_formed_words(self.game.board, move)
            move.word = (main or cross[0])[0] if (main or cross) else ""
        except Exception:                           # noqa: BLE001
            pass
        ok, msg = self.game.validate_move(0, move)
        if not ok:
            self.status = f"Not allowed: {msg}"
            return
        self.game.play_move(move)
        self.last_cells = {(r, c) for r, c, _, _ in placements}
        self.pending, self.sel, self.hint = [], None, None
        self.status = f"You played {move.word} for {move.score}."
        self.last = pygame.time.get_ticks()

    # ---- drawing ------------------------------------------------------------------------ #
    def text(self, s, pos, font=None, col=TEXT, center=False):
        img = (font or self.f_s).render(s, True, col)
        self.screen.blit(img, img.get_rect(center=pos) if center else pos)

    def draw_tile(self, x, y, size, letter, edge=TILE_EDGE, ghost=False, blank=False, selected=False):
        surf = pygame.Surface((size, size), pygame.SRCALPHA)
        body = (255, 170, 60, 150) if ghost else TILE_COL
        pygame.draw.rect(surf, body, surf.get_rect().inflate(-3, -3), border_radius=5)
        pygame.draw.rect(surf, edge, surf.get_rect().inflate(-3, -3), 3 if selected else 2, border_radius=5)
        self.screen.blit(surf, (x, y))
        if letter:
            col = (90, 100, 150) if blank else (40, 30, 10)
            self.text(letter, (x + size // 2, y + size // 2 - 1), self.f_b, col, center=True)
            if letter != "?" and not blank:
                self.text(str(get_tile_points(letter)), (x + size - 9, y + size - 9), self.f_xs, (80, 60, 20), center=True)

    def draw_star(self, cx, cy, radius):
        """Draws the centre star as a polygon (the font may not contain the star symbol)."""
        pts = []
        for i in range(10):
            ang = math.pi / 2 + i * math.pi / 5
            rad = radius if i % 2 == 0 else radius * 0.45
            pts.append((cx + rad * math.cos(ang), cy - rad * math.sin(ang)))
        pygame.draw.polygon(self.screen, (255, 255, 255), pts)

    def draw_board(self):
        g = self.game
        for r in range(BOARD_SIZE):
            for c in range(BOARD_SIZE):
                x, y = BX + c * CELL, BY + r * CELL
                b = g.board.bonuses[r][c]
                pygame.draw.rect(self.screen, BONUS_COL[b], (x, y, CELL, CELL))
                pygame.draw.rect(self.screen, (20, 50, 38), (x, y, CELL, CELL), 1)
                if not g.board.get_tile(r, c):
                    if (r, c) == (7, 7):
                        self.draw_star(x + CELL // 2, y + CELL // 2, 12)
                    elif b:
                        self.text(b, (x + CELL // 2, y + CELL // 2), self.f_xs, (255, 255, 255), center=True)
        for r in range(BOARD_SIZE):
            for c in range(BOARD_SIZE):
                t = g.board.get_tile(r, c)
                if t:
                    self.draw_tile(BX + c * CELL, BY + r * CELL, CELL, t.letter,
                                   GOLD if (r, c) in self.last_cells else TILE_EDGE, blank=t.is_blank)
        if self.hint and self.hint.move:                                   # ghost-tile preview
            for r, c, l, b in self.hint.move.placements:
                self.draw_tile(BX + c * CELL, BY + r * CELL, CELL, l, ORANGE, ghost=True, blank=b)
        for r, c, l, b, _ in self.pending:                                 # human's tentative tiles
            self.draw_tile(BX + c * CELL, BY + r * CELL, CELL, l, ORANGE, blank=b, selected=True)

    def draw_rack(self, p):
        g, x = self.game, RACK_X[p]
        active = g.current_player == p and not g.game_over
        name = "Human" if (self.mode == "human" and p == 0) else self.agents[p].name
        self.text(f"P{p + 1} · {name}   Score: {g.scores[p]}", (x, RACK_Y - 22), self.f_m, GOLD if active else DIM)
        hidden = self.mode == "human" and p == 1
        free = self.free_rack_indices() if (p == 0 and self.mode == "human") else range(len(g.racks[p]))
        for i, letter in enumerate(g.racks[p]):
            if i not in free:
                continue
            tx = x + i * (RACK_TILE + 2)
            if hidden:
                self.draw_tile(tx, RACK_Y, RACK_TILE, "?")
            else:
                self.draw_tile(tx, RACK_Y, RACK_TILE, letter, ORANGE if (p == 0 and self.sel == i) else TILE_EDGE,
                               selected=(p == 0 and self.sel == i))

    def draw_tree(self):
        x0, y0, x1, y1 = TREE_AREA
        pygame.draw.rect(self.screen, PANEL, (PX, 96, 600, y1 - 96 + 4), border_radius=8)
        title = "LIVE SEARCH TREE" + (f"   —   {self.shown_label}" if self.shown else "")
        self.text(title, (PX + 12, 102), self.f_m)
        if self.busy:
            self.text(self.busy, (PX + 300, 270), self.f_m, GOLD, center=True)
            return
        if not self.shown or len(self.shown.search_tree) < 2:
            msg = "Press Step (or Play) to watch an AI think" if not self.shown else "No search tree for this action (exchange / pass)"
            self.text(msg, (PX + 300, 270), self.f_m, DIM, center=True)
            return
        nodes = {n.node_id: n for n in self.shown.search_tree if n.depth <= 3}
        d1 = sorted((n for n in nodes.values() if n.depth == 1), key=lambda n: (n.status != "chosen", -n.eval_score))[:8]
        keep = {0} | {n.node_id for n in d1}
        for _ in range(2):                                              # pull in children of kept nodes
            keep |= {n.node_id for n in nodes.values() if n.parent_id in keep}
        col_x = lambda d: x0 + 8 + d * 148
        wid = lambda d: 74 if d == 0 else 112
        pos = {0: (col_x(0), (y0 + y1) / 2)}
        d1.sort(key=lambda n: (n.status != "chosen", n.status == "pruned", -n.eval_score))
        step = (y1 - y0 - 20) / max(1, len(d1))
        for i, n in enumerate(d1):
            pos[n.node_id] = (col_x(1), y0 + 10 + step * (i + 0.5))
        for d in (2, 3):
            groups = {}
            for n in nodes.values():
                if n.depth == d and n.node_id in keep and n.parent_id in pos:
                    groups.setdefault(n.parent_id, []).append(n)
            for pid, kids in groups.items():
                for j, k in enumerate(kids[:3]):
                    pos[k.node_id] = (col_x(d), pos[pid][1] + (j - (min(3, len(kids)) - 1) / 2) * 22)
        for n in nodes.values():                                         # edges first
            if n.node_id in pos and n.parent_id in pos:
                (ax, ay), (bx, by) = pos[n.parent_id], pos[n.node_id]
                ch = n.status == "chosen"
                pygame.draw.line(self.screen, GOLD if ch else (70, 74, 90),
                                 (ax + wid(nodes[n.parent_id].depth), ay), (bx, by), 3 if ch else 1)
        for n in nodes.values():
            if n.node_id not in pos:
                continue
            x, y = pos[n.node_id]
            rect = pygame.Rect(int(x), int(y) - 11, wid(n.depth), 22)
            fill = {"chosen": GOLD, "explored": (70, 96, 140), "pruned": (60, 40, 44)}.get(n.status, (70, 96, 140))
            pygame.draw.rect(self.screen, fill, rect, border_radius=6)
            label = "ROOT" if n.depth == 0 else f"{n.word[:9]} {n.raw_score}"
            col = (30, 20, 0) if n.status == "chosen" else (TEXT if n.status != "pruned" else (150, 110, 110))
            self.text(label, (rect.centerx - (6 if n.status == "pruned" else 0), rect.centery), self.f_s, col, center=True)
            if n.status == "pruned":
                self.text("X", (rect.right - 10, rect.centery), self.f_m, (235, 80, 80), center=True)
        self.text("gold = chosen path  |  X = outside top-B beam (beam truncation, not alpha-beta)  |  "
                  f"move generation: {self.gen_ms:.0f} ms", (PX + 12, y1 - 4), self.f_xs, DIM)

    def draw_metrics(self):
        a = self.shown
        ev = next((n.eval_score for n in (a.search_tree if a else []) if n.depth == 1 and n.status == "chosen"), 0.0)
        vals = [("Nodes Evaluated", str(a.candidates_evaluated) if a else "0"),
                ("Outside Beam", str(a.branches_pruned) if a else "0"),
                ("Eval / Time (ms)", f"{ev:.1f} / {a.compute_time_ms:.0f}" if a else "–")]
        for i, (lab, val) in enumerate(vals):
            r = pygame.Rect(PX + i * 204, 432, 192, 58)
            pygame.draw.rect(self.screen, PANEL, r, border_radius=8)
            self.text(lab, (r.centerx, r.y + 14), self.f_s, DIM, center=True)
            self.text(val, (r.centerx, r.y + 38), self.f_t, TEXT, center=True)

    def draw_log(self):
        g = self.game
        r = pygame.Rect(PX, 502, 600, 266)
        pygame.draw.rect(self.screen, PANEL, r, border_radius=8)
        self.text(f"Bag: {g.bag.remaining()} tiles     Score  P1 {g.scores[0]}  —  P2 {g.scores[1]}", (r.x + 12, r.y + 8), self.f_m)
        lines = []
        for h in g.move_history[-9:][::-1]:
            who = f"P{h['player'] + 1}"
            if h["type"] == "PLAY":
                extra = f"  (+ {', '.join(h['cross_words'])})" if h["cross_words"] else ""
                lines.append(f"{who} plays {h['word']} for {h['score']}{extra}")
            elif h["type"] == "EXCHANGE":
                lines.append(f"{who} exchanges {h['count']} tiles")
            else:
                lines.append(f"{who} passes")
        for i, line in enumerate(lines):
            self.text(line, (r.x + 12, r.y + 38 + i * 20), self.f_s, TEXT if i == 0 else DIM)
        self.text("Beam Search with Determinization (Sampled Opponent Racks)", (r.x + 12, r.bottom - 22), self.f_xs, DIM)
        if g.game_over:
            w = "Draw" if g.winner is None else f"P{g.winner + 1} wins"
            self.text(f"GAME OVER — {w}", (r.centerx, r.bottom - 50), self.f_t, GOLD, center=True)

    def draw_top(self):
        pygame.draw.rect(self.screen, (60, 64, 80), (960, 26, 140, 4), border_radius=2)
        pygame.draw.circle(self.screen, GOLD, (960 + int((1500 - self.delay) / 1400 * 140), 28), 8)
        self.text("Speed", (920, 20), self.f_s, DIM)
        if self.mode == "aivai":
            self.text("Left-click an algorithm = Player 1 (blue)  ·  Right-click = Player 2 (orange)", (20, 62), self.f_s, DIM)
        for b in self.buttons:
            b.draw(self.screen, self.f_s)

    def draw_status(self):
        msg = self.busy or self.status
        if not msg and self.my_turn():
            msg = "Your turn: click a rack tile, then a board square. Enter = Submit."
        if msg:
            self.text(msg, (20, 758), self.f_s, GOLD if self.busy else TEXT)

    def draw(self):
        self.screen.fill(BG)
        self.draw_top()
        self.draw_board()
        self.draw_rack(0)
        self.draw_rack(1)
        self.draw_tree()
        self.draw_metrics()
        self.draw_log()
        self.draw_status()
        pygame.display.flip()

    # ---- main loop ---------------------------------------------------------------------------- #
    def handle(self, e):
        if e.type == pygame.QUIT:
            pygame.quit()
            sys.exit()
        if e.type == pygame.MOUSEBUTTONDOWN:
            if pygame.Rect(950, 14, 160, 28).collidepoint(e.pos):
                self.dragging = True
            hit = False
            for b in self.buttons:
                if b.visible() and b.rect.collidepoint(e.pos):
                    b.on_click(e.button)
                    hit = True
            if not hit and e.button == 1 and self.my_turn():
                self.human_click(e.pos)
        if e.type == pygame.MOUSEBUTTONUP:
            self.dragging = False
        if self.dragging and e.type in (pygame.MOUSEMOTION, pygame.MOUSEBUTTONDOWN):
            self.delay = int(1500 - min(1, max(0, (e.pos[0] - 960) / 140)) * 1400)
        if e.type == pygame.KEYDOWN and self.my_turn():
            self.human_key(e)

    def run(self):
        while True:
            for e in pygame.event.get():
                self.handle(e)
            self.poll_job()
            g, now = self.game, pygame.time.get_ticks()
            if not g.game_over and not self.busy and now - self.last > self.delay:
                if (self.mode == "aivai" and self.playing) or (self.mode == "human" and g.current_player == 1):
                    self.ai_turn()
            self.draw()
            self.clock.tick(30)


if __name__ == "__main__":
    App().run()