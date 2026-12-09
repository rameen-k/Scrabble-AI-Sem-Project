"""
FILE PURPOSE:
Split-screen Pygame workbench for the Scrabble AI project.
LEFT  : 15x15 board, bonus squares, tiles, racks, ghost previews, Winner Card.
RIGHT : Live AI search tree (with hover tooltips), telemetry cards, scrollable move log,
        and mini live score trajectory.
TOP   : Mode, algorithm, playback, hint, human controls, and Live Round Graphs.

Run from PROJECT ROOT:
  python -m ui.pygame_app
"""

import json
import math
import os
import random
import sys
import threading
import time

import pygame

from agents.base import AgentAction
from agents.beam_agent import BeamSearchAgent
from agents.greedy_agent import GreedyAgent
from agents.heuristic_agent import HeuristicAgent
from agents.mock_agent import MockAgent
from agents.random_agent import RandomAgent
from engine.board import BOARD_SIZE, Move
from engine.game import ScrabbleGame, _collect_formed_words, calculate_move_details
from engine.lexicon import load_dictionary
from engine.movegen import find_all_moves
from engine.tiles import get_tile_points

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SESSION_FILE = os.path.join(ROOT, "session_rounds.json")

# --------------------------------------------------------------------------- #
# Layout + colours
# --------------------------------------------------------------------------- #
W, H = 1280, 780
CELL = 37
BX, BY = 34, 104
PX = 640
TREE_AREA = (PX, 120, 1260, 412)
RACK_X = (34, 355)
RACK_Y, RACK_TILE = 706, 35
GOLD = (240, 180, 40)
ORANGE = (255, 140, 0)
CYAN = (70, 190, 235)
GREEN = (72, 199, 142)
RED = (235, 87, 87)
PURPLE = (168, 130, 255)
BG, PANEL, TEXT, DIM = (22, 24, 30), (33, 36, 46), (230, 232, 240), (140, 146, 160)
BONUS_COL = {
    "TW": (196, 58, 58),
    "DW": (232, 150, 165),
    "TL": (48, 108, 190),
    "DL": (140, 196, 228),
    None: (46, 94, 70),
}
TILE_COL, TILE_EDGE = (238, 214, 150), (160, 128, 70)

# --------------------------------------------------------------------------- #
# Dictionary + move generation (real engine)
# --------------------------------------------------------------------------- #
WORDS: set = set()
PREFIXES: set = set()


def generate_moves(board, rack):
    moves = find_all_moves(board, rack, WORDS, PREFIXES)
    for m in moves:
        m.score, m.cross_words = calculate_move_details(board, m)
    return moves


def _safe_agent(factory, fallback_name, beam):
    try:
        return factory()
    except Exception:
        return MockAgent(fallback_name, beam)


ALGOS = {
    "Random": lambda: RandomAgent(),
    "Greedy": lambda: GreedyAgent(),
    "Heuristic": lambda: _safe_agent(lambda: HeuristicAgent(), "Heuristic (mock)", 2),
    "Beam Search": lambda: _safe_agent(
        lambda: BeamSearchAgent(move_generator=generate_moves, beam_width=4),
        "Beam Search (mock)",
        3,
    ),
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
        self.screen = pygame.display.set_mode((W, H), pygame.SCALED | pygame.RESIZABLE)
        pygame.display.set_caption("Scrabble AI Workbench")
        mk = lambda n, b=False: pygame.font.SysFont("arial", n, bold=b)
        self.f_s, self.f_m, self.f_b, self.f_t, self.f_xs = (
            mk(13),
            mk(15, True),
            mk(19, True),
            mk(22, True),
            mk(10, True),
        )
        self.f_xl = mk(28, True)
        self.clock = pygame.time.Clock()
        self._load_dictionary()

        self.mode = "aivai"
        self.algo = ["Beam Search", "Greedy"]
        self.agents = [ALGOS[a]() for a in self.algo]
        self.playing, self.delay, self.last = False, 700, 0
        self.shown, self.shown_label, self.hint = None, "", None
        self.gen_ms = 0.0
        self.status = ""

        # Human placement & exchange state
        self.pending, self.sel, self.blank_at = [], None, None
        self.exchange_mode = False
        self.exchange_sel = set()
        self.preview_info = None

        # Saved round history (loaded from session_rounds.json if present)
        self.saved_rounds = self._load_saved_rounds()
        self.round_num = len(self.saved_rounds)
        self.score_curve = [[0], [0]]
        self.turn_points = [[], []]
        self.turn_ms = [[], []]
        self._game_recorded = False
        self.hide_winner_modal = False

        self.tree_node_rects = {}
        self.log_scroll = 0
        self.show_charts = False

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

    def _load_saved_rounds(self):
        if os.path.exists(SESSION_FILE):
            try:
                with open(SESSION_FILE, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if isinstance(data, list):
                    return data
            except Exception:
                pass
        return []

    def _persist_rounds(self):
        try:
            with open(SESSION_FILE, "w", encoding="utf-8") as f:
                json.dump(self.saved_rounds, f, indent=2)
        except Exception:
            pass

    def clear_saved_rounds(self):
        self.saved_rounds = []
        self.round_num = 1 if not self._game_recorded else 0
        if os.path.exists(SESSION_FILE):
            try:
                os.remove(SESSION_FILE)
            except Exception:
                pass

    def _player_label(self, p: int) -> str:
        if self.mode == "human" and p == 0:
            return "Human"
        return self.algo[p]

    def _record_finished_game(self):
        g = self.game
        if not g.game_over or self._game_recorded:
            return
        self._game_recorded = True
        self.playing = False
        self.hide_winner_modal = False

        p1_name = self._player_label(0)
        p2_name = self._player_label(1)
        if g.winner == 0:
            winner_str = f"P1 ({p1_name})"
        elif g.winner == 1:
            winner_str = f"P2 ({p2_name})"
        else:
            winner_str = "Tie"

        round_record = {
            "round": len(self.saved_rounds) + 1,
            "p1_name": p1_name,
            "p2_name": p2_name,
            "p1_score": g.scores[0],
            "p2_score": g.scores[1],
            "winner": g.winner,
            "winner_label": winner_str,
            "margin": abs(g.scores[0] - g.scores[1]),
            "p1_avg_ms": round(sum(self.turn_ms[0]) / max(1, len(self.turn_ms[0])), 2),
            "p2_avg_ms": round(sum(self.turn_ms[1]) / max(1, len(self.turn_ms[1])), 2),
            "p1_curve": list(self.score_curve[0]),
            "p2_curve": list(self.score_curve[1]),
        }
        self.saved_rounds.append(round_record)
        self._persist_rounds()

    # ---- game / controls --------------------------------------------------- #
    def new_game(self):
        self.gen += 1
        self.round_num = len(self.saved_rounds) + 1
        self.game = ScrabbleGame(("Player 1", "Player 2"), seed=random.randrange(10**6), lexicon=WORDS)
        self.playing, self.shown, self.hint, self.busy = False, None, None, None
        self.pending, self.sel, self.blank_at, self.last_cells = [], None, None, set()
        self.exchange_mode, self.exchange_sel, self.preview_info = False, set(), None
        self.score_curve = [[0], [0]]
        self.turn_points = [[], []]
        self.turn_ms = [[], []]
        self._game_recorded = False
        self.hide_winner_modal = False
        self.log_scroll = 0
        self.status = ""
        self.last = pygame.time.get_ticks()

    def _buttons(self):
        human = lambda: self.mode == "human" and not self.show_charts
        in_game = lambda: not self.show_charts
        in_charts = lambda: self.show_charts
        modal_open = lambda: not self.show_charts and self.game is not None and self.game.game_over and not self.hide_winner_modal

        B = [
            Button((20, 10, 96, 34), "AI vs AI", lambda b: self.set_mode("aivai"), lambda: 1 if self.mode == "aivai" else 0, visible=in_game),
            Button((122, 10, 114, 34), "AI vs Human", lambda b: self.set_mode("human"), lambda: 1 if self.mode == "human" else 0, visible=in_game),
        ]
        for name, x, w in (("Random", 268, 76), ("Greedy", 350, 76), ("Heuristic", 432, 88), ("Beam Search", 526, 98)):
            B.append(
                Button(
                    (x, 10, w, 34),
                    name,
                    lambda b, n=name: self.pick_algo(n, b),
                    lambda n=name: 2 if self.algo[1] == n else (1 if (self.algo[0] == n and self.mode != "human") else 0),
                    visible=in_game,
                )
            )
        B += [
            Button((650, 10, 64, 34), "Play", lambda b: self.toggle_play(), lambda: 1 if self.playing else 0, visible=in_game),
            Button((720, 10, 64, 34), "Step", lambda b: self.step(), visible=in_game),
            Button((790, 10, 66, 34), "Reset", lambda b: self.new_game(), visible=in_game),
            Button((1120, 10, 140, 34), f"Live Graphs ({len(self.saved_rounds)})", lambda b: self.toggle_charts(), lambda: 1 if self.show_charts else 0),
            Button((20, 10, 140, 34), "Clear Saved Rounds", lambda b: self.clear_saved_rounds(), visible=in_charts),
        ]

        for label, name, x, w in (
            ("Hint: Greedy", "Greedy", 20, 96),
            ("Hint: Heuristic", "Heuristic", 122, 114),
            ("Hint: Beam", "Beam Search", 242, 92),
        ):
            B.append(Button((x, 52, w, 34), label, lambda b, n=name: self.get_hint(n), visible=human))
        B += [
            Button((340, 52, 78, 34), "Play Hint", lambda b: self.play_hint(), visible=human),
            Button((424, 52, 66, 34), "Submit", lambda b: self.submit(), visible=human),
            Button((496, 52, 66, 34), "Recall", lambda b: self.recall_all(), visible=human),
            Button((568, 52, 76, 34), "Exchange", lambda b: self.toggle_exchange(), lambda: 1 if self.exchange_mode else 0, visible=human),
            Button((650, 52, 54, 34), "Pass", lambda b: self.human_pass(), visible=human),
            Button((710, 52, 66, 34), "Shuffle", lambda b: self.shuffle_rack(), visible=human),
        ]

        # Winner overlay buttons
        cx = BX + (BOARD_SIZE * CELL) // 2
        cy = BY + (BOARD_SIZE * CELL) // 2
        B += [
            Button((cx - 175, cy + 62, 115, 36), "Next Round", lambda b: self.new_game(), state=lambda: 1, visible=modal_open),
            Button((cx - 48, cy + 62, 115, 36), "Compare Rounds", lambda b: self.toggle_charts(), state=lambda: 2, visible=modal_open),
            Button((cx + 79, cy + 62, 96, 36), "View Board", lambda b: setattr(self, "hide_winner_modal", True), visible=modal_open),
        ]
        self.buttons = B

    def toggle_charts(self):
        self.show_charts = not self.show_charts

    def set_mode(self, m):
        self.mode = m
        self.new_game()

    def pick_algo(self, name, btn):
        i = 1 if (self.mode == "human" or btn == 3) else 0
        self.algo[i] = name
        self.agents[i] = ALGOS[name]()

    def toggle_play(self):
        self.playing = not self.playing

    def my_turn(self):
        g = self.game
        return self.mode == "human" and g.current_player == 0 and not g.game_over and not self.busy and not self.show_charts

    # ---- background jobs ----------------------------------------------------- #
    def start_job(self, fn, done, label):
        job = {"gen": self.gen, "result": None, "error": None, "done": False}

        def run():
            try:
                job["result"] = fn()
            except Exception as e:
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
        if act.compute_time_ms in (0.0, 14.2):
            act.compute_time_ms = (time.perf_counter() - t1) * 1000
        return act, gen_ms

    # ---- turns ----------------------------------------------------------------- #
    def ai_turn(self):
        g = self.game
        if self.busy or g.game_over:
            return
        p, agent = g.current_player, self.agents[g.current_player]
        board, rack, bag = g.board.clone(), list(g.racks[p]), g.bag.remaining()
        self.start_job(
            lambda: self._think(agent, board, rack, bag),
            lambda res, p=p, agent=agent: self.finish_ai(res, p, agent),
            f"P{p + 1} ({agent.name}) is thinking...",
        )

    def finish_ai(self, res, p, agent):
        act, self.gen_ms = res
        self.shown, self.shown_label, self.hint = act, f"P{p + 1} · {agent.name}", None
        self.apply_action(act)

    def apply_action(self, act: AgentAction):
        g = self.game
        p = g.current_player
        prev_score = g.scores[p]
        try:
            if act.action_type == "PLAY" and act.move:
                g.play_move(act.move)
                self.last_cells = {(r, c) for r, c, _, _ in act.move.placements}
            elif act.action_type == "EXCHANGE" and act.exchange_tiles:
                g.exchange_tiles(act.exchange_tiles)
            else:
                g.pass_turn()
        except ValueError:
            g.pass_turn()

        gained = g.scores[p] - prev_score
        self.score_curve[p].append(g.scores[p])
        self.turn_points[p].append(gained)
        self.turn_ms[p].append(act.compute_time_ms)
        self._record_finished_game()
        self.log_scroll = 0
        self.last = pygame.time.get_ticks()

    def step(self):
        if not self.show_charts and (self.mode == "aivai" or self.game.current_player == 1):
            self.ai_turn()

    def get_hint(self, name):
        if not self.my_turn():
            return
        g, agent = self.game, ALGOS[name]()
        board, rack, bag = g.board.clone(), list(g.racks[0]), g.bag.remaining()

        def done(res):
            act, self.gen_ms = res
            self.hint, self.shown, self.shown_label = act, act, f"HINT · {agent.name}"
            self.status = "Hint ready (orange ghost tiles). Click 'Play Hint' to play it." if act.move else "No valid word found."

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

    def shuffle_rack(self):
        if self.my_turn() and not self.pending:
            random.shuffle(self.game.racks[0])
            self.sel = None

    def toggle_exchange(self):
        if not self.my_turn():
            return
        if not self.exchange_mode:
            if self.game.bag.remaining() < 7:
                self.status = "Cannot exchange: fewer than 7 tiles left in the bag."
                return
            self.recall_all()
            self.exchange_mode = True
            self.exchange_sel = set()
            self.status = "Exchange mode: click rack tiles to swap, then click 'Exchange' again."
        else:
            if not self.exchange_sel:
                self.exchange_mode = False
                self.status = ""
                return
            tiles = [self.game.racks[0][i] for i in sorted(self.exchange_sel)]
            self.exchange_mode = False
            self.exchange_sel = set()
            self.status = f"Exchanged {len(tiles)} tile(s)."
            self.apply_action(AgentAction("EXCHANGE", exchange_tiles=tiles))

    # ---- human tile placement + live validation ----------------------------- #
    def recall_all(self):
        self.pending, self.sel, self.blank_at, self.preview_info, self.status = [], None, None, None, ""
        self.exchange_mode, self.exchange_sel = False, set()

    def _build_pending_move(self):
        if not self.pending:
            return None, ""
        rows = {p[0] for p in self.pending}
        cols = {p[1] for p in self.pending}
        placements = [(r, c, l, b) for r, c, l, b, _ in self.pending]
        if len(rows) == 1 and len(cols) > 1:
            direction = "H"
        elif len(cols) == 1 and len(rows) > 1:
            direction = "V"
        elif len(self.pending) == 1:
            r, c = placements[0][:2]
            direction = "H" if (self.game.board.get_tile(r, c - 1) or self.game.board.get_tile(r, c + 1)) else "V"
        else:
            return None, "Tiles must align in one row or column"
        move = Move(word="", row=min(rows), col=min(cols), direction=direction, placements=placements)
        try:
            _, main, cross = _collect_formed_words(self.game.board, move)
            move.word = (main or cross[0])[0] if (main or cross) else ""
        except Exception:
            pass
        ok, msg = self.game.validate_move(0, move)
        if not ok:
            return None, msg
        score, _ = calculate_move_details(self.game.board, move)
        move.score = score
        return move, f"{move.word} (+{score} pts)"

    def _refresh_preview(self):
        if not self.pending:
            self.preview_info = None
            return
        mv, info = self._build_pending_move()
        self.preview_info = (mv is not None, info)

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
        if i is not None:
            if self.exchange_mode:
                if i in self.exchange_sel:
                    self.exchange_sel.remove(i)
                else:
                    self.exchange_sel.add(i)
                return
            if i in self.free_rack_indices():
                self.sel = None if self.sel == i else i
                return

        if self.exchange_mode:
            return

        cell = self.board_cell(pos)
        if not cell:
            return
        r, c = cell
        existing = self.pending_at(r, c)
        if existing:
            self.pending.remove(existing)
            self._refresh_preview()
        elif self.sel is not None and self.game.board.get_tile(r, c) is None:
            letter = self.game.racks[0][self.sel]
            if letter == "?":
                self.blank_at = (self.sel, r, c)
                self.status = "Blank tile: press a letter key A-Z (Esc cancels)."
            else:
                self.pending.append((r, c, letter, False, self.sel))
                self.sel = None
                self.status = ""
                self._refresh_preview()

    def human_key(self, e):
        if self.blank_at:
            if e.key == pygame.K_ESCAPE:
                self.blank_at, self.status = None, ""
            elif e.unicode and e.unicode.isalpha() and e.unicode.isascii():
                idx, r, c = self.blank_at
                self.pending.append((r, c, e.unicode.upper(), True, idx))
                self.blank_at, self.sel, self.status = None, None, ""
                self._refresh_preview()
            return
        if e.key == pygame.K_RETURN:
            self.submit()
        elif e.key == pygame.K_BACKSPACE and self.pending:
            self.pending.pop()
            self._refresh_preview()

    def submit(self):
        if not self.my_turn() or self.exchange_mode:
            return
        if not self.pending:
            self.status = "Place at least one tile first."
            return
        move, msg = self._build_pending_move()
        if move is None:
            self.status = f"Not allowed: {msg}"
            return
        prev_score = self.game.scores[0]
        self.game.play_move(move)
        self.score_curve[0].append(self.game.scores[0])
        self.turn_points[0].append(self.game.scores[0] - prev_score)
        self.turn_ms[0].append(0.0)
        self._record_finished_game()
        self.last_cells = {(r, c) for r, c, _, _ in move.placements}
        self.pending, self.sel, self.hint, self.preview_info = [], None, None, None
        self.status = f"You played {move.word} for {move.score} pts."
        self.last = pygame.time.get_ticks()

    # ---- drawing: board, winner modal, racks, tree, log ---------------------- #
    def text(self, s, pos, font=None, col=TEXT, center=False):
        img = (font or self.f_s).render(s, True, col)
        self.screen.blit(img, img.get_rect(center=pos) if center else pos)

    def draw_tile(self, x, y, size, letter, edge=TILE_EDGE, ghost=False, blank=False, selected=False, swap_sel=False):
        surf = pygame.Surface((size, size), pygame.SRCALPHA)
        body = (255, 170, 60, 150) if ghost else ((165, 210, 255) if swap_sel else TILE_COL)
        pygame.draw.rect(surf, body, surf.get_rect().inflate(-3, -3), border_radius=5)
        pygame.draw.rect(surf, edge, surf.get_rect().inflate(-3, -3), 3 if (selected or swap_sel) else 2, border_radius=5)
        self.screen.blit(surf, (x, y))
        if letter:
            col = (90, 100, 150) if blank else (40, 30, 10)
            self.text(letter, (x + size // 2, y + size // 2 - 1), self.f_b, col, center=True)
            if letter != "?" and not blank:
                self.text(str(get_tile_points(letter)), (x + size - 8, y + size - 8), self.f_xs, (80, 60, 20), center=True)

    def draw_star(self, cx, cy, radius):
        pts = []
        for i in range(10):
            ang = math.pi / 2 + i * math.pi / 5
            rad = radius if i % 2 == 0 else radius * 0.45
            pts.append((cx + rad * math.cos(ang), cy - rad * math.sin(ang)))
        pygame.draw.polygon(self.screen, (255, 255, 255), pts)

    def draw_board(self):
        g = self.game
        for i in range(BOARD_SIZE):
            self.text(chr(ord("A") + i), (BX + i * CELL + CELL // 2, BY - 10), self.f_xs, DIM, center=True)
            self.text(str(i + 1), (BX - 13, BY + i * CELL + CELL // 2), self.f_xs, DIM, center=True)

        for r in range(BOARD_SIZE):
            for c in range(BOARD_SIZE):
                x, y = BX + c * CELL, BY + r * CELL
                b = g.board.bonuses[r][c]
                pygame.draw.rect(self.screen, BONUS_COL[b], (x, y, CELL, CELL))
                pygame.draw.rect(self.screen, (20, 50, 38), (x, y, CELL, CELL), 1)
                if not g.board.get_tile(r, c):
                    if (r, c) == (7, 7):
                        self.draw_star(x + CELL // 2, y + CELL // 2, 11)
                    elif b:
                        self.text(b, (x + CELL // 2, y + CELL // 2), self.f_xs, (255, 255, 255), center=True)

        for r in range(BOARD_SIZE):
            for c in range(BOARD_SIZE):
                t = g.board.get_tile(r, c)
                if t:
                    self.draw_tile(
                        BX + c * CELL,
                        BY + r * CELL,
                        CELL,
                        t.letter,
                        GOLD if (r, c) in self.last_cells else TILE_EDGE,
                        blank=t.is_blank,
                    )

        if self.hint and self.hint.move:
            for r, c, l, b in self.hint.move.placements:
                self.draw_tile(BX + c * CELL, BY + r * CELL, CELL, l, ORANGE, ghost=True, blank=b)

        for r, c, l, b, _ in self.pending:
            self.draw_tile(BX + c * CELL, BY + r * CELL, CELL, l, ORANGE, blank=b, selected=True)

        if self.preview_info:
            ok, label = self.preview_info
            badge = pygame.Rect(BX + 350, BY + BOARD_SIZE * CELL + 8, 238, 24)
            pygame.draw.rect(self.screen, (30, 68, 52) if ok else (78, 34, 38), badge, border_radius=6)
            self.text(label[:32], badge.center, self.f_s, GREEN if ok else RED, center=True)

        # Prominent Winner Overlay Card when game finishes
        if g.game_over and not self.hide_winner_modal:
            bw = BOARD_SIZE * CELL
            overlay = pygame.Surface((bw, bw), pygame.SRCALPHA)
            overlay.fill((14, 16, 22, 195))
            self.screen.blit(overlay, (BX, BY))

            cx, cy = BX + bw // 2, BY + bw // 2
            card = pygame.Rect(cx - 205, cy - 125, 410, 245)
            pygame.draw.rect(self.screen, (28, 32, 44), card, border_radius=12)
            pygame.draw.rect(self.screen, GOLD, card, 3, border_radius=12)

            p1_name, p2_name = self._player_label(0), self._player_label(1)
            margin = abs(g.scores[0] - g.scores[1])
            if g.winner == 0:
                headline = f"WINNER: P1 ({p1_name})"
                head_col = CYAN
            elif g.winner == 1:
                headline = f"WINNER: P2 ({p2_name})"
                head_col = ORANGE
            else:
                headline = "MATCH TIED!"
                head_col = GOLD

            self.text(f"ROUND #{len(self.saved_rounds)} COMPLETE", (cx, card.y + 24), self.f_m, DIM, center=True)
            self.text(headline, (cx, card.y + 62), self.f_xl, head_col, center=True)
            self.text(
                f"P1 ({p1_name}): {g.scores[0]}   vs   P2 ({p2_name}): {g.scores[1]}",
                (cx, card.y + 104),
                self.f_b,
                TEXT,
                center=True,
            )
            sub = f"Victory Margin: +{margin} pts  (Saved to session_rounds.json)" if g.winner is not None else "Equal Final Scores (Saved)"
            self.text(sub, (cx, card.y + 134), self.f_s, GREEN, center=True)

    def draw_rack(self, p):
        g, x = self.game, RACK_X[p]
        active = g.current_player == p and not g.game_over
        won = g.game_over and g.winner == p
        name = self._player_label(p)
        tag = "  [WINNER]" if won else ""
        col = GREEN if won else (GOLD if active else DIM)
        self.text(f"P{p + 1} · {name}   Score: {g.scores[p]}{tag}", (x, RACK_Y - 22), self.f_m, col)
        hidden = self.mode == "human" and p == 1 and not g.game_over
        free = self.free_rack_indices() if (p == 0 and self.mode == "human") else range(len(g.racks[p]))
        for i, letter in enumerate(g.racks[p]):
            if i not in free:
                continue
            tx = x + i * (RACK_TILE + 2)
            if hidden:
                self.draw_tile(tx, RACK_Y, RACK_TILE, "?")
            else:
                swap_sel = p == 0 and self.exchange_mode and i in self.exchange_sel
                sel = p == 0 and not self.exchange_mode and self.sel == i
                edge = CYAN if swap_sel else (ORANGE if sel else TILE_EDGE)
                self.draw_tile(tx, RACK_Y, RACK_TILE, letter, edge, selected=sel, swap_sel=swap_sel)

    def draw_tree(self):
        x0, y0, x1, y1 = TREE_AREA
        pygame.draw.rect(self.screen, PANEL, (PX, 96, 620, y1 - 96 + 4), border_radius=8)
        title = "LIVE SEARCH TREE" + (f"   —   {self.shown_label}" if self.shown else "")
        self.text(title, (PX + 12, 102), self.f_m)

        self.tree_node_rects.clear()
        if self.busy:
            self.text(self.busy, (PX + 310, 265), self.f_m, GOLD, center=True)
            return
        if not self.shown or len(self.shown.search_tree) < 2:
            msg = "Press Step (or Play) to watch an AI think" if not self.shown else "No search tree for this action (exchange / pass)"
            self.text(msg, (PX + 310, 265), self.f_m, DIM, center=True)
            return

        nodes = {n.node_id: n for n in self.shown.search_tree if n.depth <= 3}
        d1 = sorted((n for n in nodes.values() if n.depth == 1), key=lambda n: (n.status != "chosen", -n.eval_score))[:8]
        keep = {0} | {n.node_id for n in d1}
        for _ in range(2):
            keep |= {n.node_id for n in nodes.values() if n.parent_id in keep}

        col_x = lambda d: x0 + 10 + d * 152
        wid = lambda d: 74 if d == 0 else 116
        pos = {0: (col_x(0), (y0 + y1) / 2)}
        d1.sort(key=lambda n: (n.status != "chosen", n.status == "pruned", -n.eval_score))
        step = (y1 - y0 - 24) / max(1, len(d1))
        for i, n in enumerate(d1):
            pos[n.node_id] = (col_x(1), y0 + 12 + step * (i + 0.5))

        for d in (2, 3):
            groups = {}
            for n in nodes.values():
                if n.depth == d and n.node_id in keep and n.parent_id in pos:
                    groups.setdefault(n.parent_id, []).append(n)
            for pid, kids in groups.items():
                for j, k in enumerate(kids[:3]):
                    pos[k.node_id] = (col_x(d), pos[pid][1] + (j - (min(3, len(kids)) - 1) / 2) * 22)

        for n in nodes.values():
            if n.node_id in pos and n.parent_id in pos:
                (ax, ay), (bx, by) = pos[n.parent_id], pos[n.node_id]
                ch = n.status == "chosen"
                pygame.draw.line(
                    self.screen,
                    GOLD if ch else (70, 74, 90),
                    (ax + wid(nodes[n.parent_id].depth), ay),
                    (bx, by),
                    3 if ch else 1,
                )

        hovered_node = None
        mpos = pygame.mouse.get_pos()
        for n in nodes.values():
            if n.node_id not in pos:
                continue
            x, y = pos[n.node_id]
            rect = pygame.Rect(int(x), int(y) - 11, wid(n.depth), 22)
            self.tree_node_rects[n.node_id] = (rect, n)
            if rect.collidepoint(mpos):
                hovered_node = (rect, n)
            fill = {"chosen": GOLD, "explored": (70, 96, 140), "pruned": (60, 40, 44)}.get(n.status, (70, 96, 140))
            pygame.draw.rect(self.screen, fill, rect, border_radius=6)
            if rect.collidepoint(mpos):
                pygame.draw.rect(self.screen, CYAN, rect, 2, border_radius=6)
            label = "ROOT" if n.depth == 0 else f"{n.word[:9]} {n.raw_score}"
            col = (30, 20, 0) if n.status == "chosen" else (TEXT if n.status != "pruned" else (150, 110, 110))
            self.text(label, (rect.centerx - (6 if n.status == "pruned" else 0), rect.centery), self.f_s, col, center=True)
            if n.status == "pruned":
                self.text("X", (rect.right - 10, rect.centery), self.f_m, RED, center=True)

        endgame_active = self.game.bag.remaining() == 0 and "Beam" in self.shown_label
        footer = (
            f"EXACT ENDGAME SOLVER ACTIVE (0 tiles in bag)  |  move generation: {self.gen_ms:.0f} ms"
            if endgame_active
            else f"gold = chosen  |  hover node for details  |  move gen: {self.gen_ms:.0f} ms"
        )
        self.text(footer, (PX + 12, y1 - 6), self.f_xs, GOLD if endgame_active else DIM)

        if hovered_node and hovered_node[1].depth > 0:
            rect, n = hovered_node
            tip = f"{n.word} | Raw: {n.raw_score} pts | Eval: {n.eval_score:.2f} | {n.status.upper()}"
            tw = self.f_s.size(tip)[0] + 16
            tx = min(W - tw - 16, max(PX, rect.x))
            ty = max(98, rect.y - 26)
            pygame.draw.rect(self.screen, (18, 20, 26), (tx, ty, tw, 22), border_radius=5)
            pygame.draw.rect(self.screen, CYAN, (tx, ty, tw, 22), 1, border_radius=5)
            self.text(tip, (tx + 8, ty + 3), self.f_s, TEXT)

    def draw_metrics(self):
        a = self.shown
        ev = next((n.eval_score for n in (a.search_tree if a else []) if n.depth == 1 and n.status == "chosen"), 0.0)
        vals = [
            ("Nodes Evaluated", str(a.candidates_evaluated) if a else "0"),
            ("Outside Beam", str(a.branches_pruned) if a else "0"),
            ("Eval / Time (ms)", f"{ev:.1f} / {a.compute_time_ms:.0f}" if a else "–"),
        ]
        for i, (lab, val) in enumerate(vals):
            r = pygame.Rect(PX + i * 210, 424, 200, 56)
            pygame.draw.rect(self.screen, PANEL, r, border_radius=8)
            self.text(lab, (r.centerx, r.y + 14), self.f_s, DIM, center=True)
            self.text(val, (r.centerx, r.y + 38), self.f_t, TEXT, center=True)

    # ---- dynamic graph helpers (pure Pygame) -------------------------------- #
    def _draw_line_chart(self, rect, title, series_list, y_unit="", integer_y=True):
        pygame.draw.rect(self.screen, (25, 28, 36), rect, border_radius=8)
        pygame.draw.rect(self.screen, (52, 56, 70), rect, 1, border_radius=8)
        self.text(title, (rect.x + 12, rect.y + 8), self.f_m, TEXT)

        lx = rect.right - 12
        for label, vals, col in reversed(series_list):
            lw = self.f_xs.size(label)[0] + 18
            lx -= lw
            pygame.draw.circle(self.screen, col, (lx + 5, rect.y + 16), 4)
            self.text(label, (lx + 13, rect.y + 10), self.f_xs, col)

        gx0, gy0 = rect.x + 46, rect.y + 36
        gx1, gy1 = rect.right - 16, rect.bottom - 26
        gw, gh = max(20, gx1 - gx0), max(20, gy1 - gy0)

        all_vals = [v for _, vals, _ in series_list for v in vals]
        max_x = max([1] + [len(vals) - 1 for _, vals, _ in series_list])
        max_y = max([10.0] + [float(v) for v in all_vals]) * 1.12

        for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
            yy = int(gy1 - frac * gh)
            pygame.draw.line(self.screen, (40, 44, 56), (gx0, yy), (gx1, yy), 1)
            val = frac * max_y
            lbl = f"{int(round(val))}{y_unit}" if integer_y else f"{val:.1f}{y_unit}"
            self.text(lbl, (rect.x + 6, yy - 6), self.f_xs, DIM)

        step_x = max(1, max_x // 8)
        for t in range(0, max_x + 1, step_x):
            xx = int(gx0 + (t / max_x) * gw)
            self.text(f"T{t}", (xx, gy1 + 6), self.f_xs, DIM, center=True)

        for _, vals, col in series_list:
            if len(vals) >= 2:
                pts = [(int(gx0 + (t / max_x) * gw), int(gy1 - (v / max_y) * gh)) for t, v in enumerate(vals)]
                pygame.draw.lines(self.screen, col, False, pts, 2)
                for pt in pts:
                    pygame.draw.circle(self.screen, col, pt, 3)
            elif len(vals) == 1:
                pt = (gx0, int(gy1 - (vals[0] / max_y) * gh))
                pygame.draw.circle(self.screen, col, pt, 4)

    def _get_display_rounds(self):
        """Returns all saved rounds plus the active round if in progress."""
        rounds = list(self.saved_rounds)
        if not self._game_recorded and (len(self.score_curve[0]) > 1 or len(self.score_curve[1]) > 1):
            rounds.append(
                {
                    "round": len(rounds) + 1,
                    "p1_name": self._player_label(0),
                    "p2_name": self._player_label(1),
                    "p1_score": self.game.scores[0],
                    "p2_score": self.game.scores[1],
                    "winner": 0 if self.game.scores[0] > self.game.scores[1] else (1 if self.game.scores[1] > self.game.scores[0] else None),
                    "winner_label": "Live",
                    "margin": abs(self.game.scores[0] - self.game.scores[1]),
                    "in_progress": True,
                }
            )
        return rounds[-12:]  # show up to latest 12 rounds cleanly

    def _draw_rounds_grouped_bars(self, rect):
        """Panel 2: Compares P1 vs P2 final scores across every saved round."""
        pygame.draw.rect(self.screen, (25, 28, 36), rect, border_radius=8)
        pygame.draw.rect(self.screen, (52, 56, 70), rect, 1, border_radius=8)
        self.text("2. ROUND-BY-ROUND SCORE COMPARISON (SAVED ROUNDS)", (rect.x + 12, rect.y + 8), self.f_m, TEXT)
        self.text("■ P1", (rect.right - 92, rect.y + 10), self.f_xs, CYAN)
        self.text("■ P2", (rect.right - 48, rect.y + 10), self.f_xs, ORANGE)

        rounds = self._get_display_rounds()
        if not rounds:
            self.text("Play a round to compare saved round scores", rect.center, self.f_s, DIM, center=True)
            return

        gx0, gy0 = rect.x + 44, rect.y + 40
        gx1, gy1 = rect.right - 16, rect.bottom - 34
        gw, gh = max(20, gx1 - gx0), max(20, gy1 - gy0)
        max_y = max([100] + [max(r["p1_score"], r["p2_score"]) for r in rounds]) * 1.18

        for frac in (0.0, 0.5, 1.0):
            yy = int(gy1 - frac * gh)
            pygame.draw.line(self.screen, (40, 44, 56), (gx0, yy), (gx1, yy), 1)
            self.text(str(int(round(frac * max_y))), (rect.x + 8, yy - 6), self.f_xs, DIM)

        slot_w = gw / len(rounds)
        bar_w = max(6, min(22, int(slot_w * 0.34)))
        for idx, r in enumerate(rounds):
            cx = gx0 + (idx + 0.5) * slot_w
            h1 = int((r["p1_score"] / max_y) * gh)
            h2 = int((r["p2_score"] / max_y) * gh)
            r1 = pygame.Rect(int(cx - bar_w - 2), gy1 - h1, bar_w, h1)
            r2 = pygame.Rect(int(cx + 2), gy1 - h2, bar_w, h2)
            pygame.draw.rect(self.screen, CYAN, r1, border_radius=3)
            pygame.draw.rect(self.screen, ORANGE, r2, border_radius=3)

            # Score labels + crown 'W' above winner
            self.text(str(r["p1_score"]), (r1.centerx, r1.y - 11), self.f_xs, CYAN, center=True)
            self.text(str(r["p2_score"]), (r2.centerx, r2.y - 11), self.f_xs, ORANGE, center=True)
            if r["winner"] == 0:
                self.text("W", (r1.centerx, r1.y - 22), self.f_xs, GOLD, center=True)
            elif r["winner"] == 1:
                self.text("W", (r2.centerx, r2.y - 22), self.f_xs, GOLD, center=True)

            tag = f"R{r['round']}*" if r.get("in_progress") else f"R{r['round']}"
            self.text(tag, (int(cx), gy1 + 6), self.f_xs, TEXT, center=True)
            match_short = f"{r['p1_name'][:3]}v{r['p2_name'][:3]}"
            self.text(match_short, (int(cx), gy1 + 19), self.f_xs, DIM, center=True)

    def _draw_round_margins_chart(self, rect):
        """Panel 3: Diverging bar chart showing winning margin (P1 - P2) per round."""
        pygame.draw.rect(self.screen, (25, 28, 36), rect, border_radius=8)
        pygame.draw.rect(self.screen, (52, 56, 70), rect, 1, border_radius=8)
        self.text("3. VICTORY MARGIN PER ROUND (P1 − P2)", (rect.x + 12, rect.y + 8), self.f_m, TEXT)
        self.text("▲ P1 Won", (rect.right - 135, rect.y + 10), self.f_xs, CYAN)
        self.text("▼ P2 Won", (rect.right - 68, rect.y + 10), self.f_xs, ORANGE)

        rounds = self._get_display_rounds()
        if not rounds:
            self.text("No round margins recorded yet", rect.center, self.f_s, DIM, center=True)
            return

        gx0, gy0 = rect.x + 44, rect.y + 38
        gx1, gy1 = rect.right - 16, rect.bottom - 26
        gw, gh = max(20, gx1 - gx0), max(20, gy1 - gy0)
        mid_y = (gy0 + gy1) // 2

        diffs = [r["p1_score"] - r["p2_score"] for r in rounds]
        max_abs = max([25] + [abs(d) for d in diffs]) * 1.25

        pygame.draw.line(self.screen, (90, 96, 115), (gx0, mid_y), (gx1, mid_y), 1)
        self.text(f"+{int(max_abs)}", (rect.x + 6, gy0), self.f_xs, DIM)
        self.text("0", (rect.x + 18, mid_y - 6), self.f_xs, DIM)
        self.text(f"-{int(max_abs)}", (rect.x + 6, gy1 - 12), self.f_xs, DIM)

        slot_w = gw / len(rounds)
        bar_w = max(8, min(28, int(slot_w * 0.5)))
        for idx, (r, d) in enumerate(zip(rounds, diffs)):
            cx = int(gx0 + (idx + 0.5) * slot_w)
            bh = int((abs(d) / max_abs) * (gh / 2))
            if d >= 0:
                brect = pygame.Rect(cx - bar_w // 2, mid_y - bh, bar_w, max(2, bh))
                pygame.draw.rect(self.screen, CYAN, brect, border_radius=3)
                self.text(f"+{d}", (cx, brect.y - 11), self.f_xs, CYAN, center=True)
            else:
                brect = pygame.Rect(cx - bar_w // 2, mid_y, bar_w, max(2, bh))
                pygame.draw.rect(self.screen, ORANGE, brect, border_radius=3)
                self.text(f"{d}", (cx, brect.bottom + 9), self.f_xs, ORANGE, center=True)
            self.text(f"R{r['round']}", (cx, gy1 + 6), self.f_xs, DIM, center=True)

    def _draw_session_summary_chart(self, rect):
        """Panel 4: Aggregated Win Rate & Avg Score across all saved rounds."""
        pygame.draw.rect(self.screen, (25, 28, 36), rect, border_radius=8)
        pygame.draw.rect(self.screen, (52, 56, 70), rect, 1, border_radius=8)
        self.text(f"4. AGENT STANDINGS ACROSS {len(self.saved_rounds)} SAVED ROUND(S)", (rect.x + 12, rect.y + 8), self.f_m, TEXT)

        if not self.saved_rounds:
            self.text(
                "Finish a game to save its winner & compare agents across rounds.",
                rect.center,
                self.f_s,
                DIM,
                center=True,
            )
            return

        agg = {}
        for r in self.saved_rounds:
            for side, name_key, sc_key, ms_key in (
                (0, "p1_name", "p1_score", "p1_avg_ms"),
                (1, "p2_name", "p2_score", "p2_avg_ms"),
            ):
                nm = r[name_key]
                rec = agg.setdefault(nm, {"games": 0, "wins": 0, "score": 0, "ms": 0.0})
                rec["games"] += 1
                rec["score"] += r[sc_key]
                rec["ms"] += r.get(ms_key, 0.0)
                if r["winner"] == side:
                    rec["wins"] += 1

        names = list(agg.keys())
        palette = [PURPLE, CYAN, GREEN, ORANGE]
        gx0, gy0 = rect.x + 48, rect.y + 44
        gx1, gy1 = rect.right - 20, rect.bottom - 32
        gw, gh = max(20, gx1 - gx0), max(20, gy1 - gy0)

        max_score = max([100] + [agg[n]["score"] / max(1, agg[n]["games"]) for n in names]) * 1.22
        for frac in (0.0, 0.5, 1.0):
            yy = int(gy1 - frac * gh)
            pygame.draw.line(self.screen, (40, 44, 56), (gx0, yy), (gx1, yy), 1)
            self.text(f"{int(frac * max_score)} pts", (rect.x + 6, yy - 6), self.f_xs, DIM)

        slot_w = gw / max(1, len(names))
        bar_w = min(64, int(slot_w * 0.45))
        for i, name in enumerate(names):
            st = agg[name]
            g_cnt = max(1, st["games"])
            avg_sc = st["score"] / g_cnt
            win_pct = (st["wins"] / g_cnt) * 100.0
            avg_ms = st["ms"] / g_cnt
            col = palette[i % len(palette)]

            cx = int(gx0 + (i + 0.5) * slot_w)
            bh = int((avg_sc / max_score) * gh)
            bar_rect = pygame.Rect(cx - bar_w // 2, gy1 - bh, bar_w, bh)
            pygame.draw.rect(self.screen, col, bar_rect, border_radius=5)

            self.text(f"{avg_sc:.1f} pts ({win_pct:.0f}% W)", (cx, bar_rect.y - 14), self.f_xs, TEXT, center=True)
            self.text(f"{name} [{st['wins']}W/{st['games']}G · {avg_ms:.0f}ms]", (cx, gy1 + 8), self.f_xs, col, center=True)

    def draw_log_and_graph(self):
        g = self.game
        r = pygame.Rect(PX, 492, 620, 276)
        pygame.draw.rect(self.screen, PANEL, r, border_radius=8)

        diff = g.scores[0] - g.scores[1]
        lead_str = "Tied" if diff == 0 else (f"P1 +{diff}" if diff > 0 else f"P2 +{-diff}")
        self.text(
            f"Round #{self.round_num}  |  Bag: {g.bag.remaining()}  |  P1 {g.scores[0]} — {g.scores[1]} P2 ({lead_str})",
            (r.x + 12, r.y + 8),
            self.f_m,
        )

        lines = []
        for h in g.move_history[::-1]:
            who = f"P{h['player'] + 1}"
            if h["type"] == "PLAY":
                extra = f" (+{','.join(h['cross_words'])})" if h["cross_words"] else ""
                lines.append(f"{who}: {h['word']} ({h['score']}){extra}")
            elif h["type"] == "EXCHANGE":
                lines.append(f"{who}: exchanged {h['count']}")
            else:
                lines.append(f"{who}: pass")

        visible_lines = lines[self.log_scroll : self.log_scroll + 10]
        for i, line in enumerate(visible_lines):
            col = TEXT if (i == 0 and self.log_scroll == 0) else DIM
            self.text(line[:34], (r.x + 12, r.y + 36 + i * 20), self.f_s, col)

        graph_rect = pygame.Rect(r.x + 312, r.y + 34, 296, 206)
        self._draw_line_chart(
            graph_rect,
            "LIVE SCORE CURVE",
            [
                (f"P1 ({self._player_label(0)})", self.score_curve[0], CYAN),
                (f"P2 ({self._player_label(1)})", self.score_curve[1], ORANGE),
            ],
        )

        if g.game_over:
            w = "Match Tied!" if g.winner is None else f"WINNER: P{g.winner + 1} ({self._player_label(g.winner)}) +{abs(diff)} pts"
            self.text(f"GAME OVER — {w}", (r.centerx, r.bottom - 20), self.f_b, GREEN, center=True)

    def draw_live_dashboard(self):
        p1_lbl = f"P1: {self._player_label(0)}"
        p2_lbl = f"P2: {self._player_label(1)}"
        last_win = f"  |  Last Winner: {self.saved_rounds[-1]['winner_label']} (+{self.saved_rounds[-1]['margin']} pts)" if self.saved_rounds else ""
        self.text(
            f"ROUND #{self.round_num} LIVE ANALYTICS   —   {p1_lbl} ({self.game.scores[0]}) vs {p2_lbl} ({self.game.scores[1]}){last_win}",
            (172, 18),
            self.f_m,
            GOLD,
        )

        c1 = pygame.Rect(20, 56, 610, 340)
        c2 = pygame.Rect(650, 56, 610, 340)
        c3 = pygame.Rect(20, 414, 610, 346)
        c4 = pygame.Rect(650, 414, 610, 346)

        self._draw_line_chart(
            c1,
            f"1. ROUND #{self.round_num} CUMULATIVE SCORE TRAJECTORY",
            [(p1_lbl, self.score_curve[0], CYAN), (p2_lbl, self.score_curve[1], ORANGE)],
        )
        self._draw_rounds_grouped_bars(c2)
        self._draw_round_margins_chart(c3)
        self._draw_session_summary_chart(c4)

    def draw_top(self):
        # Keep Live Graphs button label updated with saved round count
        for b in self.buttons:
            if b.label.startswith("Live Graphs"):
                b.label = f"Live Graphs ({len(self.saved_rounds)})"

        if not self.show_charts:
            pygame.draw.rect(self.screen, (60, 64, 80), (900, 26, 140, 4), border_radius=2)
            pygame.draw.circle(self.screen, GOLD, (900 + int((1500 - self.delay) / 1400 * 140), 28), 8)
            self.text("Speed", (862, 20), self.f_s, DIM)
            if self.mode == "aivai":
                self.text("Left-click algorithm = P1 (blue)  ·  Right-click = P2 (orange)", (20, 62), self.f_s, DIM)
        for b in self.buttons:
            b.draw(self.screen, self.f_s)

    def draw_status(self):
        if self.show_charts:
            return
        msg = self.busy or self.status
        if not msg and self.my_turn():
            msg = "Your turn: click a rack tile, then a board square. Enter = Submit."
        if msg:
            self.text(msg, (20, 758), self.f_s, GOLD if self.busy else TEXT)

    def draw(self):
        self.screen.fill(BG)
        self.draw_top()
        if self.show_charts:
            self.draw_live_dashboard()
        else:
            self.draw_board()
            self.draw_rack(0)
            self.draw_rack(1)
            self.draw_tree()
            self.draw_metrics()
            self.draw_log_and_graph()
            self.draw_status()
        pygame.display.flip()

    # ---- main loop ---------------------------------------------------------- #
    def handle(self, e):
        if e.type == pygame.QUIT:
            pygame.quit()
            sys.exit()
        if e.type == pygame.MOUSEWHEEL and not self.show_charts:
            max_scroll = max(0, len(self.game.move_history) - 10)
            self.log_scroll = min(max_scroll, max(0, self.log_scroll - e.y))
        if e.type == pygame.MOUSEBUTTONDOWN:
            if not self.show_charts and pygame.Rect(890, 14, 160, 28).collidepoint(e.pos):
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
            self.delay = int(1500 - min(1, max(0, (e.pos[0] - 900) / 140)) * 1400)
        if e.type == pygame.KEYDOWN:
            if e.key == pygame.K_ESCAPE and self.show_charts:
                self.show_charts = False
            elif self.my_turn():
                self.human_key(e)

    def run(self):
        while True:
            for e in pygame.event.get():
                self.handle(e)
            self.poll_job()
            g, now = self.game, pygame.time.get_ticks()
            if not self.show_charts and not g.game_over and not self.busy and now - self.last > self.delay:
                if (self.mode == "aivai" and self.playing) or (self.mode == "human" and g.current_player == 1):
                    self.ai_turn()
            self.draw()
            self.clock.tick(30)


if __name__ == "__main__":
    App().run()