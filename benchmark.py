"""
FILE PURPOSE:
Headless multi-core AI tournament benchmark comparing Random, Greedy,
Heuristic, and Beam Search with Determinization across Win Rate %, Avg Score,
and Avg Decision Time (ms). Prints head-to-head tables with 95% confidence
intervals and exports per-game scores & turn trajectories to JSON for plotting.

Examples:
  python benchmark.py --games 20
  python benchmark.py --games 20 --pairs Greedy:Beam,Heuristic:Beam --json benchmark_results.json
  python benchmark.py --games 50 --pairs Heuristic:Beam --samples 8 --opp-weight 0.3
  python benchmark.py --games 100 --pairs Greedy:Heuristic --danger-weight 0 --leave-weight 1.5
"""

import argparse
import json
import math
import os
import statistics
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from agents.beam_agent import BeamSearchAgent
from agents.greedy_agent import GreedyAgent
from agents.heuristic_agent import HeuristicAgent
from agents.random_agent import RandomAgent
from engine.board import Move
from engine.game import ScrabbleGame, calculate_move_score
from engine.lexicon import load_dictionary

ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
AGENT_NAMES = ["Random", "Greedy", "Heuristic", "Beam"]
WORDS = set()
PREFIXES = set()


def init_worker(dict_path: str = "data/enable1.txt"):
    global WORDS, PREFIXES
    WORDS, PREFIXES = load_dictionary(dict_path)


def _compute_cross_checks(board):
    """Precomputes valid perpendicular letters for every empty square."""
    h_cross = [[None] * 15 for _ in range(15)]
    v_cross = [[None] * 15 for _ in range(15)]

    for r in range(15):
        for c in range(15):
            if board.grid[r][c] is not None:
                continue

            top = r
            while top > 0 and board.grid[top - 1][c] is not None:
                top -= 1
            bottom = r
            while bottom < 14 and board.grid[bottom + 1][c] is not None:
                bottom += 1
            if top != bottom:
                above = "".join(board.grid[rr][c].letter for rr in range(top, r))
                below = "".join(board.grid[rr][c].letter for rr in range(r + 1, bottom + 1))
                h_cross[r][c] = {ch for ch in ALPHABET if (above + ch + below) in WORDS}

            left = c
            while left > 0 and board.grid[r][left - 1] is not None:
                left -= 1
            right = c
            while right < 14 and board.grid[r][right + 1] is not None:
                right += 1
            if left != right:
                before = "".join(board.grid[r][cc].letter for cc in range(left, c))
                after = "".join(board.grid[r][cc].letter for cc in range(c + 1, right + 1))
                v_cross[r][c] = {ch for ch in ALPHABET if (before + ch + after) in WORDS}

    return h_cross, v_cross


def get_legal_moves(board, rack):
    """Anchor + cross-check pruned move generator with exact move scores."""
    moves = []
    rack_len = len(rack)
    if rack_len == 0:
        return moves

    if board.is_empty():
        anchors = {(7, 7)}
        h_cross = [[None] * 15 for _ in range(15)]
        v_cross = [[None] * 15 for _ in range(15)]
        h_starts = [(7, c) for c in range(max(0, 8 - rack_len), 8)]
        v_starts = []
    else:
        anchors = set()
        for r in range(15):
            for c in range(15):
                if board.grid[r][c] is None:
                    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                        nr, nc = r + dr, c + dc
                        if 0 <= nr < 15 and 0 <= nc < 15 and board.grid[nr][nc] is not None:
                            anchors.add((r, c))
                            break
        h_cross, v_cross = _compute_cross_checks(board)

        h_starts = []
        for r in range(15):
            for c in range(15):
                if c > 0 and board.grid[r][c - 1] is not None:
                    continue
                empties = 0
                reachable = False
                for cc in range(c, 15):
                    if board.grid[r][cc] is not None or (r, cc) in anchors:
                        reachable = True
                        break
                    empties += 1
                    if empties >= rack_len:
                        break
                if reachable:
                    h_starts.append((r, c))

        v_starts = []
        for c in range(15):
            for r in range(15):
                if r > 0 and board.grid[r - 1][c] is not None:
                    continue
                empties = 0
                reachable = False
                for rr in range(r, 15):
                    if board.grid[rr][c] is not None or (rr, c) in anchors:
                        reachable = True
                        break
                    empties += 1
                    if empties >= rack_len:
                        break
                if reachable:
                    v_starts.append((r, c))

    def dfs(start_r, start_c, r, c, dr, dc, rem_rack, word, placed, touches, cross_grid):
        if r >= 15 or c >= 15:
            return

        next_r, next_c = r + dr, c + dc
        end_clear = (next_r >= 15 or next_c >= 15 or board.grid[next_r][next_c] is None)

        if board.grid[r][c] is not None:
            new_word = word + board.grid[r][c].letter
            if new_word in PREFIXES:
                if len(new_word) >= 2 and placed and end_clear and new_word in WORDS:
                    mv = Move(new_word, start_r, start_c, "H" if dc else "V", list(placed))
                    mv.score = calculate_move_score(board, mv)
                    moves.append(mv)
                dfs(start_r, start_c, next_r, next_c, dr, dc, rem_rack, new_word, placed, True, cross_grid)
        else:
            allowed = cross_grid[r][c]
            if allowed is not None and not allowed:
                return
            now_touches = touches or ((r, c) in anchors)
            tried = set()

            for i, tile in enumerate(rem_rack):
                if tile in tried:
                    continue
                tried.add(tile)
                next_rack = rem_rack[:i] + rem_rack[i + 1 :]

                if tile == "?":
                    candidates = allowed if allowed is not None else ALPHABET
                    is_blank = True
                else:
                    if allowed is not None and tile not in allowed:
                        continue
                    candidates = (tile,)
                    is_blank = False

                for ch in candidates:
                    new_word = word + ch
                    if new_word in PREFIXES:
                        placed.append((r, c, ch, is_blank))
                        if len(new_word) >= 2 and now_touches and end_clear and new_word in WORDS:
                            mv = Move(new_word, start_r, start_c, "H" if dc else "V", list(placed))
                            mv.score = calculate_move_score(board, mv)
                            moves.append(mv)
                        dfs(start_r, start_c, next_r, next_c, dr, dc, next_rack, new_word, placed, now_touches, cross_grid)
                        placed.pop()

    for r, c in h_starts:
        dfs(r, c, r, c, 0, 1, list(rack), "", [], False, h_cross)
    for r, c in v_starts:
        dfs(r, c, r, c, 1, 0, list(rack), "", [], False, v_cross)

    return moves


def make_agent(agent_name: str, seed: int, beam_width: int = 3, beam_cfg: dict = None, heur_cfg: dict = None):
    beam_cfg = beam_cfg or {}
    heur_cfg = heur_cfg or {}
    if agent_name == "Random":
        return RandomAgent(seed=seed)
    if agent_name == "Greedy":
        return GreedyAgent(seed=seed)
    if agent_name == "Heuristic":
        return HeuristicAgent(seed=seed, **heur_cfg)
    if agent_name == "Beam":
        return BeamSearchAgent(
            move_generator=get_legal_moves,
            beam_width=beam_width,
            seed=seed,
            heuristic_kwargs=heur_cfg,
            **beam_cfg,
        )
    raise ValueError(f"Unknown agent: {agent_name}")


def play_single_game(args):
    p0_name, p1_name, seed, beam_width, beam_cfg, heur_cfg = args
    game = ScrabbleGame(player_names=(p0_name, p1_name), seed=seed, lexicon=WORDS)

    agents = [
        make_agent(p0_name, seed, beam_width, beam_cfg, heur_cfg),
        make_agent(p1_name, seed + 10_000, beam_width, beam_cfg, heur_cfg),
    ]
    total_ms = [0.0, 0.0]
    move_counts = [0, 0]
    score_history = [[0], [0]]
    turns = 0

    while not game.game_over and turns < 200:
        turns += 1
        idx = game.current_player
        rack = game.racks[idx]
        legal_moves = get_legal_moves(game.board, rack)
        action = agents[idx].choose_action(game.board, rack, legal_moves, game.bag.remaining())

        total_ms[idx] += action.compute_time_ms
        move_counts[idx] += 1

        acted = False
        if action.action_type == "PLAY" and action.move is not None:
            acted = bool(game.play_move(action.move))
        elif action.action_type == "EXCHANGE" and action.exchange_tiles:
            acted = bool(game.exchange_tiles(action.exchange_tiles))

        if not acted:
            game.pass_turn()

        score_history[idx].append(game.scores[idx])

    avg_ms_0 = total_ms[0] / max(1, move_counts[0])
    avg_ms_1 = total_ms[1] / max(1, move_counts[1])
    return (
        p0_name,
        p1_name,
        game.scores[0],
        game.scores[1],
        avg_ms_0,
        avg_ms_1,
        score_history[0],
        score_history[1],
    )


def parse_pairs(pairs_arg: str):
    """'Greedy:Beam,Heuristic:Beam' -> [('Greedy','Beam'), ('Heuristic','Beam')]"""
    if not pairs_arg:
        return [
            (AGENT_NAMES[i], AGENT_NAMES[j])
            for i in range(len(AGENT_NAMES))
            for j in range(i + 1, len(AGENT_NAMES))
        ]
    pairs = []
    for item in pairs_arg.split(","):
        a, b = [x.strip() for x in item.split(":")]
        for name in (a, b):
            if name not in AGENT_NAMES:
                raise ValueError(f"Unknown agent '{name}'. Choose from {AGENT_NAMES}")
        if a == b:
            raise ValueError(f"Pair '{item}' has the same agent on both sides")
        pairs.append((a, b))
    return pairs


def run_tournament(
    games_per_pair: int = 4,
    beam_width: int = 3,
    workers: int = 4,
    pairs=None,
    beam_cfg: dict = None,
    heur_cfg: dict = None,
    seed_start: int = 1000,
    json_out: str = "",
):
    beam_cfg = beam_cfg or {}
    heur_cfg = heur_cfg or {}
    pairs = pairs or parse_pairs("")

    print("Loading dictionary...", flush=True)
    init_worker("data/enable1.txt")
    print(f"Loaded {len(WORDS)} words. Running sanity game...", flush=True)
    sample = play_single_game(("Greedy", "Heuristic", 999, beam_width, beam_cfg, heur_cfg))
    print(f"Sanity check OK: {sample[0]} ({sample[2]}) vs {sample[1]} ({sample[3]})\n", flush=True)

    tasks = []
    seed = seed_start
    for a, b in pairs:
        for g in range(games_per_pair):
            if g % 2 == 0:
                tasks.append((a, b, seed, beam_width, beam_cfg, heur_cfg))
            else:
                tasks.append((b, a, seed, beam_width, beam_cfg, heur_cfg))
            seed += 1

    used_agents = sorted({n for pair in pairs for n in pair}, key=AGENT_NAMES.index)
    stats = {
        name: {"wins": 0, "games": 0, "score": 0, "ms": 0.0, "scores_list": [], "trajectories": []}
        for name in used_agents
    }
    h2h = {
        pair: {"a_wins": 0, "b_wins": 0, "ties": 0, "a_score": 0, "b_score": 0, "diffs": []}
        for pair in pairs
    }
    pair_lookup = {frozenset(p): p for p in pairs}

    total_games = len(tasks)
    num_workers = min(workers, total_games, os.cpu_count() or 1)

    print(
        f"Running {total_games} headless Scrabble games across {num_workers} workers "
        f"(beam={beam_width}, {beam_cfg}, heuristic={heur_cfg})...",
        flush=True,
    )
    t0 = time.perf_counter()

    with ProcessPoolExecutor(
        max_workers=num_workers,
        initializer=init_worker,
        initargs=("data/enable1.txt",),
    ) as pool:
        futures = [pool.submit(play_single_game, task) for task in tasks]
        for done_count, future in enumerate(as_completed(futures), start=1):
            p0, p1, s0, s1, ms0, ms1, hist0, hist1 = future.result()
            stats[p0]["games"] += 1
            stats[p1]["games"] += 1
            stats[p0]["score"] += s0
            stats[p1]["score"] += s1
            stats[p0]["ms"] += ms0
            stats[p1]["ms"] += ms1
            stats[p0]["scores_list"].append(s0)
            stats[p1]["scores_list"].append(s1)
            stats[p0]["trajectories"].append(hist0)
            stats[p1]["trajectories"].append(hist1)

            if s0 > s1:
                stats[p0]["wins"] += 1
            elif s1 > s0:
                stats[p1]["wins"] += 1

            a, b = pair_lookup[frozenset((p0, p1))]
            a_score, b_score = (s0, s1) if p0 == a else (s1, s0)
            rec = h2h[(a, b)]
            rec["a_score"] += a_score
            rec["b_score"] += b_score
            rec["diffs"].append(a_score - b_score)
            if a_score > b_score:
                rec["a_wins"] += 1
            elif b_score > a_score:
                rec["b_wins"] += 1
            else:
                rec["ties"] += 1

            print(
                f"[{done_count:>3}/{total_games}] {p0:<9} ({s0:>3}) vs {p1:<9} ({s1:>3}) "
                f"| {time.perf_counter() - t0:.1f}s",
                flush=True,
            )

    elapsed = time.perf_counter() - t0
    print(f"\nCompleted {total_games} games in {elapsed:.1f}s\n")

    print(f"{'Agent':<12} | {'Win Rate':<10} | {'Avg Score':<10} | {'Avg Move (ms)':<14}")
    print("-" * 55)
    for name in used_agents:
        g = max(1, stats[name]["games"])
        win_rate = (stats[name]["wins"] / g) * 100.0
        avg_score = stats[name]["score"] / g
        avg_ms = stats[name]["ms"] / g
        print(f"{name:<12} | {win_rate:>7.1f}%   | {avg_score:>8.1f}   | {avg_ms:>11.2f} ms")

    print("\nHead-to-head (ties count as half a win; margin = 95% interval, normal approx.)")
    print(f"{'Matchup':<22} | {'Record (A-B-T)':<15} | {'A win %':<14} | {'Avg score A / B':<16}")
    print("-" * 75)
    for (a, b), rec in h2h.items():
        n = rec["a_wins"] + rec["b_wins"] + rec["ties"]
        if n == 0:
            continue
        p = (rec["a_wins"] + 0.5 * rec["ties"]) / n
        margin = 1.96 * math.sqrt(max(p * (1 - p), 1e-9) / n) * 100.0
        record = f"{rec['a_wins']}-{rec['b_wins']}-{rec['ties']}"
        verdict = ""
        if p * 100.0 - margin > 50.0:
            verdict = f"  {a} better"
        elif p * 100.0 + margin < 50.0:
            verdict = f"  {b} better"
        print(
            f"{a + ' vs ' + b:<22} | {record:<15} | {p * 100:>5.1f}% +/-{margin:>4.1f} | "
            f"{rec['a_score'] / n:>6.1f} / {rec['b_score'] / n:<6.1f}{verdict}"
        )

    print("\nMean score difference per game (A minus B, paired by game; more sensitive than win/loss)")
    print(f"{'Matchup':<22} | {'Mean diff +/- 95%':<22} | {'Verdict'}")
    print("-" * 70)
    for (a, b), rec in h2h.items():
        d = rec["diffs"]
        if len(d) < 2:
            continue
        mean = statistics.mean(d)
        half = 1.96 * statistics.stdev(d) / math.sqrt(len(d))
        if mean - half > 0:
            verdict = f"{a} scores more"
        elif mean + half < 0:
            verdict = f"{b} scores more"
        else:
            verdict = "no clear difference"
        print(f"{a + ' vs ' + b:<22} | {mean:>+7.1f} +/- {half:>5.1f}      | {verdict}")

    if json_out:
        payload = {
            "agents": {
                name: {
                    "win_rate": round((stats[name]["wins"] / max(1, stats[name]["games"])) * 100.0, 2),
                    "avg_score": round(stats[name]["score"] / max(1, stats[name]["games"]), 2),
                    "avg_ms": round(stats[name]["ms"] / max(1, stats[name]["games"]), 3),
                    "scores": stats[name]["scores_list"],
                    "trajectories": stats[name]["trajectories"],
                }
                for name in used_agents
            },
            "h2h": [
                {
                    "matchup": f"{a} vs {b}",
                    "a": a,
                    "b": b,
                    "a_wins": rec["a_wins"],
                    "b_wins": rec["b_wins"],
                    "ties": rec["ties"],
                    "a_win_pct": round(
                        ((rec["a_wins"] + 0.5 * rec["ties"]) / max(1, rec["a_wins"] + rec["b_wins"] + rec["ties"]))
                        * 100.0,
                        2,
                    ),
                    "win_margin": round(
                        1.96
                        * math.sqrt(
                            max(
                                ((rec["a_wins"] + 0.5 * rec["ties"]) / max(1, rec["a_wins"] + rec["b_wins"] + rec["ties"]))
                                * (1 - ((rec["a_wins"] + 0.5 * rec["ties"]) / max(1, rec["a_wins"] + rec["b_wins"] + rec["ties"]))),
                                1e-9,
                            )
                            / max(1, rec["a_wins"] + rec["b_wins"] + rec["ties"])
                        )
                        * 100.0,
                        2,
                    ),
                    "mean_diff": round(statistics.mean(rec["diffs"]), 2) if rec["diffs"] else 0.0,
                    "diff_margin": round(1.96 * statistics.stdev(rec["diffs"]) / math.sqrt(len(rec["diffs"])), 2)
                    if len(rec["diffs"]) >= 2
                    else 0.0,
                    "diffs": rec["diffs"],
                }
                for (a, b), rec in h2h.items()
                if (rec["a_wins"] + rec["b_wins"] + rec["ties"]) > 0
            ],
        }
        with open(json_out, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        print(f"\nSaved benchmark data to {json_out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run headless Scrabble AI tournament.")
    parser.add_argument("--games", type=int, default=4, help="Games per agent pair (use an even number)")
    parser.add_argument("--beam", type=int, default=3, help="Beam width for BeamSearchAgent (default: 3)")
    parser.add_argument("--workers", type=int, default=4, help="Parallel worker processes (default: 4)")
    parser.add_argument(
        "--pairs",
        type=str,
        default="",
        help="Comma-separated matchups, e.g. Greedy:Beam,Heuristic:Beam (default: all pairs)",
    )
    parser.add_argument("--samples", type=int, default=4, help="Beam: opponent racks sampled per decision")
    parser.add_argument("--opp-weight", type=float, default=0.4, help="Beam: weight on opponent's expected reply")
    parser.add_argument("--raw-picks", type=int, default=2, help="Beam: extra top raw-score moves added to the beam")
    parser.add_argument("--no-endgame", action="store_true", help="Beam: disable the exact endgame search")
    parser.add_argument("--endgame-depth", type=int, default=4, help="Beam: endgame search depth in plies")
    parser.add_argument("--endgame-time", type=float, default=2.0, help="Beam: seconds allowed per endgame decision")
    parser.add_argument("--leave-weight", type=float, default=1.0, help="Heuristic: multiplier on rack-leave term")
    parser.add_argument("--danger-weight", type=float, default=1.0, help="Heuristic: multiplier on open-bonus-square penalty")
    parser.add_argument("--endgame-weight", type=float, default=1.0, help="Heuristic: multiplier on held-tile points when bag is empty")
    parser.add_argument("--seed-start", type=int, default=1000, help="First game seed")
    parser.add_argument("--json", type=str, default="benchmark_results.json", help="Path to export JSON metrics")
    args = parser.parse_args()

    run_tournament(
        games_per_pair=args.games,
        beam_width=args.beam,
        workers=args.workers,
        pairs=parse_pairs(args.pairs),
        beam_cfg={
            "num_samples": args.samples,
            "opp_weight": args.opp_weight,
            "raw_picks": args.raw_picks,
            "endgame": not args.no_endgame,
            "endgame_depth": args.endgame_depth,
            "endgame_time_limit": args.endgame_time,
        },
        seed_start=args.seed_start,
        heur_cfg={
            "leave_weight": args.leave_weight,
            "danger_weight": args.danger_weight,
            "endgame_weight": args.endgame_weight,
        },
        json_out=args.json,
    )