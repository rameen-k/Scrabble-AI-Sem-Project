# Scrabble AI Engine & Agent Benchmark

A custom Python implementation of 15×15 Scrabble featuring an anchor/cross-check move generator, headless AI-vs-AI benchmarking across four search strategies, and a Pygame/CLI interface with live AI move hints.

## Project Architecture

```text
scrabble_ai/
├── data/
│   └── enable1.txt           # Official English dictionary word list
├── engine/
│   ├── tiles.py              # 100-tile English bag, values, draw/exchange rules
│   ├── board.py              # 15x15 grid, TW/DW/TL/DL bonuses, Move data model
│   ├── lexicon.py            # Trie dictionary for O(L) prefix & word lookups
│   ├── movegen.py            # Anchor + cross-check valid move generator
│   └── game.py               # Referee: validation, cross-word scoring, bingos, endgame
├── agents/
│   ├── base.py               # Shared BaseAgent & AgentAction interfaces
│   ├── random_agent.py       # Uniform random legal move baseline
│   ├── greedy_agent.py       # Maximum immediate points
│   ├── heuristic_agent.py    # Immediate score + rack leave + bonus-square control
│   └── beam_agent.py         # Depth-limited Beam Search with opponent simulation
├── ui/
│   ├── cli.py                # Terminal ASCII board visualizer
│   └── pygame_app.py         # Interactive GUI (AI-vs-AI & Human-vs-AI + Hint mode)
├── tests/
│   └── test_engine.py        # Unit tests for core engine rules and edge casesSSS
└── benchmark.py              # Headless multi-game tournament evaluator
S