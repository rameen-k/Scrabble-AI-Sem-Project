# Scrabble AI Engine & Search Visualizer

A custom Python implementation of 15×15 Scrabble featuring an anchor/cross-check move generator, headless AI-vs-AI benchmarking across four search strategies, and a split-screen Pygame/CLI search tree visualizer with live AI move hints.

## Project Structure

```text
scrabble_ai/
├── data/
│   └── enable1.txt           # Official English dictionary word list
├── engine/
│   ├── tiles.py              # 100-tile English bag, values, draw/exchange rules
│   ├── board.py              # 15x15 grid, TW/DW/TL/DL bonuses, Move data model
│   ├── lexicon.py            # Trie dictionary for fast prefix & word lookups
│   ├── movegen.py            # Anchor + cross-check valid move generator
│   └── game.py               # Referee: validation, cross-word scoring, bingos, endgame
├── agents/
│   ├── base.py               # Shared BaseAgent, AgentAction & SearchNode interfaces
│   ├── mock_agent.py         # Sample search-tree agent for parallel UI testing
│   ├── random_agent.py       # Uniform random legal move baseline
│   ├── greedy_agent.py       # Maximum immediate points
│   ├── heuristic_agent.py    # Immediate score + rack leave + bonus-square control
│   └── beam_agent.py         # Beam Search with determinization (sampled racks)
├── ui/
│   ├── cli.py                # Terminal ASCII board visualizer
│   └── pygame_app.py         # Split-screen GUI (board + live search tree + hints)
├── tests/
│   └── test_engine.py        # Unit tests for core engine rules and edge cases
└── benchmark.py              # Multiprocessing headless tournament evaluator
