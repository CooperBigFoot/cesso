# cesso

A fast, purely rule-based (zero neural networks) UCI chess engine written in Python and compiled Cython, with ephemeral Hetzner Cloud benchmarking and turnkey Lichess bot operations.

> Legacy Rust/NNUE history (`v0.1.45`) is preserved in git history under tags `v0.1.45` and `rust-archive`.

## Design & Architecture

- **Bitboard core (`src/cesso/engine/attacks.pyx`, `position.pyx`):** Plain magic bitboards, leaper/between tables, De Bruijn `lsb64`, incremental Zobrist + pawn hashes, zero-allocation `make_move`/`unmake_move`, and `nogil` legal move generation.
- **Purely hardcoded evaluation (`src/cesso/engine/evaluation.pyx`, `profiles.py`):** Tapered middlegame/endgame PeSTO material & PSTs, cached Pawn Hash Table (passed/isolated/doubled/backward/connected pawns), safe piece mobility, outposts, rook/7th-rank terms, king-ring attack danger, plus parameterized anti-NNUE personality terms (`king_hunt`, `imbalance_chaos`, `complexity`, `space_squeeze`, `castling_disruption`, phase-scaled `contempt`).
- **Search (`src/cesso/engine/search.pyx`):** `nogil` PVS negamax with iterative deepening, aspiration windows, lockless XOR-verified Transposition Table, Static Exchange Evaluation (SEE), killers/countermove/butterfly+continuation+capture history, pawn + non-pawn static-eval correction history, ProbCut, singular extensions, exact discovered-check pruning guards, NMP, RFP, razoring, futility pruning, LMP, LMR, IIR, phase/stability-adaptive time management, verified middlegame practical trap/anti-simplification root selection (`vanguard-v2`), full UCI pondering (`go ponder` / `ponderhit`), and Lazy SMP (`Threads`).
- **UCI, CLI & Viewer (`src/cesso/uci.py`, `src/cesso/cli.py`, `src/cesso/viewer/`):** Standard UCI engine (`cesso-uci` / `cesso uci`) with optional root Syzygy probing (`src/cesso/engine/syzygy.py`), `data`, `cloud`, and `lichess` operational subcommands, plus an isolated live browser viewer (`cesso viewer`) for cloud benchmark runs and local personality matches.

### UCI Options

| Option | Type | Default | Range / Values | Description |
|---|---|---|---|---|
| `Hash` | spin | `32` | `1..4096` | Transposition table size in MB |
| `Threads` | spin | `1` | `1..64` | Search threads (Lazy SMP) |
| `Move Overhead` | spin | `50` | `0..5000` | Clock safety buffer in ms |
| `EvalProfile` | combo | `default` | `classic`, `sharp`, `asymmetric`, `storm`, `vanguard`, `vanguard-v2`, `default` (`vanguard-v2`) | Hardcoded evaluation and search personality |
| `Contempt` | spin | `0` | `-200..200` | Draw avoidance contempt in cp (phase-scaled) |
| `Ponder` | check | `true` | `true` / `false` | Advertise UCI pondering capability (`bestmove ... ponder ...`) |
| `SyzygyPath` | string | `<empty>` | directory path | Optional local 3–5 piece Syzygy root tables |

## Quick Start

```bash
# Install Python 3.12 environment and compile Cython extensions (-O3)
uv sync --extra dev --no-build-isolation
uv run --no-sync python setup.py build_ext --inplace

# Run unit, perft, legality, evaluation, search, UCI, and operational tests
uv run --no-sync pytest -v

# Run engine benchmarks
uv run --no-sync python -m cesso perft --depth 5
uv run --no-sync python -m cesso bench --depth 8 --threads 1
```

## Ephemeral Hetzner Cloud Benchmarking

Heavy A/B tournaments and Stockfish / archived Rust `v0.1.45` matches run on ephemeral Hetzner Cloud VMs with opening books and tablebases disabled against `openings/benchmark_suite.epd`:

```bash
uv run --no-sync python -m cesso cloud bench
uv run --no-sync python -m cesso cloud budget
```

## Isolated Tournament & Personality Viewer

Inspect finished or live Hetzner benchmark runs (with interactive chessboard, move replay, evaluations, PV arrows, and cumulative stats) and run isolated local personality matches without touching cloud benchmark experiments:

```bash
uv run --no-sync python -m cesso viewer --port 8765
# Open http://127.0.0.1:8765 in your browser
```

## Vanguard Chrome Analysis Side Panel

Analyze finished Chess.com game reviews (`/game/*` once finished), Chess.com `/analysis` / `/a/*` / `/classroom`, and Lichess `/analysis` / `/study/*` in Chrome using local `vanguard-v2` (paused automatically during active live games):

```bash
uv run --no-sync python -m cesso analyze --port 8766
```

Then open `chrome://extensions`, enable **Developer mode**, click **Load unpacked**, and select `chrome-extension/`. Click the extension icon on a supported page to open the right-hand Side Panel.

## Live Lichess Operation

Provide `LICHESS_BOT_TOKEN` in your environment or a gitignored `.env` file, then:

```bash
# Download Polyglot opening books for live play (stored in gitignored data/openings/)
uv run --no-sync python -m cesso data download-books

# Launch locally (Docker) or on Hetzner Cloud (accepts challenges, online EGTB enabled)
uv run --no-sync python -m cesso lichess up --target local
# uv run --no-sync python -m cesso lichess up --target hetzner

# Toggle automated outgoing bot matchmaking (rated by default, 3+2 / 5+3 clocks, full pondering enabled; optional CESSO_RATING_EXEMPT_USERS)
uv run --no-sync python -m cesso lichess matchmaking --enable --mode rated --min-rating 2200 --max-rating 2600

# Inspect status/logs and tear down cleanly
uv run --no-sync python -m cesso lichess status
uv run --no-sync python -m cesso lichess down --target all
```
