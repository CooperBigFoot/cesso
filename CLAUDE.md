# Agent & Developer Guidelines (`cesso`)

## Project Overview

`cesso` is a fast, purely rule-based (zero neural networks) UCI chess engine written in Python + compiled Cython (`.pyx`/`.pxd`), paired with ephemeral Hetzner Cloud benchmarking tooling and Dockerized `lichess-bot` lifecycle control.

## Hard Constraints

1. **Zero neural networks:** Evaluation (`src/cesso/engine/evaluation.pyx`) MUST remain 100% hardcoded and rule-based. Never add NNUE, trained weights, PyTorch/ONNX/TensorFlow, or ML inference.
2. **Python-ecosystem source only:** Never write handwritten `.c`, `.cpp`, `.h`, `.hpp`, or `.rs` source files, and never use `cdef extern from` inline C in Cython. Keep performance-critical engine loops in `.pyx`/`.pxd` compiled with `-O3`.
3. **Never commit build or data artifacts:** `.c`, `.so`, `.venv/`, `.cesso/`, `.env`, `data/openings/*.bin`, and `data/tablebases/` are gitignored and must remain untracked.
4. **Secrets hygiene:** Never commit `LICHESS_BOT_TOKEN` or SSH keys, and never read credentials from external checkouts (such as `/Users/nicolaslazaro/thirdparty/lichess-bot`).

## Local Setup & Testing

```bash
uv sync --extra dev --no-build-isolation
uv run --no-sync python setup.py build_ext --inplace
uv run --no-sync pytest -v
uv run --no-sync ruff check src tests
```

After editing any `.pyx` or `.pxd` file, rebuild extensions before running tests or benchmarks:

```bash
uv run --no-sync python setup.py build_ext --inplace
```

## Engine Benchmarks & CLI

```bash
# Single-threaded and multi-threaded fixed-depth NPS benchmark
uv run --no-sync python -m cesso bench --depth 8 --threads 1 --profile default

# Perft verification
uv run --no-sync python -m cesso perft --depth 5

# Run as UCI engine
uv run --no-sync python -m cesso uci

# Launch isolated local browser viewer for cloud tournaments and live personality arena (port 8765)
uv run --no-sync python -m cesso viewer --port 8765
```

## Agent Playbook: Ephemeral Hetzner Cloud Benchmarking

Heavy multi-game A/B and baseline matches run on ephemeral Hetzner Cloud VMs (`hcloud` context `pourpoint`, SSH key `nicolas-workstation`), **never** on the local laptop.

- **Budget guardrail:** Total cumulative benchmark spend is capped at **$3.00** in `.cesso/budget_ledger.jsonl` (started-hour billing). Batch multiple experiments into one VM session rather than creating/destroying many short VMs.
- **Book/TB isolation:** Cloud benchmarks automatically disable opening books and Syzygy tablebases and use `openings/benchmark_suite.epd`.
- **Guaranteed teardown:** `cesso cloud bench` destroys benchmark VMs in a `try/finally` + signal-trapped block. Always verify `hcloud server list` afterward.

```bash
# Run batched NPS, A/B profile tournament, Stockfish Elo ladder, archived Rust v0.1.45 comparison, and Docker dry check
uv run --no-sync python -m cesso cloud bench \
  --profiles sharp asymmetric storm \
  --ab-rounds 30 \
  --sf-elos 1800 2000 2200 \
  --sf-rounds 20 \
  --rust-rounds 20

# Check cumulative cloud spend and active servers
uv run --no-sync python -m cesso cloud budget
uv run --no-sync python -m cesso cloud status

# Emergency cleanup of lingering benchmark VMs
uv run --no-sync python -m cesso cloud cleanup --role benchmark
```

## Agent Playbook: Lichess Launch, Matchmaking & Teardown

**Prerequisite:** `LICHESS_BOT_TOKEN` must be set in the environment or in a gitignored local `.env` file (`LICHESS_BOT_TOKEN=lip_...`). If missing, stop and ask the user to supply it.

**Default online behavior:** When asked to *"launch the engine online and make it open to challenges"*, launch with incoming challenges enabled (humans & bots, rated & casual) and automated outgoing matchmaking **disabled** unless explicitly requested.

```bash
# 1. Download Polyglot opening books into gitignored data/openings/ (live play only)
uv run --no-sync python -m cesso data download-books

# 2. Launch locally in Docker (or --target hetzner for cloud hosting)
uv run --no-sync python -m cesso lichess up --target local --profile default --threads 2 --hash 256
# Or on an on-demand Hetzner VM:
uv run --no-sync python -m cesso lichess up --target hetzner --profile default --threads 2 --hash 256

# 3. Check live status and logs
uv run --no-sync python -m cesso lichess status --target all
uv run --no-sync python -m cesso lichess logs --target local --tail 80

# 4. Toggle opt-in automated bot matchmaking (pondering enabled by default; 3+2 / 5+3 clocks; rating bounds 2200–2600 by default with optional CESSO_RATING_EXEMPT_USERS)
uv run --no-sync python -m cesso lichess matchmaking --enable --target local --mode rated --min-rating 2200 --max-rating 2600
uv run --no-sync python -m cesso lichess matchmaking --disable --target local

# 5. Take the bot offline and destroy any Hetzner Lichess VM
uv run --no-sync python -m cesso lichess down --target all
```
