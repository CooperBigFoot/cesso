# Agent & Developer Guidelines (`cesso`)

## Project Overview

This repository hosts two strictly separated chess engines in a unified Python 3.12 + Cython (`.pyx`/`.pxd`, `nogil`, `-O3`) stack:

- **Vanguard (`cesso`):** Fast, purely rule-based (zero neural networks) UCI chess engine (`src/cesso/`), paired with ephemeral Hetzner Cloud benchmarking tooling and Dockerized `lichess-bot` lifecycle control.
- **Catfish (`catfish`):** Separate adversarial multi-head Dual-NNUE neural chess engine (`src/catfish/`), reusing `cesso`'s tested bitboards/move generation (`attacks.pyx`, `position.pyx`) and parameterized Lichess/Docker isolation while keeping Vanguard untouched. Offline PyTorch CUDA training lives isolated under `training/` and exports compact quantized `.bin` weights (`src/catfish/weights/catfish-net.bin`) for zero-PyTorch CPU inference.

## Hard Constraints

1. **Vanguard purity (zero neural networks):** Vanguard's evaluation (`src/cesso/engine/evaluation.pyx`) and all HCE profiles (`classic`, `sharp`, `asymmetric`, `storm`, `vanguard`, `vanguard-v2`, `default`) MUST remain 100% hardcoded and rule-based. Never add NNUE, trained weights, PyTorch/ONNX/TensorFlow, or ML inference to `cesso`, and never import `catfish` or ML dependencies from `cesso` or root `pyproject.toml`.
2. **Python-ecosystem source only:** Never write handwritten `.c`, `.cpp`, `.h`, `.hpp`, or `.rs` source files, and never use `cdef extern from` inline C in Cython. Keep performance-critical engine loops in `.pyx`/`.pxd` compiled with `-O3`.
3. **Never commit build or data artifacts:** `.c`, `.so`, `.venv/`, `.cesso/`, `.env`, `data/openings/*.bin`, `data/tablebases/`, `.pt`, `.pth`, `.onnx`, `.nnue`, `.safetensors`, raw datasets, and temporary checkpoints are gitignored and must remain untracked. Only compact quantized Catfish inference weights under `src/catfish/weights/*.bin` may be tracked.
4. **Secrets hygiene:** Never commit `LICHESS_BOT_TOKEN`, `CATFISH_LICHESS_BOT_TOKEN`, or SSH keys, and never read credentials from external checkouts (such as `/Users/nicolaslazaro/thirdparty/lichess-bot`).
5. **UZH VM `nik` offline training guardrail:** Use `nik` (`ubuntu@172.23.211.16`) strictly for offline dataset prep, PyTorch GPU training, and sparring under `/data2/catfish/` (`<= 50 GB` hard ceiling). Never touch `/data` or sibling directories, and never run live Lichess hosting on `nik`.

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
