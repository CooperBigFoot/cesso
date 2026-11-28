# Experimentation Log: Python Rule-Based Lichess Chess Engine

Linked vision: [2026-11-28-python-rule-based-lichess-engine.md](../visions/2026-11-28-python-rule-based-lichess-engine.md)

## 1. Execution Stack Selection (CPython vs. Cython `nogil`)

- **Question:** Can pure Python (`chess` / `python-chess`) drive competitive alpha-beta search throughput, or is compiling the hot bitboard/search/evaluation loop via Cython `.pyx`/`.pxd` needed?
- **Setup:** Apple Silicon (`arm64`, Python 3.12.11, Cython 3.3.2 with `-O3`) local micro-benchmark comparing `chess.Board` full `push`/`pop` node traversal (no evaluation or TT) against a `nogil` Cython 64-bit bitboard loop.
- **Observations:**
  - `python-chess` leaf-counted `perft(4)` (startpos): 1,475,962 NPS (`perft(3)` Kiwipete: 1,960,730 NPS) because `.count()` avoids leaf `push`/`pop`.
  - `python-chess` full `push`/`pop` traversal with no eval or move ordering: **461,860 NPS** (startpos d=4) and **468,146 NPS** (Kiwipete d=3). Adding Python-level evaluation, move scoring, and TT lookups per node would reduce this further.
  - Cython `nogil` 64-bit bitboard loop (`50,000,000` iterations): **2,217,438,282 ops/s** (0.0225s).
- **Limitations:** Micro-benchmark isolates bitboard/traversal overhead without full chess search/eval logic; real engine NPS will be measured directly once `cesso.engine` is implemented.
- **Decision:** Implement the chess board, move generation, evaluation, transposition table, and search in compiled **Cython (`.pyx`/`.pxd`, `nogil`)** using zero handwritten `.c`/`.cpp`/`.rs` files, with Python 3.12 for UCI, CLI, data tooling, Hetzner orchestration, and Lichess lifecycle control.

## 2. Hetzner Cloud Benchmarks & Evaluation Tuning

### Session 1 (InfrastructureBringup + `sharp` / `storm` / `classic`, run `20261128-205434`)

- **VM:** Hetzner `cx43` (8 vCPU x86_64, `fsn1`), duration `996.22s`, billed 1 started hour (`$0.030995` USD in `.cesso/budget_ledger.jsonl`).
- **Outcome:** Completed `nps_bench`, profile A/B (`storm` vs `classic`), Stockfish 1800/2000/2200, and Rust `v0.1.45` HCE/NNUE matches, then caught a bug in the pinned `lichess-bot` commit hash (`dd706e720a79` truncated) during the Docker build verification and missing `rsync_pull` in `finally`. Both bugs were fixed before Session 2.

### Session 2 (Complete Batched Suite + `vanguard` vs `storm` vs `classic` + Docker Validation, run `20261128-211439`)

- **Setup:** Ephemeral Hetzner `cx33` (4 vCPU x86_64, `hel1`), duration `2071.4s`, billed 1 started hour (`$0.016466` USD). Opening books and Syzygy tablebases disabled; `openings/benchmark_suite.epd`, `TC=5+0.05`, `1t`, `32MB` hash (`Stockfish 16MB`).
- **Throughput (`nps_bench.txt`, `depth=9`, 6-position suite):**
  - `1 thread`: `181,410` nodes in `0.275s` (**660,496 NPS**)
  - `4 threads` (Lazy SMP): `502,896` nodes in `0.294s` (**1,711,121 NPS**, 2.59× speedup)
- **A/B Profile Tournament (60 games each):**
  - `cesso-vanguard` vs `cesso-storm`: **22W–16L–22D** (55.00%, **+34.86 ± 62.20 Elo**, LOS **86.82%**)
  - `cesso-storm` vs `cesso-classic`: **19W–16L–25D** (52.50%, **+17.39 ± 65.85 Elo**, LOS **70.01%**)
  - `cesso-vanguard` vs `cesso-classic`: **16W–16L–28D** (50.00%, **0.00 ± 48.46 Elo**, LOS **50.00%**)
- **Stockfish Calibration Ladder (`cesso-vanguard`, 40 games per level):**
  - vs `Stockfish UCI_Elo=2200`: **32W–7L–1D** (81.25%, **+254.73 ± 165.46 Elo**, LOS **100.00%**)
  - vs `Stockfish UCI_Elo=2400`: **27W–9L–4D** (72.50%, **+168.40 ± 119.83 Elo**, LOS **99.97%**)
  - vs `Stockfish UCI_Elo=2600`: **21W–12L–7D** (61.25%, **+79.53 ± 99.53 Elo**, LOS **95.28%**)
- **Archived Rust `v0.1.45` Comparison (`cesso-vanguard`, 50 games each):**
  - vs `cesso-rust-v0.1.45-hce`: **48W–0L–2D** (98.00%, **+676.08 Elo**, LOS **100.00%**)
  - vs `cesso-rust-v0.1.45-nnue`: **15W–9L–26D** (56.00%, **+41.89 ± 66.47 Elo**, LOS **89.67%**)
- **Docker Build & `lichess-bot` Schema Check:** Built `cesso-lichess:bench` from `Dockerfile` (`lichess-bot` commit `960bcad4ec5069547cc5fcfd496c47a70280ff56`) and validated generated `config.yml` (`CONFIG_VALIDATED`, `DOCKER_DRY_OK`).
- **Cumulative Hetzner Spend:** 4 logged sessions (`2` early bringup failures + Session 1 + Session 2), totaling **$0.0804 USD** out of the **$3.00** budget cap (**$2.9196** remaining), with 0 active benchmark VMs after teardown.
- **Decision:** Keep `PROFILES["default"] = PROFILES["vanguard"]`, as `vanguard` beat `storm` head-to-head (+34.86 Elo) and beat Stockfish up through `UCI_Elo=2600` (61.25%) as well as archived Rust `v0.1.45` HCE (98.00%) and NNUE (56.00%). Calibrate default Lichess matchmaking range around `1800–2800`.
