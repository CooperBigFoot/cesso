# Catfish: Adversarial Multi-Head NNUE Chess Engine

Build **`catfish`**, a new neural chess engine inside this repository that is strictly separate from Vanguard. Catfish targets **both** high raw blitz strength—decisively beating the 2450–2650+ Lichess bot pool and pushing toward **2800+ Lichess blitz**—**and** an unmistakable, creative, deceptive middlegame style that exploits how standard NNUE engines evaluate and search under real blitz clocks.

This is a standalone vision with no associated GitHub issue.

## Why Catfish exists

Live 3+2 blitz testing of `vanguard-v2` (a local gitignored diagnostic series under `.cesso/benchmarks/rated-blitz-20261129-132907/`, showing 5W–5L–1D across 11 finished games against 2438–2564 bots at the time of authoring, with sustained deficits of at least 1.5 pawns in 7 of 11 games) exposed the gap between calibrated `Stockfish UCI_Elo` testing and live NNUE bots. In [Vanguard v2's experimentation log](../experimentation/2026-11-29-vanguard-v2-against-nnue-opponents.md), `vanguard-v2` scored 40.6% against `Stockfish UCI_Elo=2800`, where artificial move noise rewards root traps, yet real 2500+ Lichess NNUE bots steadily out-evaluate classical HCE on quiet middlegame moves without making random blunders.

At the same time, simply cloning a generic scalar NNUE trained on public Stockfish `test80` binpacks recreates a weaker Stockfish rather than an original engine. Catfish breaks out of the "everyone has the same open-source data" trap by changing **what the network predicts**, **how search uses those predictions**, and **how training data evolves** through empirical Lichess blunder mining and continuous adversarial sparring against real open-source NNUE engines.

## Repository boundaries and stack

- **Monorepo placement:** Build `catfish` as its own cleanly separated module/workspace inside this repository (e.g., `src/catfish/`), exposing its own UCI entrypoint rather than registering as an `EvalProfile` in `cesso.engine.profiles.PROFILES` (which `tests/test_evaluation.py` tests against Vanguard's `eval_fen`). Reuse `cesso`'s tested bitboards (`src/cesso/engine/attacks.pyx`), zero-allocation `make_move`/`unmake_move` (`src/cesso/engine/position.pyx`), Lazy SMP/UCI plumbing, tournament viewer, and Docker/Lichess operations where clean—noting that `src/cesso/lichess/` (`guard.py`, `controller.py`, `config.py`) currently assumes a single bot container/token and will need parameterization or isolation to run Catfish concurrently on its own BOT account.
- **Vanguard purity (hard constraint):** Update `CLAUDE.md` so the zero-neural-network / no-trained-weights constraint remains strictly scoped to **Vanguard** (`src/cesso/engine/evaluation.pyx` and all existing HCE profiles: `classic`, `sharp`, `asymmetric`, `storm`, `vanguard`, `vanguard-v2`). Do not alter Vanguard's rule-based evaluation or regress its tests, `perft`, or behavior.
- **Unified Python + Cython + PyTorch stack:** Keep the entire engine in **Python 3.12 + compiled Cython (`.pyx`/`.pxd`, `nogil`, `-O3`)**, with **PyTorch + CUDA** used exclusively for offline training on the UZH VM. Preserve the repository's no-handwritten-`.c`/`.cpp`/`.rs` rule (including the `tests/test_repo_constraints.py` ban on `cdef extern from` inline C). Because `tests/test_repo_constraints.py` currently forbids ML dependencies anywhere in root `pyproject.toml`, keep offline PyTorch dependencies isolated from the root `cesso` package (or update the constraint test alongside `CLAUDE.md` so runtime `cesso` remains ML-free).
- **Zero PyTorch at inference:** Offline PyTorch training exports compact quantized binary weights (`.bin`, noting `tests/test_repo_constraints.py` forbids `.pt`/`.pth`/`.onnx`/`.nnue`/`.safetensors` in git) loaded directly by `nogil` Cython on CPU. The language-agnostic binary format also leaves a clean future option to swap only the inference kernel if hand-tuned SIMD is ever wanted later.
- **Historical lesson from `v0.1.45`:** Git tag `v0.1.45` (`rust-archive`) preserved an earlier Rust + Bullet NNUE engine that lost to Cython HCE `vanguard` (`44%`, `-42 Elo`; see [initial experimentation log](../experimentation/2026-11-28-python-rule-based-lichess-engine.md)). Inspection showed why: it used non-king-bucketed `Chess768` features and called a full accumulator refresh from scratch for both perspectives at every leaf node instead of incremental updates. Catfish must use incremental accumulators and king-perspective bucketing from the start.

## Architecture: Catfish neural & search design

Catfish combines five synergistic neural and search mechanisms on CPU:

1. **Big + Small Dual-NNUE (incremental + Finny tables in `nogil` Cython):**
   - A tiny, ultra-fast incremental **Small Net** handles trivial quiescence and far-from-beta lazy cutoffs to sustain high CPU throughput (targeting ~1M–2M+ single-threaded NPS on modern x86_64/ARM64 CPUs via `-O3` auto-vectorized `int16_t` loops).
   - A mirrored king-bucketed (`HalfKA_hm`) incremental **Big Net** with Finny refresh tables evaluates middlegame, PV, and near-alpha-beta nodes.
2. **Catfish Multi-Head Output on the Big Net — `(p_win, p_draw, p_loss, σ_cliff, δ_mirage)`:**
   - **`(p_win, p_draw, p_loss)`:** 3-class objective game-outcome probabilities separating dead `0.00` draws from double-edged `0.00` middlegame battles, mapped to an objective scalar truth value `V_true` (in a shared scalar unit with `δ_mirage`, e.g., centipawns).
   - **`σ_cliff` (*Sharpness / Blunder Cliff*):** Predicts position fragility—how steeply opponent outcomes collapse on suboptimal replies and empirical blitz blunder potential.
   - **`δ_mirage` (*Catfish Mirage*):** Predicts `E_deep(s) - E_shallow_standard_NNUE(s)` in the same scalar unit as `V_true`—how strongly a standard/shallow NNUE misreads the position.
3. **Asymmetric Risk-Inversion & Volatility-Guided Search:**
   - In objectively equal or slightly worse middlegames, apply a strictly capped practical preference for low-`p_draw`, high-`σ_cliff`, high-`δ_mirage` positions, exposed via a tunable UCI `CatfishRisk` option.
   - When clearly winning, **invert the sign on `σ_cliff`** so Catfish actively minimizes volatility and converts won positions cleanly with zero counterplay.
   - Feed `σ_cliff` directly into Late Move Reductions (LMR), selective extensions, and clock allocation—searching deeper and allocating more time on volatile middlegame transitions while pruning harder and moving faster in flat positions.
4. **Factorized Neural Quiet-Move Intuition Head (`from[64] + to[64]` at `depth >= 4`):**
   - Computed off the Big Net's shared incremental accumulator only at high-depth nodes (`depth >= 4`, a small fraction of total nodes), scoring legal quiet middlegame moves to drive quiet move ordering and LMR modulation so subtle positional plans are not reduced out of sight.
5. **"Two-Mind" Adversarial Search (`V_true` vs. `V_opp = V_true - δ_mirage`):**
   - At critical middlegame root and near-root nodes—strictly inside an objective `V_true` truth guardrail so Catfish does not hang forced tactics—model what a standard NNUE opponent (`V_opp`) finds tempting and prefer lines whose `V_opp`-natural reply drops sharply under `V_true`.

## Training data, UZH VM workflow, and adversarial loop

Training and iterative data generation run on the UZH VM **`nik`** (`ssh ubuntu@172.23.211.16` using `~/.ssh/id_ed25519` over UZH Wi-Fi or UZH VPN; documented in sibling repo `../hydrologeez/README.md`: Ubuntu 24.04, 15 vCPUs, ~58 GiB RAM, NVIDIA L4 23 GiB VRAM, driver `595.91.07`, two ~4.9 TiB disks at `/data` and `/data2`; `nvcc` was not preinstalled as of the Nov 17 snapshot, so PyTorch CUDA wheels avoid a system CUDA toolkit setup).

- **Storage & host guardrails:**
  - All `nik` CPU/GPU resources may be used for offline training and sparring iterations, subject to a **strict `<= 50 GB` total disk ceiling** under `/data2/catfish/`.
  - Extract compact binary training shards and delete temporary raw archives immediately after extraction.
  - Never touch hydrology data under `/data` and never reformat or alter mounted filesystems.
  - **Do not keep Catfish running live on the UZH VM.** Live Lichess hosting must run off-VM on CPU (local Docker or Hetzner).
- **Seed data & empirical blunder mining:**
  - Bootstrap **Gen 0** from open-source training positions combined with empirical 2300–2700 Lichess middlegame positions where clocked opponents actually blundered.
  - Relabel/enrich positions to generate supervision for all heads: `(p_win, p_draw, p_loss)`, `σ_cliff`, `δ_mirage`, and best quiet moves.
- **Iterative Adversarial Exploiter loop (`Gen 0 → Gen 1 → Gen 2+`):**
  - Run automated blitz sparring gauntlets on `nik`'s 15 vCPUs against a 4-engine sparring pool: **Stockfish**, **Berserk**, **Alexandria** (or **Obsidian**), and **`vanguard-v2`**.
  - Harvest and upweight both (a) **Catfish's own middlegame collapses** (deep-relabeled to permanently patch evaluation/search blind spots) and (b) **real opponent blitz blunders** (reinforcing `σ_cliff` and `δ_mirage` trap patterns).
  - Retrain/fine-tune successive generations on the L4 and measure Elo and practical-style progression between generations.

## Staged verification & observable success criteria

Build and verify in modular increments so every ambitious component earns its place empirically rather than shipping as an untested monolith:

1. **Correctness & parity:**
   - Quantized Cython `nogil` inference matches PyTorch reference outputs within tight quantization tolerance across random and tactical positions; incremental accumulator updates (including king moves, castling, captures, promotions, en passant, and Finny refreshes) match full refreshes bit-for-bit.
   - All existing `cesso` tests (`pytest`), `ruff`, `perft`, and Vanguard rule-based constraints continue to pass without regression.
2. **Staged ablations on `nik`:**
   - Establish **Gen 0** (Big Multi-Head + Quiet-Move Intuition) as a working, playable baseline with verified single-thread and multi-thread NPS.
   - Ablate and verify each added mechanism—Small lazy net (NPS + clocked Elo), Volatility-Guided LMR/extensions/TM, Asymmetric Risk-Inversion, and Two-Mind Adversarial Search—in balanced-color gauntlets with verified PGN identities, zero illegal moves, and zero time forfeits.
   - Benchmark **Disciplined Predator** vs. **Chaos Gambler** `CatfishRisk` presets head-to-head against the 4-engine sparring pool so empirical blitz results choose the default live setting.
3. **Adversarial progression & strength bar:**
   - Demonstrate measurable Elo and/or practical middlegame conversion gains across generations (`Gen 0 → Gen 1 → Gen 2+`), a decisive head-to-head margin over `vanguard-v2`, and competitive performance against the 4-engine sparring pool calibrated toward **2800+ Lichess blitz**.
   - Record configurations, sample sizes, scores with uncertainty, NPS, and representative practical-style middlegame games (including opponent refutations and missed exploits, not only highlights) in a new `planning/experimentation/` log.
4. **Live CPU deployment readiness:**
   - Package Catfish for CPU-only Docker/Hetzner `lichess-bot` execution under its own **separate Lichess BOT account** (`cess-bot` stays pure Vanguard), validated with config/dry-run checks and zero committed secrets or raw datasets. Any optional Hetzner verification respects the repository's `$3.00` cumulative budget ledger cap (`$2.67` remaining as of 2026-11-29).

## Explicit exclusions

- **No `vanguard-v3` work here:** Improving Vanguard's classical rule-based HCE (including future classical regression/Texel parameter tuning) is explicitly deferred to a separate follow-up effort.
- **No Rust, C, or C++ handwritten engine sources:** Keep the unified Python + Cython + PyTorch stack.
- **No live Lichess hosting on `nik`:** The UZH VM is strictly for offline datagen, training, and benchmarking.
- **No committed secrets, raw archives, or bulky intermediate checkpoints:** Keep tokens, SSH keys, training datasets, and temporary checkpoints out of git.

## Material risks & open engineering discretion

- **UZH VM connectivity & CUDA wheel verification:** `172.23.211.16` requires UZH Wi-Fi or VPN (unreachable during planning) and driver/PyTorch CUDA compatibility should be verified with a quick smoke test before large shard generation.
- **Cython auto-vectorization ceiling:** Auto-vectorized Cython loops will trail hand-written AVX-512 intrinsics; verify real NPS early and rely on Big+Small lazy eval and Finny tables to keep CPU speed high.
- **Risk-shaping over-aggression:** Over-weighting `σ_cliff` or `δ_mirage` can bleed objective Elo; enforce strict `V_true` guardrails, winning risk-inversion, and ablation gating.
- **Left to implementing-agent discretion:** Exact internal package/CLI/Docker layout and compact `.bin` weight packaging/tracking strategy; exact network widths, king-bucket count/mapping, Finny layout, `QA`/`QB` quantization constants, compiler flags, and `.bin` wire format; exact `V_true` conversion, loss weights, binary shard schema, Lichess archive slices, relabeling node budgets, and gauntlet game counts/time controls; exact UCI option definitions beyond `CatfishRisk` and standard UCI controls.
