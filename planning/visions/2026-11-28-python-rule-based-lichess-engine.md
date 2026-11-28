# Python Rule-Based Lichess Chess Engine

## Desired Outcome

Replace the legacy Rust/NNUE chess engine in `CooperBigFoot/cesso` with a clean, from-scratch rewrite in **fast Python**: a purely rule-based (zero neural networks) UCI chess engine driven by an interesting, unorthodox hardcoded evaluation function.

The strategic goal is to test whether a lean, high-speed, purely hardcoded evaluation can beat online chess engines—including NNUE-based bots on Lichess—by maximizing search speed and depth while steering games into sharp, asymmetric, or calculation-heavy positions that are difficult for NNUE opponents to evaluate cleanly.

Alongside the engine itself, the repository will own two operational workflows:
1. **Ephemeral Hetzner Cloud benchmarking** (within a ~$3 total development/benchmarking budget) so heavy multi-game strength and speed experiments run in the cloud instead of stressing the local workstation.
2. **Built-in Lichess launch and lifecycle control** (wrapping the official `lichess-bot`), documented in `CLAUDE.md`, so the owner can run self-hosted or tell any future agent *"launch the engine online and make it open to challenges"* (as well as toggle automated bot matchmaking, check status, or take the bot offline).

This is a standalone vision with no associated GitHub discussion issue.

## Externally Observable Evidence of Success

- **Clean Python repository:** The final legacy Rust commit (`v0.1.45`) is preserved via a git tag (e.g., `rust-archive`), and the Rust workspace (`Cargo.toml`, `Cargo.lock`, `crates/`, `src/main.rs`), NNUE weights (`nets/`), training crate (`train/`), old `data/`, and Rust scripts are removed from `main`. `README.md` and `CLAUDE.md` are rewritten for the Python project and include clear agent playbooks for Hetzner benchmarking and Lichess launch/teardown.
- **Standalone fast Python UCI engine:** The engine speaks standard UCI (`uci`, `isready`, `position`, `go`, `stop`, `quit`), passes legality/perft and tactical sanity checks, contains zero neural networks or trained neural weights, and contains no handwritten C, C++, or Rust source code in this repository.
- **Measured speed and strength progression:** Speed (nodes/sec, depth) and playing strength (A/B self-play across evaluation variants plus benchmark matches against capped-Elo Stockfish and/or the archived Rust `cesso` baseline) are empirically measured on ephemeral Hetzner VMs within the ~$3 dev budget, with zero benchmark VMs left running afterward.
- **Turnkey online Lichess operation:** Repo-owned CLI commands and Dockerized `lichess-bot` tooling launch the engine cleanly (both locally self-hosted and on an on-demand Hetzner VM), accept incoming Lichess challenges with external books/explorer/tablebases disabled, support opt-in automated bot matchmaking, complete live Lichess games without timeouts/forfeits/illegal moves, and tear down cleanly when taken offline.

## Settled Decisions and Constraints

### Repository Cleanup
- Tag the last Rust commit (e.g., `rust-archive`) for easy historical lookup, then delete all legacy Rust/NNUE/training files directly on `main`.
- Replace the legacy Rust `CLAUDE.md` (including its `Cargo.toml` patch-bump rule) with Python guidelines and operational agent commands.

### Fast Python and No-NN Boundary
- **Zero neural networks (hard constraint):** Evaluation must be 100% hardcoded / rule-based (no NNUE, no trained neural weights, no ML inference).
- **Python source only:** Do not write raw C, C++, or Rust engine files in `cesso`.
- **Acceleration allowed:** Third-party Python packages are allowed whenever faster than hand-rolled Python (e.g., `bulletchess`, `python-chess`, `numpy`). Compiled-Python toolchains (**Numba `@njit`**, **Cython**) are explicitly permitted so the hot search/evaluation loop can achieve native-level nodes/sec and genuinely compete on depth against compiled NNUE engines.

### Evaluation, Search, and Strength Target
- **Strategic direction:** Build a lean, ultra-fast hardcoded evaluation with creative, unorthodox terms designed to exploit search speed/depth and create sharp, complex, or asymmetric positions against NNUE opponents.
- **No tactical-breaking move overrides:** Keep unorthodox personality cleanly inside the evaluation and search model rather than ad-hoc move-level overrides that blunder pieces, structured cleanly so candidate rule/eval variants can be A/B tested.
- **Target bar:** Maximize playing strength as far as possible within the ~$3 development/benchmarking budget rather than gating on a rigid fixed Elo floor. Validate progress via local/VM benchmarks (capped Stockfish and/or archived Rust `cesso`) and live Lichess games.

### Lichess Integration and Pure-Model Play
- **Standalone UCI engine + official `lichess-bot`:** Keep `cesso` as a clean UCI engine, and bundle/drive the official `lichess-bot` (`lichess-bot-devs/lichess-bot`) via Docker and a repo-managed config template inside `cesso`.
- **Leave existing local `lichess-bot` untouched:** Do not modify `/Users/nicolaslazaro/thirdparty/lichess-bot`.
- **No external playing crutches:** Disable Polyglot opening books, Lichess Opening Explorer, and Syzygy endgame tablebases in the `lichess-bot` config so live Lichess games strictly measure `cesso`'s rule-based engine. Light internal opening variety on moves 1–2 is acceptable to avoid replaying identical games.
- **Default online behavior:** *"Launch the engine online and make it open to challenges"* defaults to accepting incoming challenges (humans and bots, rated and casual). Automated outgoing bot matchmaking is an explicit opt-in toggle/flag.
- **Self-hosted and cloud-capable:** Support running locally (self-hosted) or deployed on an on-demand Hetzner VM using the same containerized setup.

### Hetzner Cloud and Budget Guardrails
- **Hetzner account/context:** Provision servers under the existing authenticated `hcloud` context `pourpoint`, using the registered SSH key `nicolas-workstation`, with explicit `cesso-*` names and labels (e.g., `managed-by=cesso`).
- **~$3 total development/benchmarking budget:** Track VM runtime and estimated spend across benchmark runs to remain comfortably within ~$3.
- **Strict ephemeral teardown for benchmark VMs:** Heavy benchmarking and multi-game strength tests run on Hetzner VMs, not the local laptop. Benchmark VMs must be automatically destroyed (including on error or interruption) immediately after results are pulled back; never leave a benchmark VM idling.
- **Explicit on/off lifecycle for the live Lichess VM:** When hosted online on Hetzner, run on a small cheap instance (e.g., `cx23` or `cax11`); launching creates/starts it and stopping destroys it cleanly.
- **Secrets hygiene:** Supply `LICHESS_BOT_TOKEN` via environment variable or a gitignored local `.env` file at runtime/deploy time. Never commit tokens, credentials, or SSH private keys to git.

## Repository and Environment Facts

- **Legacy codebase (`CooperBigFoot/cesso`, `main` at `v0.1.45`):** Three-crate pure Rust UCI engine (`cesso-core`, `cesso-engine` with HCE and NNUE, `cesso-uci`), `nets/` NNUE weight files, `train/` Bullet GPU training crate, and no Lichess integration code.
- **Existing external `lichess-bot` reference:** `/Users/nicolaslazaro/thirdparty/lichess-bot` is a checkout of `lichess-bot-devs/lichess-bot` whose local `config.yml` already has an active Lichess BOT account token configured (previously running `cesso-v0.1.44-nnue-1024x8` over UCI in 3+2 blitz against 2400–2600 bots with external books/explorer/Syzygy enabled). Do not edit that checkout or commit its token.
- **Verified workstation tooling:** Python `3.14.6`, `uv`, `docker`, and `hcloud` CLI are installed locally (no `pypy3`). The `hcloud` `pourpoint` context has `0` running servers at authoring time and SSH key `nicolas-workstation` (ID `115470000`) registered.
- **Hetzner pricing context (2026):** Hourly billing is linear up to monthly caps—2-vCPU boxes (`cx23`) are ~€0.009/hr and 4-vCPU boxes (`cx33` / `cax21`) are ~€0.015–€0.018/hr (~$0.02/hr), giving dozens of hours of multi-core cloud compute within a ~$3 budget when teardown discipline is enforced.

## Open to Implementation

The implementing agent has full discretion over reversible engineering and research choices, including:
- Selecting and benchmarking the fastest Python execution stack (e.g., comparing `bulletchess` + CPython vs. Numba `@njit` vs. Cython, and pinning a wheel-compatible Python version such as 3.12/3.13 via `uv` and Docker if needed).
- Designing the search algorithm and pruning/ordering/time-management stack (iterative deepening, negamax/PVS, transposition table, quiescence search, move ordering, null-move/LMR/extensions, optional multiprocessing).
- Creatively designing, experimenting with, and A/B testing the unorthodox hardcoded evaluation function (incremental fast terms, king pressure/tropism, complexity/sharpness/imbalance scoring, dynamic piece values, draw contempt, etc.).
- Designing the exact CLI subcommands, Dockerfile structure, Hetzner provisioning/teardown scripts, and match-runner/benchmarking harness.

## Material Risks and Uncertainties

- **Python NPS vs. compiled NNUE engines:** Pure interpreted Python (even with C-backed `bulletchess`) typically tops out around 50k–150k NPS per core, far below compiled C++/Rust NNUE bots (1M–20M+ NPS). Early NPS prototyping should test whether compiling the hot search/eval loop (Cython or Numba `@njit`) is necessary to achieve the depth/speed thesis before investing heavily in evaluation tuning.
- **Python 3.14 package/wheel compatibility:** The local workstation has Python 3.14.6, where C-extension/JIT packages (`bulletchess`, `numba`, etc.) may lack prebuilt wheels. Pinning a supported Python version (e.g., 3.12 or 3.13) via `uv` and Docker mitigates build failures.
- **Orphaned cloud VMs and budget overrun:** An interrupted script or unhandled exception during Hetzner benchmarking could leave a VM running and consume the ~$3 budget. Provisioning tooling should enforce `try/finally` or signal-trapped teardown, tag servers with `managed-by=cesso`, and verify `hcloud server list` before and after runs.
- **Lichess matchmaking calibration:** If automated bot matchmaking is enabled, starting with an appropriate rating window (rather than the legacy Rust NNUE's 2400–2600 range) is needed to get meaningful games while the new Python engine's strength is calibrated.
