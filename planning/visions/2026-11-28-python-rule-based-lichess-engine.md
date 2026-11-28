# Python Rule-Based Lichess Chess Engine

## Desired Outcome

Replace the legacy Rust/NNUE chess engine in `CooperBigFoot/cesso` with a clean, from-scratch rewrite in **fast Python**: a purely rule-based (zero neural networks) UCI chess engine driven by an interesting, unorthodox hardcoded evaluation function.

The strategic goal is to test whether a lean, high-speed, purely hardcoded evaluation can beat online chess engines—including NNUE-based bots on Lichess—by maximizing search speed and depth while steering games into sharp, asymmetric, or calculation-heavy positions that are difficult for NNUE opponents to evaluate cleanly.

Alongside the engine itself, the repository will own two operational workflows:
1. **Ephemeral Hetzner Cloud benchmarking** (within a ~$3 total development/benchmarking budget) so heavy multi-game strength and speed experiments run in the cloud instead of stressing the local workstation.
2. **Built-in Lichess launch and lifecycle control** (wrapping the official `lichess-bot`), documented in `CLAUDE.md`, so the owner can run self-hosted or tell any future agent *"launch the engine online and make it open to challenges"* (as well as toggle automated bot matchmaking, check status, or take the bot offline).

This is a standalone vision with no associated GitHub discussion issue.

## Externally Observable Evidence of Success

- **Clean Python repository:** The final legacy Rust commit (`v0.1.45`, already tagged; optionally also tagged `rust-archive`) remains preserved in git history, and the Rust workspace (`Cargo.toml`, `Cargo.lock`, `crates/`, `src/main.rs`), NNUE weights (`nets/`), training crate (`train/`), and Rust scripts are removed from `main` via normal branch/PR workflow rather than kept alongside Python. `README.md` and `CLAUDE.md` are rewritten for the Python project and include clear agent playbooks for Hetzner benchmarking and Lichess launch/teardown.
- **Standalone fast Python UCI engine:** The engine implements standard UCI (`uci`, `isready`, `ucinewgame`, `setoption`, `position`, `go` with clock/movetime limits, `stop`, `quit`), passes legality/perft and tactical sanity checks, contains zero neural networks or trained neural weights, and contains no handwritten C, C++, or Rust source files in this repository.
- **Measured speed and strength progression:** Speed (nodes/sec, depth) and playing strength (A/B self-play across evaluation variants plus benchmark matches against capped-Elo Stockfish and/or the archived Rust `cesso` baseline, run with opening books and tablebases disabled against a fixed opening suite) are empirically measured on ephemeral Hetzner VMs within the ~$3 dev budget, with zero benchmark VMs left running afterward.
- **Turnkey online Lichess operation:** Repo-owned CLI commands and Dockerized `lichess-bot` tooling launch the engine cleanly (both locally self-hosted and on an on-demand Hetzner VM), accept incoming Lichess challenges with opening books and tablebases enabled for live play, support opt-in automated bot matchmaking, complete live Lichess games without timeouts/forfeits/illegal moves, and tear down cleanly when taken offline.

## Settled Decisions and Constraints

### Repository Cleanup
- Preserve the final Rust commit in git history (`v0.1.45`, optionally adding a `rust-archive` tag), then replace all legacy Rust/NNUE/training files on `main` (via normal branch/PR workflow) rather than maintaining an archive directory.
- Keep `data/` gitignored (never committing book or tablebase binaries to git), update `data/README.md` for Python tooling, and add Python/Cython/ledger rules (`*.c`, `*.so`, `.venv/`, etc.) to `.gitignore`. Provide reproducible download tooling/documentation for Polyglot books and Syzygy tablebases.
- Replace the legacy Rust `CLAUDE.md` (including its `Cargo.toml` patch-bump rule) with Python guidelines and operational agent commands.

### Fast Python and No-NN Boundary
- **Zero neural networks (hard constraint):** Evaluation must be 100% hardcoded / rule-based (no NNUE, no trained neural weights, no ML inference).
- **Python-ecosystem source only:** Do not write handwritten `.c`, `.cpp`, or `.rs` engine files in `cesso`.
- **Acceleration allowed:** Third-party Python packages are allowed whenever faster than hand-rolled Python (e.g., `bulletchess`, `python-chess`, `numpy`). Compiled-Python toolchains—including **Numba `@njit`** and **Cython** (`.pyx`/`.pxd` source files, with generated `.c`/`.so` build artifacts gitignored)—are explicitly permitted so the hot search/evaluation loop can achieve native-level nodes/sec and genuinely compete on depth against compiled NNUE engines.

### Evaluation, Search, and Strength Target
- **Strategic direction:** Build a lean, ultra-fast hardcoded evaluation with creative, unorthodox terms designed to exploit search speed/depth and create sharp, complex, or asymmetric positions against NNUE opponents.
- **No tactical-breaking move overrides:** Keep unorthodox personality cleanly inside the evaluation and search model rather than ad-hoc move-level overrides that blunder pieces, structured cleanly so candidate rule/eval variants can be A/B tested.
- **Target bar:** Maximize playing strength as far as possible within the ~$3 development/benchmarking budget rather than gating on a rigid fixed Elo floor. Validate progress via cloud benchmarks (capped Stockfish and/or archived Rust `cesso`) and live Lichess games.

### Lichess Integration, Opening Books, and Tablebases
- **Standalone UCI engine + official `lichess-bot`:** Keep `cesso` as a clean UCI engine, and bundle/drive the official `lichess-bot` (`lichess-bot-devs/lichess-bot`) via Docker and a repo-managed config template inside `cesso`. Leave `ponder` disabled in `lichess-bot` config unless UCI pondering is implemented.
- **Leave existing local `lichess-bot` untouched:** Do not modify `/Users/nicolaslazaro/thirdparty/lichess-bot`.
- **Opening books & tablebases for live Lichess play:**
  - **Opening books:** Enable opening books in `lichess-bot`—downloaded Polyglot `.bin` book(s) (optionally favoring sharp/unorthodox lines that feed the anti-NNUE middlegame strategy) and/or Lichess Opening Explorer as a fallback.
  - **Tablebases:** Enable `lichess-bot`'s built-in **Lichess online EGTB** (free 7-piece Syzygy root lookups with zero disk overhead), and support downloading local 3–4–5 piece Syzygy tablebases (~974 MB full; ~378 MB `.rtbw` WDL-only) into gitignored `data/` if the implementing agent adds in-search endgame probing.
- **Clean benchmarking isolation:** Keep opening books and tablebases **disabled** during Hetzner A/B self-play and baseline benchmarks (using a fixed opening test suite) so measured Elo changes cleanly reflect search and evaluation improvements.
- **Default online behavior:** *"Launch the engine online and make it open to challenges"* defaults to accepting incoming challenges (humans and bots, rated and casual). Automated outgoing bot matchmaking is an explicit opt-in toggle/flag.
- **Self-hosted and cloud-capable:** Support running locally (self-hosted) or deployed on an on-demand Hetzner VM using the same containerized setup.

### Hetzner Cloud and Budget Guardrails
- **Hetzner account/context:** Provision servers under the existing authenticated `hcloud` context `pourpoint`, using the registered SSH key `nicolas-workstation`, with explicit `cesso-*` names and labels (e.g., `managed-by=cesso`).
- **~$3 development/benchmarking budget:** Track cumulative VM runtime, started-hour billing, and estimated spend across benchmark runs (e.g., via a local gitignored ledger/log) so total development and benchmarking spend stays comfortably within ~$3. Prefer running batches of experiments within a single ephemeral VM session rather than many short create/destroy cycles that waste started-hour minimums. Ongoing user-initiated live Lichess hosting is tracked separately from the dev/benchmark budget.
- **Strict ephemeral teardown for benchmark VMs:** Heavy benchmarking and multi-game strength tests run on Hetzner VMs, not the local laptop. Benchmark VMs must be automatically destroyed (including on error or interruption) immediately after results are pulled back; never leave a benchmark VM idling.
- **Explicit on/off lifecycle for the live Lichess VM:** When hosted online on Hetzner, run on a small cheap available instance (40 GB NVMe—plenty of room for downloaded books/5-piece Syzygy if used); query available server types/locations dynamically (e.g., `cx23` in `hel1` when higher-core or ARM types lack stock). Launching creates/starts it and stopping destroys it cleanly.
- **Secrets hygiene & duplicate-session guard:** Supply `LICHESS_BOT_TOKEN` via environment variable or a gitignored local `.env` file at runtime/deploy time. Never commit tokens, credentials, or SSH private keys to git, and never silently copy credentials out of `/Users/nicolaslazaro/thirdparty/lichess-bot`—if `LICHESS_BOT_TOKEN` is missing, fail cleanly with clear setup instructions. Guard against launching conflicting concurrent bot sessions on the same token by checking local containers/processes (including external `lichess-bot`), running `cesso-*` Hetzner VMs, and/or active Lichess account state.

## Repository and Environment Facts

- **Legacy codebase (`CooperBigFoot/cesso`, `main` at `df092a1`, tagged `v0.1.45`):** Three-crate pure Rust UCI engine (`cesso-core`, `cesso-engine` with HCE and NNUE, `cesso-uci`), `nets/` NNUE weight files, `train/` Bullet GPU training crate, `scripts/`, and `data/README.md` (which documents download URLs for ~57 MB Polyglot `.bin` books and ~974 MB 3–4–5 piece Syzygy tablebases; `.gitignore` already ignores `/data/*` except `!/data/README.md` and ignores `.env`). No Lichess integration code exists in `cesso`.
- **Existing external `lichess-bot` reference:** `/Users/nicolaslazaro/thirdparty/lichess-bot` is a checkout of `lichess-bot-devs/lichess-bot` whose local `config.yml` holds an active Lichess BOT account token (previously running `cesso-v0.1.44-nnue-1024x8` over UCI in 3+2 blitz against 2400–2600 rated bots; its old `/Users/nicolaslazaro/Desktop/fun/cesso/data` files are no longer on disk). Do not edit that checkout or commit its token.
- **Verified workstation tooling:** Apple Silicon (`aarch64-apple-darwin`), Python `3.14.6`, `uv`, `docker`, and `hcloud` CLI installed locally (no `pypy3`). The `hcloud` `pourpoint` context has `0` running servers at authoring time and SSH key `nicolas-workstation` (ID `115470000`) registered.
- **Hetzner server & pricing context (2026):** Hourly billing rounds up per started hour up to monthly caps—2-vCPU `cx23` (`x86_64`, 40 GB NVMe) is ~€0.0095/hr gross, 4-vCPU `cx33` (`x86_64`) is ~€0.0147/hr gross, and 4-vCPU `cax21` (`arm64`) is ~€0.0182/hr gross (~$0.02/hr). At review time, `cx33`, `cax11`, and `cax21` reported unavailable stock across `fsn1`/`nbg1`/`hel1`, while `cx23` was available in `hel1`—so provisioning automation should select available server types/locations dynamically rather than hardcoding one SKU/datacenter.
- **Archived Rust baseline details:** Tag `v0.1.45` uses Rust `edition = "2024"` (requiring `rustc` >= 1.85) and supports compile-time `--features hce` (default) or `--features nnue` (which depends on `nets/` from tag `v0.1.45`, since `nets/` is removed from `main`).

## Open to Implementation

The implementing agent has full discretion over reversible engineering and research choices, including:
- Selecting and benchmarking the fastest Python execution stack (e.g., comparing `bulletchess` + CPython vs. Numba `@njit` vs. Cython `.pyx`, and pinning a wheel-compatible Python version such as 3.12/3.13 via `uv` and Docker if needed).
- Designing the search algorithm and pruning/ordering/time-management stack (iterative deepening, negamax/PVS, transposition table, quiescence search, move ordering, null-move/LMR/extensions, optional multiprocessing, optional local 3–5 piece Syzygy in-search probing).
- Creatively designing, experimenting with, and A/B testing the unorthodox hardcoded evaluation function (incremental fast terms, king pressure/tropism, complexity/sharpness/imbalance scoring, dynamic piece values, draw contempt, etc.).
- Selecting or curating Polyglot opening book files and download automation for live Lichess play.
- Designing the exact CLI subcommands, Dockerfile structure, Hetzner provisioning/teardown scripts, and match-runner/benchmarking harness.

## Material Risks and Uncertainties

- **Python NPS vs. compiled NNUE engines:** Pure interpreted Python (even with C-backed `bulletchess`) typically tops out around 50k–150k NPS per core, far below compiled C++/Rust NNUE bots (1M–20M+ NPS). Early NPS prototyping should test whether compiling the hot search/eval loop (Cython or Numba `@njit`) is necessary to achieve the depth/speed thesis before investing heavily in evaluation tuning.
- **Python 3.14 & cross-architecture compatibility:** The local workstation is Apple Silicon (`arm64`) running Python 3.14.6, where C-extension/JIT packages (`bulletchess`, `numba`, etc.) may lack prebuilt wheels, and Hetzner `cx*` instances are `x86_64` while `cax*` instances are `arm64`. Pinning Python 3.12/3.13 via `uv`/Docker and building directly on the target VM (or targeting matching architectures) avoids wheel and binary mismatches.
- **Archived Rust baseline build cost:** Benchmarking against the archived Rust `v0.1.45` engine (HCE and/or NNUE) on Hetzner requires checking out tag `v0.1.45` (for `nets/` and Cargo sources) and compiling a Linux binary with `rustc` >= 1.85 (Rust `edition = "2024"`); build once per architecture rather than rebuilding repeatedly.
- **Orphaned cloud VMs and budget overrun:** An interrupted script or unhandled exception during Hetzner benchmarking could leave a VM running and consume the ~$3 budget. Provisioning tooling should enforce `try/finally` or signal-trapped teardown, tag servers with `managed-by=cesso`, log cumulative runtime/cost, and verify `hcloud server list` before and after runs.
- **Lichess matchmaking calibration:** If automated bot matchmaking is enabled, starting with an appropriate rating window (rather than the legacy Rust NNUE's 2400–2600 range) is needed to get meaningful games while the new Python engine's strength is calibrated.
