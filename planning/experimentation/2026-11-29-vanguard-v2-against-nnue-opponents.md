# Experimentation Log: Vanguard v2 Against NNUE Opponents

Linked vision: [2026-11-29-vanguard-v2-against-nnue-opponents.md](../visions/2026-11-29-vanguard-v2-against-nnue-opponents.md) ([issue #4](https://github.com/CooperBigFoot/cesso/issues/4))

---

## 1. Complete 10,000-Puzzle Baseline Analysis (`vanguard` @ `3b5a263`)

- **Setup:** Completed both shards (`5,000 + 5,000 = 10,000` unique Lichess puzzles evenly split across 5 rating bands: `<1400`, `1400–1799`, `1800–2199`, `2200–2599`, `2600+`), tested with pinned `vanguard` (`1` thread, `32 MB` hash, `100,000` node cap per move) against `/usr/games/stockfish` (`30,000` nodes, `UCI_ShowWDL=True`, isolated `game` hash).
- **Verified Baseline Counts (`.cesso/puzzles/10k/counts.json`, `3,000 / 3,000` original sample outcomes reproduced):**
  - **Attack (playing the combination):** `8,223 / 10,000` solved (`82.23%`), `8,914 / 10,000` first-move correct (`89.14%`), `24,357` solver decisions.
  - **Defense (pre-blunder starting position):** `916` repeated historical source blunders, `9,084` chose a different move (`8,025` gaining `>= 10pp` expected WDL, `64` losing `>= 10pp`), `6,084` agreed with unrestricted Stockfish reference, and `1,313` serious defense blunders (`>= 15pp` WDL loss in positions where reference expectation exceeded `0.15`).
- **Mechanism Hypotheses Derived from Baseline Traces:**
  1. Late-move / capture-pruning & Qsearch horizon blind spots dropped tactical quiet moves and multi-move combinations (`2400+` band solved only `1,007 / 2,000`).
  2. Static HCE had persistent evaluation drift across closed/open structures without dynamic feedback.
  3. Uniform per-move clock allocation under-spent in sharp or endgame phases and over-spent on trivial forced moves.
  4. Pinned `vanguard` lost `-190.9 Elo` vs `Stockfish UCI_Elo=2800` and needed stronger classical search plus verified middlegame complication/trap selection to create hard decisions for clocked NNUE opponents.

---

## 2. Hetzner `cx43` Ablations & Speculative Trials

All cloud ablations ran on ephemeral Hetzner `cx43` (8 vCPU x86_64, `hel1`) VMs against pinned `vanguard` (`3b5a2630598e25016c7821c0343a0e28130d980c`) and `/usr/games/stockfish` (`Stockfish 16`, sha256 `00628bd9c9855c1b7ff93d7f8d51b413586cdc6336fe637f9a14a61531a05aca`) at `TC=8+0.08`, `Hash=32`, `Threads=1`, `openings/benchmark_suite.epd`, books & tablebases disabled, plus a stratified 1,000-puzzle two-sided screen (200 per rating band). PGN player identities (`verify_pgn_identities`) passed on all 49 PGNs across Sessions 1, 1B, and 1C.

### Session 1 (`cesso-s1-20261129-001550`, 17 PGNs, 50g H2H / 40g vs `sf-2800`)

| Candidate | Bench d9 Nodes (1t NPS) | vs Baseline (50g) | vs `sf-2800` (40g) | Decision & Root-Cause Finding |
|---|---|---|---|---|
| `vanguard-baseline` | `181,410` (1.05M) | — | `25.00%` (`7W-27L-6D`, `-190.85 ± 107.22`) | Pinned `3b5a263` comparison baseline |
| `exp-tm` | `181,410` (1.04M) | **`+48.96 ± 61.28`** (`57.00%`, 18-11-21) | **`32.50%`** (`-126.97 ± 115.71`, 9-23-8) | **Kept & refined** — phase/stability adaptive TM + ponderhit credit helped immediately |
| `exp-sachorizon` | `308,980` (971k) | `+20.87 ± 81.95` (`53.00%`, 18-15-17) | `22.50%` (`-214.85`) | Partial lead — in-check + check/capture double-extension bloated tree (`+128k` nodes) |
| `exp-se` | `461,896` (1.11M) | `-63.23 ± 66.54` (`41.00%`) | `22.50%` (`-214.85`) | Solved **`841/1000` puzzles** (+11 over `830` baseline), but node bloat hurt clocked Elo |
| `exp-exch` | `184,268` (852k) | `-41.89 ± 75.04` (`44.00%`) | `26.25%` (`-179.45`) | **Discarded** — static exchange-down bonus over-evaluated weak imbalances |
| `exp-pruning` | `314,154` (1.24M) | `-107.54 ± 77.94` (`35.00%`) | `12.50%` (`-338.04`) | **Failed** — `LINE_BB[from][opp_ksq] != 0` matched ~30% of quiet moves |
| `exp-safety-eg` | `214,828` (992k) | `-99.95 ± 80.14` (`36.00%`) | `10.00%` (`-381.70`) | **Failed** — `wing_danger >= 10` triggered `SAFETY_TABLE` with zero attackers |
| `exp-trap` | `217,181` (1.11M) | `-251.89 ± 88.36` (`19.00%`) | `10.00%` (`-381.70`) | **Failed** — depth-6 vs depth-17 horizon mismatch, endgame time drain (18%), omitted `info_cb` PV update |
| `exp-antisimplify` | `211,910` (1.11M) | `-346.12 ± 113.16` (`12.00%`) | `17.50%` (`-269.37`) | **Failed** — unverified endgame concessions wasted winning advantages |
| `vanguard-v2` (draft) | `818,909` (1.12M) | — | — | **Discarded** (`821/1000` puzzles, `140` blunders; `4.5×` node bloat from stacking all uncalibrated changes) |

### Session 1B (`cesso-s1b-20261129-012654`, 18 PGNs, 50g H2H / 40g vs `sf-2800`)

Fixed Session 1's bugs cleanly via exact discovered-check blockers (`_dc_blockers`), Qsearch TT depth-0 protection (`tt_store` + IIR `tt_depth == 0`), ProbCut (`eval < prob_beta`, `sc >= 1000000`), ProbCut/SE alignment, and `trap_v2` (gated to `root_phase >= 14`, `-180 <= score <= 180`, 5% time reserve, full-depth verification, and `info_cb` PV synchronization):

- **`exp-search-clean` (`search_v2`):** `+6.95 ± 77.05` (`51.0%`), **`861 / 1,000` puzzles (+31 solved, `911` first-correct)**, `20.00%` vs `sf-2800`.
- **`exp-corrhist` (`search_v2 + pawn corr_hist`):** `0.00 ± 78.34` (`50.0%`), **`32.50%`** (`-126.97 ± 79.98`) vs `sf-2800`.
- **`exp-tm-v2` (`exp-corrhist + tm_v2`):** **`+48.96 ± 76.13`** (`57.0%`, 18-11-21, `1.13M NPS`), `28.75%` vs `sf-2800`.
- **`exp-eval-threats` (`+20.87`)** and **`exp-eval-full` (`+27.85`, 54.0%)**: Small positive signal individually, **but stacking all 4 eval additions (`v2-core`, `exp-corr-eval-tm`) failed cleanly**: NPS dropped to `725k`, `exp-corr-eval-tm` scored `-99.95` vs baseline, `v2-core` dropped puzzles `861 -> 832` and scored `23.75%` vs `sf-2800`.
- **`v2-trap` (`v2-core + trap_v2(25) + anti_simplify(12)`):** Despite `v2-core` weakness (`23.75%`), adding verified `trap_v2` jumped vs `sf-2800` to **`31.25%` (`-136.97`, +65.6 Elo over `v2-core`)** with zero puzzle regression (`832` solved, `118` defense blunders < `122` baseline).

### Session 1C (`cesso-s1c-20261129-024359`, 14 PGNs, 60g H2H / 50g vs `sf-2800` / 40g vs `sf-3000`)

Dropped the slow Session 1B eval stack and added `search_v3` (quiet SEE pruning `depth <= 6`, `cut_node`/`not improving`/`tt_capture` LMR, modern history clamping `±2000`, sharper NMP, double/negative SE, tighter aspiration windows) + multi-table `corr_v2` (pawn + white/black non-pawn correction history) + tight `trap_v2(18) + anti_simplify(10)`:

| Candidate | d9 Nodes (1t NPS) | vs Baseline (60g) | vs `sf-2800` (50g) | vs `sf-3000` (40g) | 1k Puzzle (Solved / Blunders) |
|---|---|---|---|---|---|
| `exp-v3-search` | **`147,189`** (633k) | **`+154.14 ± 68.87`** (`70.83%`, LOS 100%) | `26.00%` (`-181.70`) | — | `828` / **`118`** |
| `exp-v3-tm` | **`147,189`** (751k) | **`+214.85 ± 87.50`** (**`37W-4L-19D`**, **`77.50%`**) | `27.00%` (`-172.78`) | — | `828` / **`118`** |
| `exp-v3-eval` | `156,890` (591k) | `+126.97 ± 77.47` (`67.50%`, LOS 99.98%) | `35.00%` (`-107.54`) | **`20.00%`** (`3W-27L-10D`, `-240.82`) | `828` / `126` (regressed) |
| `exp-v3-trap` | `167,961` (650k) | **`+113.94 ± 63.96`** (`65.83%`, LOS 99.99%) | **`39.00%`** (**`13W-24L-13D`**, **`-77.71`**) | `13.75%` (`3W-32L-5D`, `-318.98`) | `828` / **`118`** |
| `exp-v3-full` | `191,106` (708k) | `+154.14 ± 74.60` (`70.83%`, LOS 100%) | `26.00%` (`-181.70`) | — | `828` / **`126`** |
| `exp-tm-v2-trap` | `303,628` (806k) | `+101.21 ± 60.40` (`64.17%`, LOS 99.98%) | `32.00%` (`-130.94`) | — | **`832`** / **`114`** |

- **Final Selection Decision:** Lock `vanguard-v2` to **`exp-v3-trap`** (`king_hunt=160, imbalance_chaos=35, complexity=100, space_squeeze=100, castling_disruption=150, contempt=25, modern_search=1, correction_history=1, adaptive_time=1, trap_margin=18, anti_simplify=10`), retaining the original `vanguard` intact (`modern_search=0, ...`) and setting `PROFILES["default"] = PROFILES["vanguard-v2"]`. Why `exp-v3-trap` over `exp-v3-eval` or `exp-v3-tm`:
  1. Against `sf-2800`, `exp-v3-trap` led the entire field at **39.00% (13W)** — **`+95.1 Elo` over `exp-v3-tm` (27.00%, 7W)** and `+29.8 Elo` over `exp-v3-eval` (35.00%, 8W), confirming consistent practical gains from `trap_v2 + anti_simplify` across 3 independent sessions (Sessions 1B, 1C, and 2).
  2. Unlike `exp-v3-eval` (`126` puzzle defense blunders), `exp-v3-trap` reduced defense blunders below baseline (`118` vs `122`).
  3. Stripping unused experimental eval terms (`eval_threats`, `chaos_v2`, `king_safety_v2`, `endgame_rules`, `exchange_comp`) and dead per-piece bitboard masks from `evaluation.pyx` preserved bit-for-bit identical search node counts (`vanguard = 181,410`, `vanguard-v2 = 167,961`) while recovering **`1.05M–1.27M` 1t NPS** on `cx43` (`+61%–95%` faster than Session 1C's `650k NPS`!).

---

## 3. Session 2 Official Verification (Pinned `vanguard` vs `vanguard-v2`)

### Identities, Environment & Throughput

- **Candidate:** `id name cesso 0.3.0` (`EvalProfile=vanguard-v2`, default -> `vanguard-v2`)
- **Pinned Comparison Build (`3b5a2630598e25016c7821c0343a0e28130d980c`):** `id name cesso 0.2.0` (`EvalProfile=vanguard`)
- **Reference / Ladder Opponent:** `/usr/games/stockfish` (`id name Stockfish 16`, sha256 `00628bd9c9855c1b7ff93d7f8d51b413586cdc6336fe637f9a14a61531a05aca`)
- **Docker Dry Check:** `CONFIG_VALIDATED` + `DOCKER_DRY_OK`
- **`cx43` `bench --depth 9 --hash 32` Throughput (Session 2B hardware):**
  - Pinned `vanguard`: `1t`: `181,410` nodes (`0.144s`, **1,257,255 NPS**); `8t`: `697,216` nodes (`0.133s`, **5,235,266 NPS**).
  - `vanguard-v2`: `1t`: **`167,961` nodes (-7.4%)** (`0.132s`, **1,267,700 NPS**); `8t`: `527,143` nodes (`0.135s`, **3,892,235 NPS**).

### Full 10,000-Puzzle Joined Comparison (`.cesso/puzzles/10k-v2/` vs `10k/`)

Both sides of all 10,000 puzzles rerun separately under exact baseline settings (`1t`, `32 MB`, `100,000` nodes, SF `30k` WDL defense, zero hash carryover across sides) and joined by `PuzzleId`:

| Metric (All 10,000 Puzzles) | Pinned `vanguard` | `vanguard-v2` | Delta |
|---|---:|---:|---:|
| Attack Solved | `8,223` (82.23%) | **`8,280` (82.80%)** | **`+57`** (`+440` gained / `-383` lost) |
| First-Move Correct | `8,914` (89.14%) | **`8,942` (89.42%)** | **`+28`** |
| Defense Repeated Source Blunder | `916` | **`821`** | **`-95` (-10.4%)** |
| Different Move & Gain `>= 10pp` WDL | `8,025` | **`8,132`** | **`+107`** |
| Different Move & Loss `>= 10pp` WDL | `64` | **`57`** | **`-7`** |
| Agrees with Unrestricted SF Ref | `6,084` | **`6,182`** | **`+98`** |
| Serious Defense Blunders (`>= 15pp` loss) | `1,313` | **`1,205`** | **`-108` (-8.2%)** |
| Direct Paired Defense Swings (`>= 10pp` WDL) | — | **`590` better / `439` worse** | **`+151` net improved** |

**By Rating Band (`2,000` puzzles per band):**

| Band (Elo) | Attack Solved (`base -> v2`) | Gained / Lost | Defense Blunders (`base -> v2`) | Paired Swings (`+10pp / -10pp`) |
|---|---:|---:|---:|---:|
| Band 0 (`<1400`) | `1,985 -> 1,991` | `+10 / -4` | `116 -> 117` | `56 / 46` |
| Band 1 (`1400–1799`) | `1,931 -> 1,938` | `+27 / -20` | `198 -> 192` | `82 / 72` |
| Band 2 (`1800–2199`) | `1,809 -> 1,820` | `+69 / -58` | `265 -> 256` | `115 / 106` |
| Band 3 (`2200–2599`) | `1,491 -> 1,500` | `+141 / -132` | `346 -> 316` | `151 / 109` |
| Band 4 (`2600+`) | `1,007 -> 1,031` | **`+193 / -169`** | **`388 -> 324` (`-64`)** | **`186 / 106`** |

**Selected Lichess Theme Deltas & Representative Cases:**
- Strongest theme improvements: `veryLong` (`1,204 -> 1,248` solved, blunders `305 -> 266`), `crushing` (`3,654 -> 3,721` solved, blunders `788 -> 712`), `endgame` (`4,089 -> 4,127` solved, blunders `647 -> 609`), `middlegame` (`3,785 -> 3,806` solved, blunders `623 -> 559`), `quietMove` (`530 -> 544` solved, blunders `195 -> 156`), `defensiveMove` (`742 -> 759` solved, blunders `223 -> 196`).
- Attack regressions observed on `master` (`1,170 -> 1,155` solved, defense blunders still dropped `209 -> 198`) and `advantage` (`2,791 -> 2,782` solved, blunders `438 -> 403`), attributable to `modern_search` quiet SEE pruning below depth 6 occasionally pruning subtle quiet sacrifices inside `100k` nodes.
- **Improved example (`s9Xzn`, 1134):** Missed `endgame` fork solved (`False -> True`). Defense examples: `pRT0M` (`d4d3` `0.647` -> `h6g7` `0.899`) and `jIYzN` (`f2c2` `0.000` -> `g1h1` `0.502` vs ref `0.525`).
- **Regressed example (`MigBG`, 1271):** Defense dropped from ref-best `a3a1` (`1.000`) to `e5c6` (`0.497`); `Kucor` (`1317`) dropped `d7c6` (`0.518`) -> `b8b5` (`0.112`).

### Official Pinned H2H & Full Matched Stockfish Ladder

Fixed conditions across all 7 matches (`500` paired color-reversed games total; all 7 PGNs verified via `verify_pgn_identities`, balanced colors, `0` time forfeits, `0` illegal moves, `normal` termination on all 500 games): `TC=8+0.08`, `Hash=32 MB`, `Threads=1`, `openings/benchmark_suite.epd`, sequential `-repeat`, no opening books, no tablebases.

| Match | Games | W – L – D | Score | Elo (± 95% CI) | LOS | PGN Check |
|---|---:|---|---:|---:|---:|---|
| **`vanguard-v2` vs pinned `vanguard` (`3b5a263`)** | **100** | **`49 – 11 – 40`** | **`69.00%`** | **`+138.99 ± 54.08`** (`nElo +196.55`) | **100.00%** | `ok=True` (50/50 colors) |
| `vanguard-v2` vs `Stockfish UCI_Elo=2600` | 60 | **`41 – 13 – 6`** | **`73.33%`** | **`+175.73 ± 90.15`** (`nElo +209.71`) | **100.00%** | `ok=True` (30/30 colors) |
| Pinned `vanguard` vs `Stockfish UCI_Elo=2600` | 60 | `37 – 16 – 7` | `67.50%` | `+126.97 ± 88.66` (`nElo +141.52`) | 99.92% | `ok=True` (30/30 colors) |
| **`vanguard-v2` vs `Stockfish UCI_Elo=2800`** | **80** | **`24 – 39 – 17`** | **`40.62%`** | **`-65.92 ± 61.42`** (`nElo -84.65`) | 1.47% | `ok=True` (40/40 colors) |
| Pinned `vanguard` vs `Stockfish UCI_Elo=2800` | 80 | `10 – 50 – 20` | `25.00%` | `-190.85 ± 65.54` (`nElo -274.67`) | 0.00% | `ok=True` (40/40 colors) |
| `vanguard-v2` vs `Stockfish UCI_Elo=3000` | 60 | `3 – 45 – 12` | `15.00%` | `-301.33 ± 117.31` (`nElo -391.11`) | 0.00% | `ok=True` (30/30 colors) |
| Pinned `vanguard` vs `Stockfish UCI_Elo=3000` | 60 | `2 – 45 – 13` | `14.17%` | `-312.96 ± 97.61` (`nElo -492.01`) | 0.00% | `ok=True` (30/30 colors) |

Key takeaway: **`vanguard-v2` gained +139 Elo head-to-head over pinned `vanguard`, +48.8 Elo vs `sf-2600`, and +124.9 Elo (2.4× as many wins: 24 vs 10) against `Stockfish UCI_Elo=2800`**, plus 3 wins and 12 draws (15.0%) against `Stockfish UCI_Elo=3000`.

### Clocked NNUE Practical-Style Divergence Probe (`n=80` Middlegames)

Sampled `80` middlegame divergence positions (`phase >= 14`, `mv_v2 != mv_base` at `8+0.08`): `48` from Session 2B tournament games and `32` from untouched `shard1.csv` starting positions (`.cesso/benchmarks/session2-official/divergence_probe.json`).

- **Objective Concession (`500k`-node Stockfish reference):**
  - Across all 80 positions, mean WDL cost relative to pinned `vanguard` was effectively zero (**`+0.0010` WDL** vs `base`, `+0.0992` vs unrestricted `sf_best`).
  - Across the `78` non-mate positions: median `cost_vs_sf_cp = 19.5 cp`, mean `cost_vs_sf_cp = 51.78 cp`, mean `cost_vs_base_cp = -7.44 cp` (`vanguard-v2` chose an objectively stronger move than `vanguard` by `7.4 cp` on average, winning 37 / losing 43 cp comparisons while cutting tail blunders).
- **Opponent Errors Under Match Clock (`8+0.08`, graded at `300k` nodes):**
  - Shallow (`5k`) vs deep (`500k`) SF reply disagreement was high for both (`31/80` after `v2`, `32/80` after `base`).
  - Against clocked **`sf-2600`**, `vanguard-v2`'s move induced **`20/80` errors `>= 50 cp`** (`15/80` after `base`) and **`18/80` (`22.5%`) serious blunders `>= 10pp` WDL** — nearly **double** pinned `vanguard`'s **`10/80` (`12.5%`)**.
  - Against clocked **`sf-2800`**, immediate one-ply reply error counts were similar (`11/80` vs `13/80` `>= 50 cp`), **yet full `8+0.08` game continuations from the divergence positions strongly favored `vanguard-v2`: `49.5 / 80 (61.88%)` vs `44.0 / 80 (55.00%)`** (+6.88pp conversion advantage).
- **Preserved Representative Divergence Cases (`7` practical successes, `5` opponent refutations, `9` missed exploits logged):**
  - **Practical success (`ab_vanguard-v2_vs_base.pgn:g70:p20`):** FEN `r2q1rk1/5pb1/3pbnp1/1Np1n1Bp/4P2P/5PN1/PP2B1P1/R2QK2R b KQ - 0 15`. `vanguard-v2` played the central break `d6d5` (`+16 cp`, `0.505` WDL) instead of `c5c4` (`+31 cp`, `0.513` WDL), conceding `15 cp` / `0.008` WDL vs `vanguard`; clocked `sf-2600` erred with `a2a4` (`-90 cp`, `-0.279` WDL) and `vanguard-v2` mated `sf-2800` in 38 plies (`1.0` vs `vanguard`'s `0.5` repetition).
  - **Practical success (`shard1:oldE0:r2273`):** FEN `1r6/2R3bk/7p/3Pp1pP/P3Pp2/3Q1N2/q5P1/1n3K2 b - - 0 34`. `vanguard-v2` played `a2a4` vs `vanguard`'s `a2a1`; clocked `sf-2800` erred with `f1g1` (`-113 cp`) and `vanguard-v2` won in 58 plies (`1.0` vs `0.5` repetition).
  - **Opponent refutation (`ab_vanguard-v2_vs_base.pgn:g68:p30`):** FEN `r1b3k1/2p1r1bp/3p2p1/pNpPpp2/2P1P2q/5B1P/PPQ2PP1/3RR1K1 w - - 0 20`. `vanguard-v2` played `e4f5` (`-261 cp`, `0.000` WDL) vs `vanguard`'s `a2a4` (`-71 cp`, `0.407` WDL); `sf-2800` cleanly recaptured `g6f5` (`-4 cp` loss) and mated (`0.0` vs `0.5`).
  - **Opponent refutation (`ab_vanguard-v2_vs_base.pgn:g16:p30`):** FEN `r6k/1pq1br2/p1np2Q1/3bpB2/8/P4N2/1PP2PPP/R3R1K1 w - - 1 21`. `vanguard-v2` sacrificed with `e1e4` (`+3 cp`, `0.501` WDL) vs `vanguard`'s winning `c2c4` (`+193 cp`, `0.998` WDL); `sf-2800` immediately took `d5e4` and held (`0.5` vs `1.0`).
  - **Missed exploit (`sf2800_vanguard-v2.pgn:g34:p30`):** FEN `r4nk1/p4ppp/1pr1pn2/8/q1PP1B2/3Q4/P1PN1PPP/R3R1K1 w - - 11 19`. `vanguard-v2`'s `f4g5` (`+95 cp` vs `d3b3`'s `+164 cp`) lured clocked `sf-2800` into `f8g6` (`154 cp`, `0.365` WDL blunder!), but White only drew in 180 plies (`0.5`). Similarly in `sf2800_vanguard-v2.pgn:g78:p20` (`e4e5`), `sf-2800` blundered `f6e4` (`88 cp`, `0.151` WDL) yet `vanguard-v2` allowed a 3-fold repetition (`0.5`).

---

## 4. Limitations & Hetzner Spend Ledger

- **Remaining Strength Gaps:** `vanguard-v2` still loses heavily against `Stockfish UCI_Elo=3000` (`15.0%`, `-301.3 Elo`). Closing that gap in a pure rule-based engine requires richer piece/pawn static-eval terms (without losing NPS as in Session 1B) plus deeper multi-threaded (`8t`) search scaling (`3.89M` vs baseline's `5.24M` NPS at 8 threads). Also, quiet SEE pruning under depth 6 caused narrow tactical misses in `master` puzzles.
- **Hetzner Cloud Spend Ledger (`.cesso/budget_ledger.jsonl`, cap = `$3.00` USD):**

| Session / Run | Server (`cx43@hel1`) | Duration (s) | Billed Hours | Estimated USD | Purpose |
|---|---|---:|---:|---:|---|
| Session 1 (`20261129-001550`) | `cesso-s1-20261129-001550` | `3288.02` | 1 | `$0.030995` | Initial 9 isolated ablations + `1k` screen |
| Session 1B (`20261129-012654`) | `cesso-s1b-20261129-012654` | `4030.34` | 2 | `$0.061989` | Refined search/eval/TM/trap + stacked eval check |
| Session 1C (`20261129-024359`) | `cesso-s1c-20261129-024359` | `3692.24` | 2 | `$0.061989` | `v3` search + multi-table `corr_v2` + `trap_v2` + `sf-3000` |
| Session 2 Attempt 1 (`035831`) | `cesso-s2-20261129-035831` | `349.40` | 1 | `$0.030995` | Docker `PYTHONPATH` failure catch & teardown |
| Session 2 Attempt 2 (`040519`) | `cesso-s2-20261129-040519` | `652.00` | 1 | `$0.030995` | Identities, Docker check (`DOCKER_DRY_OK`), full 10k rerun |
| Session 2B (`20261129-041944`) | `cesso-s2b-20261129-041944` | `2894.74` | 1 | `$0.030995` | 500-game H2H + matched `2600/2800/3000` ladder + 80-pos probe |
| **Issue #4 Total (ledger)** | **6 sessions** | **14,906.74s** | **8 hrs** | **`$0.247958`** | **0 active VMs remaining** |
| Prior PR #3 Spend | 4 sessions | — | — | `$0.080400` | Initial `v0.2.0` bringup & baseline |
| **Cumulative Cap Status** | **10 sessions** | — | — | **`$0.328358 / $3.00`** | **`$2.6716` remaining (10.9% used)** |
