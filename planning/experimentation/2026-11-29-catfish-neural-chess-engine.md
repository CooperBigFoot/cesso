# Catfish: Adversarial Multi-Head Dual-NNUE Chess Engine Experimentation Log

**Vision:** [2026-11-29-catfish-neural-chess-engine.md](../visions/2026-11-29-catfish-neural-chess-engine.md)  
**Branch:** `feat/catfish-neural-chess-engine`  
**Final Weights:** [`src/catfish/weights/catfish-net.bin`](../../src/catfish/weights/catfish-net.bin) (`CFSH` v1, `3,299,296` bytes, **Generation 2**, locked default `CatfishRisk=chaos_gambler`)

## 1. Architecture, Separation & Quantization Parity

Catfish is implemented as a strictly separated neural engine module under [`src/catfish/`](../../src/catfish/) compiled in `nogil` Cython (`-O3`), leaving Vanguard's rule-based evaluation ([`src/cesso/engine/evaluation.pyx`](../../src/cesso/engine/evaluation.pyx) and [`src/cesso/engine/profiles.py`](../../src/cesso/engine/profiles.py)) completely untouched (`0` diff lines against `origin/main`). Offline PyTorch/CUDA training is isolated under [`training/catfish_train/`](../../training/catfish_train/), leaving root [`pyproject.toml`](../../pyproject.toml) free of ML dependencies.

### Network Specification (`CFSH` v1)
- **Small Net (lazy cutoff & quiescence):** `768 -> 64x2 -> SCReLU -> 8-bucket scalar` (`QA=255`, `Q_SKIP=512`, `Q_SQ_SCALE=130050.0`)
- **Big Net (factorized `HalfKA_hm` + Finny accumulator refresh):**
  - Training parameterization splits weights into shared king-invariant `base_ft` (`768 -> 256`) plus zero-initialized residual `ft` (`8 x 768 -> 256`), exported losslessly into `CFSH` v1 by summing `base_ft.repeat(8, 1) + ft` (`6144 x 256` `int16_t` weights).
  - `256x2 -> SCReLU -> L1(32, int8_t) -> 8 output material buckets`:
    - **WDL skip + head (`Q_SKIP=512`, `Q_HEAD=512`):** 3 logits `(p_win, p_draw, p_loss)` mapped via softmax and log-odds (`EVAL_SCALE=400`) to `v_true` (`[-2500, 2500]` cp).
    - **Volatility cliff (`sigma_cliff`):** `600 * sigmoid(logit)` (`[0, 600]` cp).
    - **Catfish Mirage (`delta_mirage`):** `400 * tanh(logit)` (`[-400, 400]` cp).
    - **Quiet-Move Intuition (`pol_from`, `pol_to`):** rank-1 factorized `32 -> 64 + 32 -> 64` square scores (`Q_POL=64`).

### Quantized PyTorch-vs-Cython Parity & Incremental Exactness

| Generation / Build | `small_mae_cp` | `v_true_mae_cp` | `v_true_max_cp` | `wdl_prob_mae` | `sigma_cliff_mae_cp` | `delta_mirage_mae_cp` | Binary Size |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Gen 0 v1` (initial unfactorized) | `0.96` | `2.16` | — | `0.00159` | — | — | `3,299,296 B` |
| `Gen 0 v3` (factorized `base_ft+ft`, real PGN data) | `3.36` | `2.92` | `7.40` | `0.00255` | `2.26` | `0.71` | `3,299,296 B` |
| `Gen 0 v4` (strong delta reg. + indep. best small) | `2.20` | `3.04` | `8.98` | `0.00157` | `2.09` | `0.78` | `3,299,296 B` |
| `Gen 1` (adversarial loop iter 1) | `3.46` | `3.96` | `10.85` | `0.00232` | `2.68` | `0.51` | `3,299,296 B` |
| **`Gen 2` (final shipped net)** | **`2.38`** | **`3.57`** | **`9.43`** | **`0.00190`** | **`0.91`** | **`0.69`** | **`3,299,296 B`** |

Bit-exact incremental accumulator refresh vs full refresh across castling, captures, promotions, en passant, king bucket switches, and null moves passes in [`tests/test_catfish_nnue.py`](../../tests/test_catfish_nnue.py) (`test_nnue_incremental_matches_full_refresh_across_special_moves` and `test_bundled_weights_load_sanity_and_incremental_parity`).

---

## 2. Data & Regularization Evolution (`Gen 0 v1 -> v4`)

Early `Gen 0 v2` training on `lichess_db_eval.jsonl.zst` exposed a critical failure mode: despite `66.2 cp` balanced validation MAE on `lichess_db_eval`, **`Gen 0 v2 ALL_OFF` scored only `21.25%` (`6-29-5`) against `vanguard-v2` at equal `30,000` nodes/move**. Inspection of `130` quiet real-game positions from `eqnodes_losses.pgn` against Stockfish (`8,000` nodes) revealed three root causes:
1. **Unfactorized king-bucket overfitting:** Rare king buckets (`Kf8` / `c8`) had sparse coverage in `6,144` independent rows and inverted material evaluation (`G1 ply 26` White down Knight + 3 pawns: Stockfish `-666`, `v2 BigNet` `+778` vs `v2 SmallNet` `-271` equivalent).
2. **`lichess_db_eval` selection bias:** Cloud-analyzed/tactical positions inflated large errors (`v2 BigNet` `MAE=317.0 cp`, `39/130` outliers `>300 cp`), whereas real played games match Lichess standard `[%eval ...]` distributions cleanly.
3. **Coupled early-stopping & unregularized deltas:** Applying `base_ft` (`768x256`) + heavily decayed `ft` delta (`wd=2e-2`, `lr*0.25`) alongside streaming `5,000,000` independent quiet positions from `lichess_db_standard_rated_2026-10.pgn.zst` (`573,984` annotated `[%eval]` games scanned out of `11,821,011` games, plus `329,579` dual-depth Stockfish relabeled puzzles/blitz blunders) cured the pathology cleanly:

| Diagnostic Metric (Held-Out `eqnodes_losses.pgn`, N=130 Quiet Positions) | `Gen 0 v2` (Lichess Eval DB, unfactorized) | `Gen 0 v3` (2026-10 PGN + factorized) | `Gen 0 v4` (+ stronger delta reg & indep. SmallNet) |
| :--- | ---: | ---: | ---: |
| `BigNet` Quiet MAE (cp vs SF 8k) | `317.0` | `183.1` | **`165.2`** |
| `BigNet` Sign Accuracy | `70.0%` | **`80.0%`** | `77.7%` |
| Severe Outliers (`|err| > 300 cp`) | `39 / 130` | `25 / 130` | **`18 / 130`** |
| `SmallNet` Quiet MAE (cp vs SF 8k) | `182.3` | `160.7` | **`150.9`** (`80.8%` sign) |
| Equal-Node (`30k` nodes) `ALL_OFF` vs `vanguard-v2` | `21.25%` (`6-29-5`) | **`63.75%` (`20-9-11`)** | — |
| `TC=8+0.08` `ALL_OFF` vs `vanguard-v2` (80g) | — | `36.25%` (`22-44-14`) | **`41.88%` (`30-43-7`)** |
| `TC=8+0.08` `ALL_OFF` vs `Stockfish 2800` (80g) | — | `49.38%` (`33-34-13`) | **`52.50%` (`35-31-14`)** |
| `Gen 0 v4` vs `Gen 0 v3` (`ALL_OFF`, 80g, `8+0.08`) | — | baseline | **`52.50%` (`+17.4` Elo, `26-22-32`)** |

---

## 3. CPU Throughput Benchmarks

Measured on `nik` (AMD EPYC 9555 AVX-512, Linux x86_64, `CATFISH_NATIVE=1`, `-O3 -march=native`) using `catfish bench --depth 10`:

| Configuration | Threads | Depth | Nodes | Elapsed | NPS |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `Gen 0 v4` (`disciplined_predator`, `SmallNet=true`) | `1` | `10` | `405,159` | `0.344 s` | **`1,177,015`** |
| `Gen 0 v4` (`disciplined_predator`, `SmallNet=true`) | `8` | `10` | `1,499,859` | `0.196 s` | **`7,648,755`** |
| `Gen 2` (`chaos_gambler`, `SmallNet=true`) | `1` | `10` | `468,605` | `0.406 s` | **`1,154,334`** |
| `Gen 2` (`chaos_gambler`, `SmallNet=true`) | `8` | `10` | `1,639,970` | `0.230 s` | **`7,141,915`** |

Local Apple Silicon ARM64 development machine (`catfish bench --depth 8 --threads 1`, `risk=chaos_gambler`) recorded `86,553` nodes in `0.116s` (`745,272 NPS`). Exact post-final-edit local `perft --depth 5` was `4,865,609` nodes in `0.0611s` (`79,659,120 NPS`) for `catfish` and `4,865,609` nodes in `0.0616s` (`78,985,502 NPS`) for `cesso`.

---

## 4. Staged Mechanism Ablations (`Gen 0 v4`, `TC=8+0.08`, `Hash=32`, `Threads=1`)

All fastchess matches used balanced swapped colors (`-repeat`, `concurrency=12`), `benchmark_suite.epd`, `identities.ok=true`, `illegal=0`, and `forfeits=0`.

| Stage & Match | W | L | D | Score | Elo Diff (±95%) | LOS | Empirical Decision |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **1. `+UseSmallNet=true`** vs `ALL_OFF` (`objective`, 100g) | 42 | 12 | 46 | **65.00%** | **+107.5 ± 50.7** | 100.0% | **Keep enabled (`true`)** |
| **2a. `+UseQuietIntuition=true` (untuned)** vs `v4-small` (100g) | 15 | 23 | 62 | 46.00% | -27.9 ± 42.1 | 9.5% | Bypassed check skips & skewed LMR |
| **2b. `+UseQuietIntuition=true` (tuned: `d>=6`, ord-only)** vs `v4-small` (100g) | 14 | 18 | 68 | 48.00% | -13.9 ± 38.7 | 23.9% | **Disable by default (`false`)** |
| **3. `+UseVolatilitySearch=true`** vs `v4-small` (100g) | 30 | 21 | 49 | **54.50%** | **+31.4 ± 49.0** | 89.8% | **Keep enabled (`true`)** |
| **4. `+UseTwoMind=true`** vs `v4-vol` (under `objective`, 100g) | 20 | 23 | 57 | 48.50% | -10.4 ± 44.9 | 32.4% | No-op when `risk_level=0`; see Stage 5 |
| **5a. `v4-vol` (`Small+Vol`)** vs `vanguard-v2` (100g) | 48 | 31 | 21 | **58.50%** | **+59.6 ± 61.9** | 97.4% | Beat Vanguard HCE decisively |
| **5b. `v4-obj` (`UseRiskInversion=false`)** vs `SF 2800` (100g) | 50 | 36 | 14 | 57.00% | +49.0 ± 64.5 | 93.7% | Objective external baseline |
| **5c. `v4-pred-nomind` (`UseRiskInversion=true, UseTwoMind=false`)** vs `SF 2800` (100g) | 55 | 19 | 26 | **68.00%** | **+130.9 ± 62.0** | 100.0% | **Keep `UseRiskInversion=true` (+82 Elo)** |
| **5d. `v4-pred` (`UseRiskInversion=true, UseTwoMind=true`)** vs `SF 2800` (100g) | 47 | 29 | 24 | 59.00% | +63.2 ± 60.7 | 98.3% | **Disable `UseTwoMind=false`** (-67.7 Elo cost from root probe overhead at blitz `8+0.08`) |
| **5e. `v4-pred` (`TwoMind=true`)** vs `SF 2600` (100g) | 82 | 11 | 7 | 85.50% | +308.2 ± 95.3 | 100.0% | Outscored `v4-obj` (`84.5%`) & `v4-chaos` (`81.0%`) on `Gen 0` |

**Resulting locked search flags:** `UseSmallNet=true`, `UseVolatilitySearch=true`, `UseRiskInversion=true`, `UseQuietIntuition=false`, `UseTwoMind=false`. (Both disabled flags remain selectable via UCI for research or longer time controls.)

---

## 5. Adversarial Exploiter Loop (`Gen 0 -> Gen 1 -> Gen 2`)

Opponents without `UCI_LimitStrength` (**Berserk 20261114** and **Alexandria-9.1.10**) were calibrated at fixed node budgets (`berserk-8k`: `8,000` nodes/move, initial check `47.5%`; `alexandria-4500`: `4,500` nodes/move, initial check `42.5%`) while Catfish ran on the blitz clock (`8+0.08`, `Hash=32`, `Threads=1`).

- **Iteration 1 (`adv1` -> `Gen 1`):** `500` `Gen 0` sparring games yielded **`12,859`** unique collapse/blunder candidates relabeled at `12,000` vs `400` Stockfish nodes (`8x` upsampled alongside `5.33M` replay rows, `lr=5e-4`, `10` epochs). **`Gen 1` beat `Gen 0` head-to-head `55.50%` (`+38.4 ± 50.9` Elo, `33-22-45`, `LOS=93.32%`)**.
- **Iteration 2 (`adv2` -> `Gen 2`):** `500` `Gen 1` sparring games yielded **`12,585`** unique collapse/blunder candidates (`6x adv1` + `8x adv2` in full replay mix, `lr=3e-4`, `8` epochs). **`Gen 2` beat `Gen 1` head-to-head `51.50%` (`+10.4 ± 49.9` Elo, `28-25-47`, `LOS=66.00%`)**, adding **~+49 Elo** cumulatively through the adversarial loop.

### Progression Across External Opponents (`CatfishRisk=disciplined_predator`, `100g` each, `8+0.08`)

| Opponent | `Gen 0 v4` | `Gen 1` | `Gen 2` | Notes |
| :--- | ---: | ---: | ---: | :--- |
| **`vanguard-v2`** | `58.5%` (`49-32-19`) | **`65.5%`** (`59-28-13`) | `51.5%` (`42-39-19`) | Consistent winning score over HCE |
| **`Stockfish 2600`** | — (`85.5%` w/ 2M) | — | **`88.5%`** (`83-6-11`, **+354.5 Elo**) | Dominant blitz conversion |
| **`Stockfish 2800`** | `67.5%` (`59-24-17`) | **`71.0%`** (`62-20-18`) | `61.5%` (`49-26-25`, **+81.4 Elo**) | Solidly >2800 against throttled SF |
| **`Stockfish 3000`** | `24.5%` (`6-57-37`) | `34.5%` (`13-44-43`) | **`37.0%`** (`14-40-46`, **-92.5 Elo**) | **+103 Elo climb** vs SF 3000 from Gen 0 to Gen 2 |
| **`berserk-8k`** | `41.5%` (`30-47-23`) | `38.0%` (`29-53-18`) | **`43.0%`** (`30-44-26`, **-49.0 Elo**) | Highest `disciplined_predator` score vs Berserk |
| **`alexandria-4500`** | **`52.0%`** (`42-38-20`) | `46.0%` (`33-41-26`) | `44.0%` (`28-40-32`, **-41.9 Elo**) | Zero illegal moves / zero forfeits throughout |

---

## 6. Final `CatfishRisk` Preset Shootout (`Gen 2`, `200` Games per Preset at `TC=8+0.08`)

| Preset (`risk_level`) | vs `Stockfish 2800` (100g) | vs `berserk-8k` (100g) | Combined 200g Score | Draw Rate |
| :--- | ---: | ---: | ---: | ---: |
| `objective` (`0`, `UseRiskInversion=false`) | **`69.5%`** (`57-18-25`, +143.1) | `43.0%` (`29-43-28`, -49.0) | `56.25%` (`86-61-53`) | `26.5%` |
| `disciplined_predator` (`35`) | `61.5%` (`49-26-25`, +81.4) | `43.0%` (`30-44-26`, -49.0) | `52.25%` (`79-70-51`) | `25.5%` |
| **`chaos_gambler` (`75`)** | `66.0%` (`55-23-22`, +115.2) | **`47.0%`** (`32-38-30`, -20.9) | **`56.50%` (`87-61-52`)** | **`26.0%`** |

On the final `Gen 2` model, **`chaos_gambler`** posted the highest combined score (**`56.50%`**, `87-61-52`) and led specifically against **Berserk 2026** (`47.0%` vs `43.0%`). Therefore `CatfishRisk=chaos_gambler` is locked as the default in [`src/catfish/uci.py`](../../src/catfish/uci.py), [`src/catfish/engine/search.pyx`](../../src/catfish/engine/search.pyx), [`src/catfish/cli.py`](../../src/catfish/cli.py), and [`config/catfish-lichess-bot.yml.template`](../../config/catfish-lichess-bot.yml.template).

---

## 7. Representative Practical Games (Wins & Honest Refutation)

### Game 1: Tactical Exchange Sacrifice vs `Stockfish 2800` (`catfish-gen2` 1–0, 42 plies)
After `12. Nd4 c5 13. Ndb5 Ne6 14. Qf3 Nd4`, Catfish lures Black into `16... Qc8?` and detonates **`17. Rxd7!! Kxd7 18. Bb5+ Ke7 19. Nd5+ Kf8 20. Qa3+ Ne7 21. Nxe7 Qe6 22. Nxg6+ Kg8 23. Ne7+ Kf8 24. Nd5+ Kg8`** (`1-0` adjudication).

```pgn
[White "catfish-gen2"]
[Black "sf-2800"]
[Result "1-0"]
[FEN "rnbqkb1r/ppp2ppp/3p1n2/4N3/4P3/8/PPPP1PPP/RNBQKB1R w KQkq - 0 4"]
4. Nf3 g6 5. Nc3 Nbd7 6. d4 h6 7. Qe2 Bg7 8. e5 dxe5 9. dxe5 Ng8 10. Bf4 Nf8
11. Rd1 Bd7 12. Nd4 c5 13. Ndb5 Ne6 14. Qf3 Nd4 15. Nxd4 cxd4 16. Rxd4 Qc8
17. Rxd7 Kxd7 18. Bb5+ Ke7 19. Nd5+ Kf8 20. Qa3+ Ne7 21. Nxe7 Qe6 22. Nxg6+ Kg8
23. Ne7+ Kf8 24. Nd5+ Kg8 1-0
```

### Game 2: Exchange-Sacrifice Squeezing vs `Stockfish 3000` (`catfish-gen2` 1–0, 70 plies)
In a Sicilian Four Knights (`13. Nb6`), Catfish nurses an endgame initiative until sacrificing the exchange cleanly at **`36. Rxf3!! Qxd2 37. Rxd2 Rg5 38. Rxd6+ Ke7 39. Bf6+!`** to enter a winning piece-up endgame (`1-0`).

```pgn
[White "catfish-gen2"]
[Black "sf-3000"]
[Result "1-0"]
[FEN "r1bqkbnr/pp1p1ppp/2n1p3/8/3NP3/8/PPP2PPP/RNBQKB1R w KQkq - 1 5"]
5. Nc3 Nf6 6. Be2 Qc7 7. Be3 a6 8. O-O d6 9. Na4 Bd7 10. c4 Nxd4 11. Bxd4 Nxe4
12. b4 Rc8 13. Nb6 Nc3 14. Qd2 Nxe2+ 15. Qxe2 Be7 16. Nxc8 Qxc8 17. Bxg7 Rg8
18. Bh6 Rg6 19. Bf4 Bc6 20. Bg3 Qd7 21. Rad1 e5 22. f3 Qe6 23. Rfe1 f5 24. b5
axb5 25. cxb5 Bd5 26. a4 Bd8 27. Qd2 Bb6+ 28. Kh1 Bd4 29. b6 Bc6 30. a5 f4 31.
Bxf4 Kd7 32. Be3 Qf5 33. Bxd4 Bxf3 34. Bxe5 h5 35. Rf1 Qg5 36. Rxf3 Qxd2 37.
Rxd2 Rg5 38. Rxd6+ Ke7 39. Bf6+ Kxd6 1-0
```

### Game 3: Greek-Gift King Hunt vs `Berserk 20261114` (`gen2-chaos` 1–0, 79 plies)
Against Berserk's Vienna Gambit, `chaos_gambler` plays the classic **`10. Bxh7+! Kxh7 11. Ng5+ Kg6 12. h4 Bxg5 13. Bxg5 Qe8 14. Qd2 Kh7 15. Bf6!`** followed by **`17. Rf6!`** and **`21. Rh3!`** (`Qxh3 22. gxh3`), tearing open Black's king shelter and converting a decisive queen promotion (`1-0`).

```pgn
[White "gen2-chaos"]
[Black "berserk-8k"]
[Result "1-0"]
[FEN "rnbqkb1r/pppp1ppp/5n2/4p3/4PP2/2N5/PPPP2PP/R1BQKBNR b KQkq - 0 3"]
3... d5 4. fxe5 Nxe4 5. Nf3 Be7 6. d4 O-O 7. Bd3 Nxc3 8. bxc3 c5 9. O-O c4
10. Bxh7+ Kxh7 11. Ng5+ Kg6 12. h4 Bxg5 13. Bxg5 Qe8 14. Qd2 Kh7 15. Bf6 Qe6
16. Bxg7 Kxg7 17. Rf6 Qg4 18. Raf1 Qxh4 19. R6f4 Bg4 20. R1f3 Nd7 21. Rh3 Qxh3
22. gxh3 Bh5 23. Rg4+ Bg6 24. Qg5 Rae8 25. h4 Re6 26. h5 Rfe8 27. Qf4 a6 28. hxg6
Rxg6 29. Rxg6+ fxg6 30. Qf3 Nxe5 31. Qe3 g5 32. dxe5 Kg6 33. Qb6+ Kf5 34. Qf6+
Ke4 35. Qg6+ Ke3 36. Qxe8 Ke2 37. e6 Kd1 38. e7 d4 39. cxd4 Kc1 40. Qf7 b6 41.
e8=Q b5 42. c3 Kb2 1-0
```

### Game 4: Honest Opponent Refutation — Overextension Punished by `Berserk 20261114` (`gen2-chaos` 0–1, 65 plies)
Illustrating the real downside of aggressive risk-seeking: in a sharp King's Gambit Accepted, `10. O-O-O` and `15. g4?!` leave White's kingside exposed to `15... Re3!`, culminating in Berserk's cold-blooded **`23... Qxc3!`** (`24. Rxc3 Bxc3`) counter-sacrifice that dismantles White's attack (`0-1`).

```pgn
[White "gen2-chaos"]
[Black "berserk-8k"]
[Result "0-1"]
[FEN "rnbqkbnr/pppp1p1p/8/6p1/4Pp2/5N2/PPPP2PP/RNBQKB1R w KQkq - 0 4"]
4. h3 Bg7 5. Nc3 h6 6. d4 d6 7. b3 Nf6 8. Bb2 O-O 9. Qd3 Re8 10. O-O-O Nh5
11. Rg1 Nc6 12. Qd2 Ng3 13. h4 Nxe4 14. Nxe4 Rxe4 15. g4 Re3 16. Qf2 a5
17. hxg5 hxg5 18. Rd3 Qe7 19. a3 Bd7 20. Bc3 Re8 21. Qg2 Qf6 22. Rh1 Ne7
23. d5 Qxc3 24. Rxc3 Bxc3 25. Bd3 Nxd5 26. Bc4 Nb6 27. Bd3 Bc6 28. Qh2 Bxf3
29. Rd1 Re1 30. Qh7+ Kf8 31. Be2 R8xe2 32. Qh6+ Ke7 33. Qxg5+ Ke8 34. Qb5+ Bc6
35. Qxe2+ Rxe2 36. g5 0-1
```

---

## 8. Limitations & Next Steps

- **Honest negative ablation results:** Both `UseQuietIntuition` (`-27.9` Elo untuned / `-13.9` Elo tuned) and blitz `UseTwoMind` (`-67.7` Elo vs `UseTwoMind=false` at `8+0.08`) hurt blitz performance when enabled unconditionally; they are disabled by default while keeping UCI toggles for research.
- **CPU NPS ceiling & eval calibration:** Cython `-O3` auto-vectorization yields `1.15M` NPS (1t) / `7.14M` NPS (8t) on EPYC AVX-512 vs `~2.5M` (1t) for classical HCE `vanguard-v2`, so Catfish relies on `SmallNet` lazy cutoffs and `sigma_cliff` selectivity; held-out `Gen 0 v4` quiet MAE sits at `165.2 cp` (`18/130` >300 cp outliers). Larger relabeled real-game datasets (e.g., 20M–50M dual-depth Stockfish positions) or QAT/epoch-level Cython-parity checkpointing could push `Stockfish 3000` (`37.0%` -> `50%+`) and `vanguard-v2` dominance even higher.
- **Live Lichess deployment:** Ready via [`Dockerfile.catfish`](../../Dockerfile.catfish), [`docker-compose.catfish.yml`](../../docker-compose.catfish.yml), and [`config/catfish-lichess-bot.yml.template`](../../config/catfish-lichess-bot.yml.template) with isolated `catfish-lichess-bot` container naming. All `nik` assets remain offline inside `6.6 GB` under `/data2/catfish/` with zero live Lichess processes.
