# Vanguard Chrome Analysis Side Panel

## Outcome

Enable real-time game analysis in Google Chrome powered by **Vanguard (`vanguard-v2`)** rather than being limited to Stockfish. When reviewing a completed game or studying a position in Chrome, the user opens a Chrome native **Side Panel** on the right side of the browser window that watches the board in real time, displays Vanguard's evaluation and **Top 3 recommended moves**, and draws a live arrow on the board for Vanguard's **#1 best move**.

Because Vanguard is a compiled Python/Cython engine (`cesso`), the extension connects to a local `cesso` HTTP analysis bridge running on `127.0.0.1`, giving native `-O3` search speed with zero opening book.

## Scope and Explicit Exclusions

### In Scope
- **Supported pages (analysis and finished-game review only):**
  - Completed Chess.com game review pages: `https://www.chess.com/game/*` (including `/game/live/*` and `/game/daily/*` strictly once the game is finished and in review).
  - Chess.com analysis and classroom pages: `https://www.chess.com/analysis*`, `https://www.chess.com/a/*`, `https://www.chess.com/classroom*`.
  - Lichess analysis and study pages: `https://lichess.org/analysis*`, `https://lichess.org/study/*`.
- **Single engine & personality:** Vanguard only, locked to **`vanguard-v2`** (no profile switcher UI needed).
- **Local analysis bridge in `cesso`:** A local `127.0.0.1` HTTP JSON server and CLI subcommand in `cesso` serving `vanguard-v2` Top-3 analysis with CORS support for Chrome.
- **Unpacked Manifest V3 Chrome extension:** Native right-hand Side Panel (`chrome.sidePanel`) + content script that reads the board DOM in real time and renders a single arrow overlay for the #1 move.

### Explicit Exclusions
- **No active, in-progress live games (hard fair-play guardrail):** The extension must never analyze or draw moves during an active live game against an opponent (e.g., `chess.com/play/online*`, or any `/game/*` page with an ongoing game / active running clock). When an active live game is detected—or when finished status on `/game/*` cannot be established—the extension must stay paused and show a clear paused state.
- **No Catfish or neural networks:** Do not expose Catfish or import `catfish`/ML dependencies anywhere in `cesso` or the bridge server.
- **No opening books:** Every position is searched from scratch by `vanguard-v2`.
- **No desktop screen-capture / computer-vision window:** Board state is read directly from the browser DOM, not via OS screenshots.
- **No multi-arrow clutter:** Draw only the **#1 best move** arrow on the board (not arrows for #2 and #3).

## Settled Design Decisions

1. **Chrome Native Side Panel (right side):** Use Chrome's built-in Side Panel rather than an injected floating box so it sits cleanly alongside Chess.com's move list and review controls without overlapping them.
2. **Real-Time Board Observation:** Automatically detect position changes as the user steps forward/backward through moves or explores variations, cancelling stale in-flight analysis requests so results stay synchronized with the displayed board.
3. **Side Panel Contents:**
   - Visual evaluation bar + numeric score normalized to White's perspective (e.g., `+1.45`, `-0.82`, `M3` / `-M2`) and reached search depth.
   - **Top 3 distinct legal moves**, each showing rank, eval, SAN move, and a short SAN principal variation (gracefully returning fewer than 3 rows when fewer than 3 legal moves exist, or an empty list on checkmate/stalemate).
   - Toggle to show/hide the **#1 move arrow** on the board.
   - Side-to-move indicator with a manual override toggle for custom setups where turn cannot be inferred from a move list.
   - Local server connection status (with the exact launch command if the bridge is not running).
4. **Board Arrow Overlay:** Render a single bold arrow on the board for Vanguard's **#1 move**, correctly handling both White and Black board orientations (flipped boards), and clearing immediately when toggled off, paused, or on game-over.
5. **Search Prioritization (Deep Focus on #1):** Prioritize depth on the **#1 move** while still returning #2 and #3 in the Side Panel. A two-stage flow (fast initial preview followed by a deeper refinement focused on the top move, or a budget heavily weighted toward the #1 move) keeps stepping through moves responsive while giving deep `vanguard-v2` lines when pausing on a critical position.

## Repository Facts and Constraints

- **Vanguard purity (`CLAUDE.md` Hard Constraint #1):** `cesso` must remain 100% hardcoded and rule-based. Never import `catfish` or any ML/NNUE dependency from `cesso` or `pyproject.toml`.
- **Profile definition:** `vanguard-v2` is defined in `src/cesso/engine/profiles.py` (`king_hunt=160`, `imbalance_chaos=35`, `castling_disruption=150`, `complexity=100`, `space_squeeze=100`, `contempt=25`, `modern_search=1`, `correction_history=1`, `adaptive_time=1`, `trap_margin=18`, `anti_simplify=10`) and is aliased as `default`.
- **Engine search API & MultiPV performance:** `cesso.engine.search.Engine` (`src/cesso/engine/search.pyx`) exposes `search_fen(...)` with zero opening book, but does not implement native MultiPV in Cython. Local benchmarking confirmed that Vanguard screens 31 legal child moves at depth 5 in ~16 ms, making a Python-level two-stage Top-3 wrapper (deep primary root search + fast child screening + deeper runner-up searches) fast and practical without modifying Cython search internals unless needed.
- **Existing local HTTP pattern:** `src/cesso/viewer/server.py` already implements a stdlib `ThreadingHTTPServer` in `cesso`, and `src/cesso/cli.py` hosts `cesso` CLI subcommands.

## Observable Evidence of Success

- **Local bridge & API tests:**
  - `GET /api/health` returns `200 OK` with CORS headers and confirms `vanguard-v2` availability.
  - `POST /api/analyze` accepts a FEN and returns `200 OK` with White-perspective evaluation, depth, and up to 3 distinct legal moves with valid SAN and UCI PVs.
  - Forced mate-in-1 is ranked `#1` with White-perspective `mate_in == 1` (and `-1` for a Black-to-move mate-in-1); positions with `< 3` legal moves or game-over states return cleanly without errors; invalid FENs return `400`.
  - Existing `cesso` unit tests and `ruff check src tests` pass, with zero `catfish` imports from `cesso`.
- **Chrome extension behavior:**
  - Loading the unpacked extension in Chrome and opening a completed `https://www.chess.com/game/<id>` or `/analysis` page (or Lichess `/analysis` / `/study/*`) displays the Side Panel on the right, updates automatically as moves are navigated, shows `vanguard-v2`'s eval and Top 3 moves, and renders the #1 move arrow accurately on both normal and flipped boards.
  - Opening an active in-progress live game keeps the extension paused (no analysis requests, no arrows).

## Material Risks and Remaining Uncertainties

- **DOM stability & live-game detection:** Chess.com and Lichess occasionally update board/clock DOM markup. Piece extraction, board orientation detection, turn inference, and active-clock detection on `/game/*` pages should be isolated in clean site adapters and fail safe (defaulting to paused if live-game status is ambiguous, and offering a manual turn toggle when move-list turn inference is unavailable).
- **Score consistency across MultiPV candidates:** Because runner-up moves (#2 and #3) may be evaluated by pushing the candidate move and searching from the opponent's perspective, implementations must consistently negate child scores to White's perspective and adjust mate distances by `+1` ply so rankings and displayed mate counts remain accurate.
