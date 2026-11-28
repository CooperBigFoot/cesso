# Vanguard v2 against NNUE opponents

Build the next generation of Cesso as `vanguard-v2`, a purely rule-based chess engine with an unorthodox playing style that creates difficult decisions for NNUE opponents under a real clock. Cesso may give up some objective advantage for practical chances. The test is whether the opponent goes wrong often enough, and whether Cesso converts those errors into better results. A quiet move with a hard-to-find defense can serve this goal as well as a sacrifice.

This vision guides [issue #4](https://github.com/CooperBigFoot/cesso/issues/4). Publishing it leaves the issue open. Delivery of the evidence-led engine iteration and its benchmark report completes the issue.

## Start with the evidence

The implementing agent owns the full 10,000-puzzle run, investigation, engine experiments and VM matches. Start with `.cesso/puzzles/` in the collection checkout or `/root/puzzles-issue4/` on the Hetzner VM `cesso-lichess-20261128-213634` (context `pourpoint`). In either location, `vanguard-evidence.zip` contains the original 3,000-puzzle baseline, paired higher-budget trials, and two live ArasanX games with clocks and search logs.

The baseline collection began on that VM. Inspect the two containers `vanguard-evidence-0` and `vanguard-evidence-1` and the corresponding `10k/results{0,1}.jsonl` files. Let healthy workers finish. If one exited early, restart that container. Its collector resumes at the first missing puzzle ID. Read `10k/README.md` for search settings and grading. Verify both complete shards with `10k/verify.py` and preserve the evidence outside the VM before teardown. The combined archive, when available, is `vanguard-10k-evidence.zip` alongside the original. Join the shard CSVs to the result JSON by puzzle ID.

The 10,000 unique positions cover five equally sized puzzle-rating bands. Each puzzle asks two independent questions.

- **Can Vanguard play the combination?** After the historical setup move, follow the published opponent replies and inspect the first solver divergence. The moves, evaluation, depth, nodes, and predicted line can distinguish overlooking a tactic from mishandling its continuation.
- **Would Vanguard have allowed it?** Give Vanguard the untouched starting position as the player who made the historical move. Compare the move played in the game, Vanguard's choice, and the reference engine's choice. The collector records independent Stockfish scores and continuations for these moves. A different move can still lose to the same idea. Closely graded moves and positions already lost deserve deeper inspection before labeling a failure.

The reference searches are bounded. Lichess themes overlap, solver ratings describe human difficulty, and the live sample features one opponent with Vanguard playing Black. Treat the findings as hypotheses to test. In particular, the king-safety and time-management ideas in #4 originated with a single game. Decide which changes to try after comparing recurring decisions across the evidence. [Earlier experiments](../experimentation/2026-11-28-python-rule-based-lichess-engine.md)

## Turn a pattern into an engine experiment

Use the evidence to decide what to invent. Identify repeatable weak spots and opportunities to pose harder problems, attach representative positions and counterexamples, and explain the proposed mechanism. The implementing agent has latitude to explore new evaluation rules, selective search, time allocation, or how Cesso chooses between plausible moves. For example, test whether Cesso can recognize positions where several replies look safe but only one holds. Compare promising ideas in isolation before combining them. Keep evaluation hardcoded and rule-based and performance-critical engine logic in compiled Cython. The existing constraints on handwritten native sources and inline C apply. NNUE engines can serve as opponents and external evaluators.

Rerun both sides of the full 10,000-puzzle workload for the proposed v2 under the baseline settings, keeping candidate records separate and joining by puzzle ID. Compare improved and regressed decisions. Test on fresh positions as well as the cases that motivated the change. To investigate playing style, take positions where the candidate and Vanguard choose different moves. Record how an NNUE opponent replies at the match clock, what deeper analysis finds, the objective cost of Cesso's choice, and the outcome when play continues. Preserve instances where the opponent refutes the idea or Vanguard fails to exploit the reply. A disagreement between shallow and deep searches is a lead. A recurring practical benefit against clocked opponents is evidence for the style.

## Benchmark on the VM

Preserve the current Vanguard as the baseline. Run paired-opening, color-reversed matches against it and compare **both** versions against the same Stockfish binary at `UCI_LimitStrength=true` and `UCI_Elo` **2600, 2800, and 3000**. Treat these as opponent settings. Use the repository's batched Hetzner benchmark, with matched clocks, threads, hash, openings, and book/tablebase policy for each comparison. Record the configurations, sample sizes, game scores and uncertainty, plus the PGNs and decision traces needed to inspect practical play. Respect the cumulative **$3.00 Hetzner benchmark cap** and check remaining spend before provisioning.

Report which NNUE opponents had difficulty, what objective concessions the candidate made, how often it converted the resulting chances, and how it fared against Vanguard. Use that evidence to choose which experiments become `vanguard-v2`. Inconclusive results or unsuccessful experiments are findings worth preserving. Retain Vanguard as the comparison point for the next trial.
