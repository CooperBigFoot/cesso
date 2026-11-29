import threading
import time

import chess


def test_mate_in_one_two_three() -> None:
    from cesso.engine.search import Engine

    for prof in ("classic", "vanguard-v2"):
        eng = Engine(hash_mb=16, threads=1, profile=prof)

        # Mate in 1: Qa8# or Qg7#
        r1 = eng.search_fen("7k/8/6K1/8/8/8/8/Q7 w - - 0 1", depth=4)
        assert r1["bestmove"] in {"a1a8", "a1g7"}
        assert r1["mate_in"] == 1

        # Mate in 2: 1. Qb8+ Be8 2. Qxe8# or 1. Re8+
        r2 = eng.search_fen("6k1/3b1ppp/8/8/8/8/1Q3PPP/4R1K1 w - - 0 1", depth=6)
        assert r2["bestmove"] in {"b2b8", "e1e8"}
        assert r2["mate_in"] == 2

        # Mate in 4: 1. Rxd8! Nf6 2. Rxf8+ Ng8 3. Rxg8+ Kxg8 4. Qe8#
        r3 = eng.search_fen("3rnr1k/6p1/6P1/8/8/5P2/4Q1PP/3RR1K1 w - - 0 1", depth=10)
        assert r3["bestmove"] == "d1d8"
        assert r3["mate_in"] == 4


def test_tactical_gain_and_quiescence_sanity() -> None:
    from cesso.engine.search import Engine

    eng = Engine(hash_mb=16, threads=1, profile="classic")

    # Free hanging queen on e5 -> leaves White up a full rook (K+R vs K ~ +500 cp)
    r1 = eng.search_fen("4k3/8/8/4q3/8/8/4R3/4K3 w - - 0 1", depth=4)
    assert r1["bestmove"] == "e2e5"
    assert r1["score_cp"] > 450

    # Quiescence sanity: Black pawn on d5 is defended by e6 pawn; White Qa2 must NOT take Qxd5
    r2 = eng.search_fen("rnbqkbnr/ppp2ppp/4p3/3p4/4P3/8/QPPP1PPP/RNB1KBNR w KQkq - 0 3", depth=4)
    assert r2["bestmove"] != "a2d5"


def test_single_legal_move_and_stop_limits() -> None:
    from cesso.engine.search import Engine

    eng = Engine(hash_mb=16, threads=1, profile="classic")

    r_single = eng.search_fen("7k/6p1/5K2/8/8/8/8/7R b - - 0 1", movetime_ms=200)
    assert r_single["bestmove"] == "h8g8"

    # Node limit respected
    r_nodes = eng.search_fen(chess.STARTING_FEN, nodes=500)
    assert r_nodes["bestmove"] in {m.uci() for m in chess.Board().legal_moves}
    assert r_nodes["nodes"] <= 2500

    # External stop flag aborts infinite search rapidly
    stop_event = threading.Event()
    result_box = {}

    def run_inf() -> None:
        result_box["res"] = eng.search_fen(chess.STARTING_FEN, movetime_ms=10_000, stop_event=stop_event)

    t0 = time.monotonic()
    th = threading.Thread(target=run_inf)
    th.start()
    time.sleep(0.08)
    eng.request_stop()
    stop_event.set()
    th.join(timeout=1.0)
    dt = time.monotonic() - t0
    assert not th.is_alive()
    assert dt < 0.6
    assert result_box["res"]["bestmove"] in {m.uci() for m in chess.Board().legal_moves}


def test_multithreaded_lazy_smp_search() -> None:
    from cesso.engine.search import Engine

    eng = Engine(hash_mb=16, threads=2)
    res = eng.search_fen(
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        movetime_ms=150,
    )
    board = chess.Board("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1")
    assert res["bestmove"] in {m.uci() for m in board.legal_moves}
    assert res["nodes"] > 0


def test_fifty_move_rule_does_not_extend_pv_when_in_check() -> None:
    from cesso.engine.search import Engine

    eng = Engine(hash_mb=16, threads=1, profile="classic")
    fen = "6k1/5p2/5K2/8/8/8/6RP/q6K w - - 99 80"
    res = eng.search_fen(fen, depth=6)
    assert res["bestmove"] == "g2g1"
    assert len(res["pv"]) <= 1
    assert res["score_cp"] == 0


def test_vanguard_v2_tactics_node_efficiency_and_baseline_preservation() -> None:
    from cesso.engine.search import Engine

    from cesso.cli import BENCH_FENS

    # Pinned vanguard profile preserves exact baseline depth-9 node count
    eng_base = Engine(hash_mb=32, threads=1, profile="vanguard")
    base_tot = 0
    for fen in BENCH_FENS:
        eng_base.clear_hash()
        base_tot += eng_base.search_fen(fen, depth=9)["nodes"]
    assert base_tot == 181_410

    # vanguard-v2 stays substantially more node-efficient across BENCH_FENS
    eng_v2 = Engine(hash_mb=32, threads=1, profile="vanguard-v2")
    v2_tot = 0
    for fen in BENCH_FENS:
        eng_v2.clear_hash()
        v2_tot += eng_v2.search_fen(fen, depth=9)["nodes"]
    assert v2_tot < base_tot
    assert v2_tot <= 195_000

    # ClX40 & SJzrp: 100k baseline vanguard misses solved cleanly by vanguard-v2
    for fen, exp in [
        ("3r2k1/5p2/3p1Ppp/pBn1p3/Pp4Q1/1q1P3P/5PP1/5RK1 w - - 0 34", "b5c4"),
        ("8/8/1p2p2p/p5p1/P1P2pP1/1PK2P2/k6P/8 w - - 7 43", "b3b4"),
    ]:
        eng_v2.clear_hash()
        assert eng_v2.search_fen(fen, nodes=100_000)["bestmove"] == exp


def test_adaptive_time_and_practical_trap_safeguards() -> None:
    from cesso.engine.search import Engine

    eng = Engine(hash_mb=16, threads=1, profile="vanguard-v2")
    eng.set_startpos()
    soft_open, _ = eng._compute_time_limits(0, 180_000, 180_000, 2000, 2000, 0)
    # Endgame with fewer pieces gets a larger per-move soft budget than move-1 opening
    eng.set_fen("4k3/pp3ppp/8/8/8/8/PP3PPP/4R1K1 w - - 0 30")
    soft_end, _ = eng._compute_time_limits(0, 180_000, 180_000, 2000, 2000, 0)
    assert soft_open < soft_end

    # Free queen in endgame must always be captured and never diverted by practical selector
    r_free = eng.search_fen("4k3/8/8/4q3/8/8/4R3/4K3 w - - 0 1", depth=6)
    assert r_free["bestmove"] == "e2e5"
    assert r_free["score_cp"] > 450

    # Last emitted info pv[0] must always match final bestmove even if trap selection switches moves
    infos = []
    r_mid = eng.search_fen(
        "r2q1rk1/ppp2ppp/2n1bn2/2bpp3/4P3/2PP1N2/PPB2PPP/RNBQR1K1 w - - 0 8",
        depth=8,
        info_cb=infos.append,
    )
    assert r_mid["pv"][0] == r_mid["bestmove"]
    if infos:
        assert infos[-1]["pv"][0] == r_mid["bestmove"]
