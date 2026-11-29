import io
import threading

import chess


def test_catfish_search_tactics_and_legality() -> None:
    from catfish.engine.nnue import NnueNetwork
    from catfish.engine.search import CatfishEngine

    eng = CatfishEngine(network=NnueNetwork.empty_for_testing(), hash_mb=16, threads=1)

    # Mate in 1: White Qe8# (Ng6 covers f8/h8)
    res1 = eng.search_fen("6k1/5ppp/6N1/8/8/8/4Q3/6K1 w - - 0 1", depth=4)
    assert res1["bestmove"] == "e2e8"
    assert res1["mate_in"] == 1

    # Mate in 2: 1. Qc7+ Ka8 2. Qb7# (or Qa7#)
    res2 = eng.search_fen("k7/8/1K6/8/8/8/8/2Q5 w - - 0 1", depth=5)
    assert res2["mate_in"] is not None and res2["mate_in"] >= 1
    board = chess.Board("k7/8/1K6/8/8/8/8/2Q5 w - - 0 1")
    assert chess.Move.from_uci(res2["bestmove"]) in board.legal_moves

    # Checkmate / stalemate -> bestmove 0000
    res_mate = eng.search_fen("7k/6Q1/6K1/8/8/8/8/8 b - - 0 1", depth=4)
    assert res_mate["bestmove"] == "0000"

    # Single legal move under timed clock returns legal move immediately
    forced_fen = "7k/8/8/8/8/8/6q1/7K w - - 0 1"
    res_forced = eng.search_fen(forced_fen, wtime_ms=5000, btime_ms=5000)
    assert res_forced["bestmove"] == "h1g2"

    # No a1a1 or 0000 leaks in PV
    res_pv = eng.search_fen("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", depth=4)
    assert res_pv["bestmove"] != "0000"
    assert "a1a1" not in res_pv["pv"]
    assert "0000" not in res_pv["pv"]


def test_catfish_risk_inversion_and_caps() -> None:
    from catfish.engine.search import shape_practical_eval

    # Equal middlegame: positive cliff + positive mirage gives bounded positive bonus
    adj_eq_high = shape_practical_eval(
        v_true=0, p_draw=0.15, sigma_cliff=400, delta_mirage=120,
        phase=20, root_sign=1, risk_level=35, enabled=True,
    )
    adj_eq_low = shape_practical_eval(
        v_true=0, p_draw=0.80, sigma_cliff=20, delta_mirage=0,
        phase=20, root_sign=1, risk_level=35, enabled=True,
    )
    assert adj_eq_high > adj_eq_low
    assert abs(adj_eq_high) <= 14  # strictly capped at round(35 * 0.40) = 14

    # Clearly winning middlegame: sign on sigma_cliff inverts so LOWER volatility scores better
    win_calm = shape_practical_eval(
        v_true=300, p_draw=0.05, sigma_cliff=20, delta_mirage=0,
        phase=20, root_sign=1, risk_level=50, enabled=True,
    )
    win_volatile = shape_practical_eval(
        v_true=300, p_draw=0.05, sigma_cliff=400, delta_mirage=0,
        phase=20, root_sign=1, risk_level=50, enabled=True,
    )
    assert win_calm > win_volatile

    # Objective mode or endgame disables risk shaping
    assert shape_practical_eval(0, 0.2, 400, 120, 20, 1, 0, True) == 0
    assert shape_practical_eval(0, 0.2, 400, 120, 6, 1, 75, True) == 0
    assert shape_practical_eval(0, 0.2, 400, 120, 20, 1, 75, False) == 0


def test_catfish_lazy_smp_and_ablation_flags() -> None:
    from catfish.engine.nnue import NnueNetwork
    from catfish.engine.search import CatfishEngine

    eng = CatfishEngine(network=NnueNetwork.empty_for_testing(), hash_mb=16, threads=2)
    eng.set_ablation_flags(
        use_small_net=True,
        use_volatility_search=True,
        use_risk_inversion=True,
        use_quiet_intuition=True,
        use_two_mind=True,
    )
    eng.set_risk("chaos_gambler")
    res = eng.search_fen(chess.STARTING_FEN, depth=5)
    b = chess.Board()
    assert chess.Move.from_uci(res["bestmove"]) in b.legal_moves
    assert res["nodes"] > 0


def test_catfish_uci_options_and_ponder_stop(tmp_path) -> None:
    import random
    import struct

    from catfish.engine.nnue import NnueNetwork

    from catfish.uci import CatfishUciServer

    rng = random.Random(3)
    wpath = tmp_path / "catfish-net.bin"
    wpath.write_bytes(
        b"".join([
            struct.pack("<4s7I", b"CFSH", 1, 64, 8, 256, 32, 8, 3),
            struct.pack(f"<{768 * 64}h", *[rng.randint(-50, 50) for _ in range(768 * 64)]),
            struct.pack("<64h", *[0] * 64),
            struct.pack(f"<{8 * 128}h", *[rng.randint(-20, 20) for _ in range(8 * 128)]),
            struct.pack("<8i", *[0] * 8),
            struct.pack(f"<{6144 * 256}h", *[rng.randint(-40, 40) for _ in range(6144 * 256)]),
            struct.pack("<256h", *[0] * 256),
            struct.pack(f"<{512 * 32}b", *[rng.randint(-30, 30) for _ in range(512 * 32)]),
            struct.pack("<32i", *[0] * 32),
            struct.pack(f"<{8 * 3 * 512}h", *[0] * (8 * 3 * 512)),
            struct.pack(f"<{8 * 5 * 32}h", *[rng.randint(-20, 20) for _ in range(8 * 5 * 32)]),
            struct.pack(f"<{8 * 5}i", *[0] * (8 * 5)),
            struct.pack(f"<{32 * 64}h", *[0] * (32 * 64)),
            struct.pack("<64i", *[0] * 64),
            struct.pack(f"<{32 * 64}h", *[0] * (32 * 64)),
            struct.pack("<64i", *[0] * 64),
        ])
    )

    out = io.StringIO()
    cmds = "\n".join([
        "uci",
        f"setoption name WeightsPath value {wpath}",
        "setoption name CatfishRisk value chaos_gambler",
        "setoption name UseSmallNet value false",
        "setoption name UseTwoMind value true",
        "setoption name Threads value 1",
        "setoption name Hash value 16",
        "isready",
        "ucinewgame",
        "position startpos moves e2e4 e7e5",
        "go depth 4",
        "quit",
    ]) + "\n"
    server = CatfishUciServer(
        stdin=io.StringIO(cmds),
        stdout=out,
        network=NnueNetwork.empty_for_testing(),
    )
    # Wait for background go thread before quit processes or let quit join cleanly
    assert server.run() == 0
    text = out.getvalue()
    assert "id name catfish" in text
    assert "option name CatfishRisk" in text
    assert "EvalProfile" not in text
    assert "readyok" in text
    assert "bestmove " in text

    # Numeric CatfishRisk parsing + preset parsing
    server2 = CatfishUciServer(stdin=io.StringIO(""), stdout=io.StringIO(), network=NnueNetwork.empty_for_testing())
    server2._handle_setoption(["setoption", "name", "CatfishRisk", "value", "65"])
    assert server2.engine.risk_level == 65
    server2._handle_setoption(["setoption", "name", "CatfishRisk", "value", "objective"])
    assert server2.engine.risk_level == 0

    # Verify ponder + ponderhit finishes without hanging
    r_pipe, w_pipe = __import__("os").pipe()
    in_stream = open(r_pipe, "r", encoding="utf-8", buffering=1)
    out2 = io.StringIO()
    srv_p = CatfishUciServer(stdin=in_stream, stdout=out2, network=NnueNetwork.empty_for_testing())
    th = threading.Thread(target=srv_p.run, daemon=True)
    th.start()
    with open(w_pipe, "w", encoding="utf-8", buffering=1) as writer:
        writer.write("isready\nposition startpos\ngo ponder wtime 5000 btime 5000\n")
        import time
        time.sleep(0.05)
        writer.write("ponderhit\n")
        time.sleep(0.08)
        writer.write("stop\nquit\n")
    th.join(timeout=5.0)
    assert not th.is_alive()
    assert "bestmove " in out2.getvalue()
