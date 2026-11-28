import pytest

# Standard chess programming wiki perft test positions and exact node counts
PERFT_CASES = [
    (
        "startpos",
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        {1: 20, 2: 400, 3: 8902, 4: 197281, 5: 4865609},
    ),
    (
        "kiwipete",
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        {1: 48, 2: 2039, 3: 97862, 4: 4085603},
    ),
    (
        "position_3",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        {1: 14, 2: 191, 3: 2812, 4: 43238, 5: 674624},
    ),
    (
        "position_4",
        "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
        {1: 6, 2: 264, 3: 9467, 4: 422333},
    ),
    (
        "position_5",
        "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
        {1: 44, 2: 1486, 3: 62379, 4: 2103487},
    ),
    (
        "position_6",
        "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
        {1: 46, 2: 2079, 3: 89890, 4: 3894594},
    ),
]


@pytest.mark.parametrize("name,fen,expected_by_depth", PERFT_CASES)
def test_perft_exact_counts(name: str, fen: str, expected_by_depth: dict[int, int]) -> None:
    from cesso.engine.position import PyPosition

    pos = PyPosition(fen)
    for depth, expected in expected_by_depth.items():
        assert pos.perft(depth) == expected, f"{name} depth {depth} mismatch"


@pytest.mark.parametrize("name,fen,expected_by_depth", PERFT_CASES)
def test_incremental_zobrist_invariants(name: str, fen: str, expected_by_depth: dict[int, int]) -> None:
    from cesso.engine.position import PyPosition

    pos = PyPosition(fen)
    depth = min(3, max(expected_by_depth))
    assert pos.verify_zobrist_perft(depth) is True, f"{name} Zobrist mismatch at depth {depth}"
