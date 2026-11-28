import chess
import pytest

TRICKY_FENS = [
    # Horizontal en passant pin (white pawn e5, black pawn d5 just double-pushed, rook a5, king h5)
    "8/8/8/R2pP2K/8/8/8/7k w - d6 0 1",
    # Diagonal en passant pin
    "8/8/5b2/3pP3/8/1K6/8/7k w - d6 0 1",
    # En passant capture resolves check
    "8/8/8/2k5/3pP3/8/8/4K3 b - e3 0 1",
    # Castling blocked by attacked square / in check / rook capture revokes right
    "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1",
    "r3k2r/8/8/8/4q3/8/8/R3K2R w KQkq - 0 1",
    "r3k2r/8/8/8/8/8/3q4/R3K2R w KQkq - 0 1",
    # Underpromotions and capture-promotions
    "n1n5/1P2k3/8/8/8/8/6p1/5N1K w - - 0 1",
    # Double check: only king moves legal
    "4k3/8/8/8/1b6/8/4R3/4K3 w - - 0 1",
]


@pytest.mark.parametrize("fen", TRICKY_FENS)
def test_legal_moves_match_python_chess(fen: str) -> None:
    from cesso.engine.position import PyPosition

    ref_board = chess.Board(fen)
    expected = {m.uci() for m in ref_board.legal_moves}

    pos = PyPosition(fen)
    actual = set(pos.legal_moves_uci())
    assert actual == expected


def test_rook_capture_revokes_castling_rights() -> None:
    from cesso.engine.position import PyPosition

    # White bishop on b7 captures rook on a8; black must lose 'q' right
    fen = "r3k2r/1B6/8/8/8/8/8/4K3 w kq - 0 1"
    pos = PyPosition(fen)
    pos.push_uci("b7a8")
    assert "q" not in pos.castling_rights_str()
    assert "k" in pos.castling_rights_str()


def test_fifty_move_rule_vs_checkmate_precedence() -> None:
    from cesso.engine.position import PyPosition

    # White Qa8# (with WK on g6) is checkmate even at halfmove 99 -> move makes halfmove 100, NOT draw!
    fen_mate = "7k/8/6K1/8/8/8/8/Q7 w - - 99 80"
    pos = PyPosition(fen_mate)
    pos.push_uci("a1a8")
    assert pos.is_checkmate() is True
    assert pos.is_draw() is False

    # Quiet move hitting halfmove 100 without mate IS a draw
    fen_draw = "7k/5K2/8/8/8/8/8/1Q6 w - - 99 80"
    pos2 = PyPosition(fen_draw)
    pos2.push_uci("b1b2")
    assert pos2.is_checkmate() is False
    assert pos2.is_draw() is True


def test_threefold_repetition_detection() -> None:
    from cesso.engine.position import PyPosition

    pos = PyPosition()
    # Repeat Nf3 Nf6 Ng1 Ng8 twice (initial position reached 3 times total)
    moves = ["g1f3", "g8f6", "f3g1", "f6g8", "g1f3", "g8f6", "f3g1", "f6g8"]
    for i, m in enumerate(moves):
        assert pos.is_draw() is False, f"should not be draw before move {i}"
        pos.push_uci(m)
    assert pos.is_draw() is True


def test_insufficient_material_detection() -> None:
    from cesso.engine.position import PyPosition

    assert PyPosition("4k3/8/8/8/8/8/8/4K3 w - - 0 1").is_insufficient_material() is True
    assert PyPosition("4k3/8/8/8/8/8/4N3/4K3 w - - 0 1").is_insufficient_material() is True
    assert PyPosition("4k3/8/8/8/8/8/4B3/4K3 w - - 0 1").is_insufficient_material() is True
    # Same-colored bishops (a1=dark, c8=dark? a1 is 0 -> rank0+file0=0 even=dark; c8 is rank7+file2=9 odd=light! Let's use a1 and b2, both dark)
    assert PyPosition("4k3/8/8/8/8/8/1b6/B3K3 w - - 0 1").is_insufficient_material() is True
    # Opposite-colored bishops (a1=dark, a2=light) -> sufficient
    assert PyPosition("4k3/8/8/8/8/8/b7/B3K3 w - - 0 1").is_insufficient_material() is False
    # Pawn on board -> sufficient
    assert PyPosition("4k3/8/8/8/8/8/4P3/4K3 w - - 0 1").is_insufficient_material() is False
