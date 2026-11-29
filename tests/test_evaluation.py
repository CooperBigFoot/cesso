import chess
import pytest

from cesso.engine.profiles import PROFILES

SYMMETRY_FENS = [
    chess.STARTING_FEN,
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "r2q1rk1/pp2ppbp/2np1np1/8/3NP3/2N1BP2/PPPQ2PP/2KR1B1R w - - 2 10",
    "2r2rk1/1p1qbppp/p2p1n2/3Pp3/4P3/1NN1BP2/PPPQ2PP/2KR3R w - - 0 14",
    "4k3/2P5/8/8/8/8/5p2/4K3 w - - 0 1",
    "r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/3P1N2/PPP2PPP/RNBQK2R w KQkq - 4 4",
]


@pytest.mark.parametrize("profile", sorted(PROFILES))
@pytest.mark.parametrize("fen", SYMMETRY_FENS)
def test_eval_color_flip_symmetry(profile: str, fen: str) -> None:
    from cesso.engine.evaluation import eval_fen

    mirrored = chess.Board(fen).mirror().fen()
    s1 = eval_fen(fen, profile=profile)
    s2 = eval_fen(mirrored, profile=profile)
    assert s1 == s2, f"Asymmetric eval for profile={profile} on {fen}: {s1} != {s2}"


def test_eval_material_and_positional_sanity() -> None:
    from cesso.engine.evaluation import eval_fen

    # Extra rook beats equal
    assert eval_fen("4k3/8/8/8/8/8/8/R3K3 w - - 0 1") > 400
    # Extra pawn beats equal
    assert eval_fen("4k3/8/8/8/8/8/4P3/4K3 w - - 0 1") > 60
    # Advanced passed pawn beats backward blocked pawn
    passed_adv = eval_fen("6k1/8/4P3/8/8/8/6K1/8 w - - 0 1")
    blocked_back = eval_fen("6k1/4p3/4P3/8/8/8/6K1/8 w - - 0 1")
    assert passed_adv > blocked_back + 40

    # Sheltered castled king vs exposed uncastled king with queens + rooks
    sheltered = eval_fen("r2q1rk1/ppp2ppp/2n2n2/3p4/3P4/2N2N2/PPP2PPP/R2Q1RK1 w - - 0 10")
    exposed = eval_fen("r2q1rk1/ppp2ppp/2n2n2/3p4/3P4/2N2N2/PPP2PPP/R2QK2R w KQ - 0 10")
    assert sheltered > exposed


def test_unorthodox_profiles_differentiate_and_respect_material() -> None:
    from cesso.engine.evaluation import eval_fen

    # Opposite-side castling attack (White castle queenside, Black castle kingside, g4/h4 storm)
    opp_castle = "r1bq1rk1/ppp2ppp/2np1n2/2b1p3/4P1P1/2NPBP1P/PPPQ4/2KR1BNR w - - 0 9"
    s_classic = eval_fen(opp_castle, profile="classic")
    s_storm = eval_fen(opp_castle, profile="storm")
    s_sharp = eval_fen(opp_castle, profile="sharp")
    s_v2 = eval_fen(opp_castle, profile="vanguard-v2")
    assert s_storm != s_classic
    assert s_sharp != s_classic
    assert s_v2 == eval_fen(opp_castle, profile="vanguard")

    # Down a full queen or rook must still evaluate overwhelmingly negative in all official profiles
    down_queen = "rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR b KQkq - 0 1"
    down_rook = "4k3/8/8/8/8/8/8/r3K3 w - - 0 1"
    for prof in ("classic", "sharp", "asymmetric", "storm", "vanguard", "vanguard-v2", "default"):
        assert eval_fen(down_queen, profile=prof) < -700
        assert eval_fen(down_rook, profile=prof) < -400
