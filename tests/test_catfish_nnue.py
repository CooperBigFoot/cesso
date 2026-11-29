import math
import struct

import chess
import pytest


def _make_synthetic_weights_bytes(seed: int = 42) -> bytes:
    """Create a deterministic, non-trivial CFSH v1 binary weight blob for unit tests."""
    import random

    rng = random.Random(seed)
    header = struct.pack("<4s7I", b"CFSH", 1, 64, 8, 256, 32, 8, 3)

    def pack_i16(n: int, lo: int, hi: int) -> bytes:
        return struct.pack(f"<{n}h", *[rng.randint(lo, hi) for _ in range(n)])

    def pack_i8(n: int, lo: int, hi: int) -> bytes:
        return struct.pack(f"<{n}b", *[rng.randint(lo, hi) for _ in range(n)])

    def pack_i32(n: int, lo: int, hi: int) -> bytes:
        return struct.pack(f"<{n}i", *[rng.randint(lo, hi) for _ in range(n)])

    parts = [
        header,
        pack_i16(768 * 64, -120, 120),      # small_ft_w
        pack_i16(64, -40, 40),              # small_ft_b
        pack_i16(8 * 128, -40, 40),         # small_out_w
        pack_i32(8, -20000, 20000),         # small_out_b
        pack_i16(6144 * 256, -90, 90),      # big_ft_w
        pack_i16(256, -40, 40),             # big_ft_b
        pack_i8(512 * 32, -64, 64),         # l1_w
        pack_i32(32, -4000, 4000),          # l1_b
        pack_i16(8 * 3 * 512, -30, 30),     # wdl_skip_w
        pack_i16(8 * 5 * 32, -50, 50),      # head_w
        pack_i32(8 * 5, -2000, 2000),       # head_b
        pack_i16(32 * 64, -40, 40),         # pol_from_w
        pack_i32(64, -1000, 1000),          # pol_from_b
        pack_i16(32 * 64, -40, 40),         # pol_to_w
        pack_i32(64, -1000, 1000),          # pol_to_b
    ]
    return b"".join(parts)


def test_nnue_wire_format_validation(tmp_path) -> None:
    from catfish.engine.nnue import NnueNetwork

    blob = _make_synthetic_weights_bytes()
    wpath = tmp_path / "net.bin"
    wpath.write_bytes(blob)

    net = NnueNetwork.from_file(str(wpath))
    assert net.small_hl == 64
    assert net.big_hl == 256
    assert net.big_buckets == 8

    bad_magic = b"NOPE" + blob[4:]
    (tmp_path / "bad_magic.bin").write_bytes(bad_magic)
    with pytest.raises(ValueError, match="magic"):
        NnueNetwork.from_file(str(tmp_path / "bad_magic.bin"))

    (tmp_path / "trunc.bin").write_bytes(blob[:-10])
    with pytest.raises(ValueError, match="size"):
        NnueNetwork.from_file(str(tmp_path / "trunc.bin"))


def test_nnue_incremental_matches_full_refresh_across_special_moves(tmp_path) -> None:
    from catfish.engine.nnue import NnueNetwork

    wpath = tmp_path / "net.bin"
    wpath.write_bytes(_make_synthetic_weights_bytes(seed=7))
    net = NnueNetwork.from_file(str(wpath))

    # Exercise castling, captures, promotions, en passant, king moves across mirror/bucket boundaries, and null moves
    sequences = [
        (
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            ["e1g1", "e8c8", "d5e6", "f7e6", "f3f6", "g7f6"],
        ),
        (
            "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
            ["c4c5", "b2a1q", "d1a1", "b6c5", "g1h1", "e8c8"],
        ),
        (
            "rnbqkbnr/ppp1pppp/8/3pP3/8/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 3",
            ["e5d6", "e7d6", "e1e2", "0000", "e2d3", "e8d7", "d3c4", "d7c6"],
        ),
    ]

    for start_fen, moves in sequences:
        assert net.verify_incremental_sequence(start_fen, moves) is True


def test_nnue_color_flip_and_horizontal_mirror_symmetry(tmp_path) -> None:
    from catfish.engine.nnue import NnueNetwork

    wpath = tmp_path / "net.bin"
    wpath.write_bytes(_make_synthetic_weights_bytes(seed=11))
    net = NnueNetwork.from_file(str(wpath))

    fens = [
        chess.STARTING_FEN,
        "r2q1rk1/pp2ppbp/2np1np1/8/3NP3/2N1BP2/PPPQ2PP/2KR1B1R w - - 2 10",
        "2r2rk1/1p1qbppp/p2p1n2/3Pp3/4P3/1NN1BP2/PPPQ2PP/2KR3R w - - 0 14",
        "4k3/2P5/8/8/8/8/5p2/4K3 w - - 0 1",
    ]
    for fen in fens:
        b = chess.Board(fen)
        ev1 = net.eval_fen(fen)
        ev_flip = net.eval_fen(b.mirror().fen())
        assert ev1["small_cp"] == ev_flip["small_cp"]
        assert ev1["v_true"] == ev_flip["v_true"]
        assert ev1["sigma_cliff"] == ev_flip["sigma_cliff"]
        assert ev1["delta_mirage"] == ev_flip["delta_mirage"]
        assert math.isclose(ev1["p_win"], ev_flip["p_win"], abs_tol=1e-9)
        assert math.isclose(ev1["p_draw"], ev_flip["p_draw"], abs_tol=1e-9)

        # Horizontal file-mirror symmetry (a<->h) when no castling rights exist
        if not b.castling_rights:
            horiz = b.transform(chess.flip_horizontal)
            ev_h = net.eval_fen(horiz.fen())
            assert ev1["v_true"] == ev_h["v_true"]
            assert ev1["sigma_cliff"] == ev_h["sigma_cliff"]
            assert ev1["delta_mirage"] == ev_h["delta_mirage"]


def test_nnue_policy_head_returns_128_scores(tmp_path) -> None:
    from catfish.engine.nnue import NnueNetwork

    wpath = tmp_path / "net.bin"
    wpath.write_bytes(_make_synthetic_weights_bytes(seed=19))
    net = NnueNetwork.from_file(str(wpath))

    res = net.eval_fen(chess.STARTING_FEN, include_policy=True)
    assert len(res["from_scores"]) == 64
    assert len(res["to_scores"]) == 64
    assert 0 <= res["sigma_cliff"] <= 600
    assert -400 <= res["delta_mirage"] <= 400
    assert math.isclose(res["p_win"] + res["p_draw"] + res["p_loss"], 1.0, abs_tol=1e-5)


def test_bundled_weights_load_sanity_and_incremental_parity() -> None:
    import os

    from catfish.engine.nnue import NnueNetwork, default_weights_path

    wpath = str(default_weights_path())
    assert os.path.isfile(wpath)
    assert os.path.getsize(wpath) == 3_299_296

    net = NnueNetwork.from_file(wpath)
    ev_kr = net.eval_fen("4k3/8/8/8/8/8/8/4K2R w - - 0 1")
    ev_start = net.eval_fen(chess.STARTING_FEN)
    assert ev_kr["v_true"] > 500
    assert ev_kr["small_cp"] > 300
    assert -150 <= ev_start["v_true"] <= 150
    assert net.verify_incremental_sequence(
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        ["e1g1", "e8c8", "d5e6", "f7e6", "f3f6", "g7f6"],
    ) is True
