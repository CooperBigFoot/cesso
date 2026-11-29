# cython: language_level=3, boundscheck=False, wraparound=False, cdivision=True
from libc.stdint cimport int32_t, uint64_t
from libc.stdlib cimport calloc, free

from cesso.engine.attacks cimport (
    WHITE, BLACK, PAWN, KNIGHT, BISHOP, ROOK, QUEEN, KING, NO_PIECE,
    DARK_SQUARES, LIGHT_SQUARES, FILE_MASKS, RANK_MASKS, ADJACENT_FILES, PASSED_MASK,
    PAWN_ATTACKS, KNIGHT_ATTACKS, KING_ATTACKS,
    ensure_initialized, popcount64, lsb64, pop_lsb64,
    rook_attacks, bishop_attacks, queen_attacks,
)
from cesso.engine.position cimport Position, pos_init_start, pos_set_fen
from cesso.engine.profiles import get_profile

ensure_initialized()

cdef int PIECE_VALUES[7]
PIECE_VALUES[:] = [100, 320, 330, 500, 900, 20000, 0]

cdef int MG_VAL[6]
cdef int EG_VAL[6]
MG_VAL[:] = [82, 337, 365, 477, 1025, 0]
EG_VAL[:] = [94, 281, 297, 512, 936, 0]

cdef int PHASE_WEIGHT[6]
PHASE_WEIGHT[:] = [0, 1, 1, 2, 4, 0]

# PSTs indexed by [rel_rank * 8 + file] where rel_rank 0 = own back rank, rel_rank 7 = 8th rank.
cdef int MG_PST[6][64]
cdef int EG_PST[6][64]

# Mobility bonuses (piece index 0=N, 1=B, 2=R, 3=Q)
cdef int MOB_MG[4][28]
cdef int MOB_EG[4][28]

# Nonlinear king safety table indexed by danger units (0..99)
cdef int SAFETY_TABLE[100]

cdef int PASSED_MG[8]
cdef int PASSED_EG[8]
PASSED_MG[:] = [0, 5, 10, 18, 32, 58, 95, 0]
PASSED_EG[:] = [0, 10, 18, 30, 52, 90, 145, 0]

cdef int CONNECTED_MG[8]
cdef int CONNECTED_EG[8]
CONNECTED_MG[:] = [0, 4, 8, 12, 20, 34, 52, 0]
CONNECTED_EG[:] = [0, 2, 5, 10, 18, 30, 48, 0]


cdef void _init_eval_tables() noexcept nogil:
    # Raw PeSTO tables ordered from rank 8 (index 0..7) to rank 1 (index 56..63)
    cdef int mg_pawn[64]
    mg_pawn[:] = [
         0,   0,   0,   0,   0,   0,   0,   0,
        98, 134,  61,  95,  68, 126,  34, -11,
        -6,   7,  26,  31,  65,  56,  25, -20,
       -14,  13,   6,  21,  23,  12,  17, -23,
       -27,  -2,  -5,  12,  17,   6,  10, -25,
       -26,  -4,  -4, -10,   3,   3,  33, -12,
       -35,  -1, -20, -23, -15,  24,  38, -22,
         0,   0,   0,   0,   0,   0,   0,   0,
    ]
    cdef int eg_pawn[64]
    eg_pawn[:] = [
         0,   0,   0,   0,   0,   0,   0,   0,
       178, 173, 158, 134, 147, 132, 165, 187,
        94, 100,  85,  67,  56,  53,  82,  84,
        32,  24,  13,   5,  -2,   4,  17,  17,
        13,   9,  -3,  -7,  -7,  -8,   3,  -1,
         4,   7,  -6,   1,   0,  -5,  -1,  -8,
        13,   8,   8,  10,  13,   0,   2,  -7,
         0,   0,   0,   0,   0,   0,   0,   0,
    ]
    cdef int mg_knight[64]
    mg_knight[:] = [
      -167, -89, -34, -49,  61, -97, -15, -107,
       -73, -41,  72,  36,  23,  62,   7,  -17,
       -47,  60,  37,  65,  84, 129,  73,   44,
        -9,  17,  19,  53,  37,  69,  18,   22,
       -13,   4,  16,  13,  28,  19,  21,   -8,
       -23,  -9,  12,  10,  19,  17,  25,  -16,
       -29, -53, -12,  -3,  -1,  18, -14,  -19,
      -105, -21, -58, -33, -17, -28, -19,  -23,
    ]
    cdef int eg_knight[64]
    eg_knight[:] = [
       -58, -38, -13, -28, -31, -27, -63, -99,
       -25,  -8, -25,  -2,  -9, -25, -24, -52,
       -24, -20,  10,   9,  -1,  -9, -19, -41,
       -17,   3,  22,  22,  22,  11,   8, -18,
       -18,  -6,  16,  25,  16,  17,   4, -18,
       -23,  -3,  -1,  15,  10,  -3, -20, -22,
       -42, -20, -10,  -5,  -2, -20, -23, -44,
       -29, -51, -23, -15, -22, -18, -50, -64,
    ]
    cdef int mg_bishop[64]
    mg_bishop[:] = [
       -29,   4, -82, -37, -25, -42,   7,  -8,
       -26,  16, -18, -13,  30,  59,  18, -47,
       -16,  37,  43,  40,  35,  50,  37,  -2,
        -4,   5,  19,  50,  37,  37,   7,  -2,
        -6,  13,  13,  26,  34,  12,  10,   4,
         0,  15,  15,  15,  14,  27,  18,  10,
         4,  15,  16,   0,   7,  21,  33,   1,
       -33,  -3, -14, -21, -13, -12, -39, -21,
    ]
    cdef int eg_bishop[64]
    eg_bishop[:] = [
       -14, -21, -11,  -8, -7,  -9, -17, -24,
        -8,  -4,   7, -12, -3, -13,  -4, -14,
         2,  -8,   0,  -1, -2,   6,   0,   4,
        -3,   9,  12,   9, 14,  10,   3,   2,
        -6,   3,  13,  19,  7,  10,  -3,  -9,
       -12,  -3,   8,  10, 13,   3,  -7, -15,
       -14, -18,  -7,  -1,  4,  -9, -15, -27,
       -23,  -9, -23,  -5, -9, -16,  -5, -17,
    ]
    cdef int mg_rook[64]
    mg_rook[:] = [
        32,  42,  32,  51, 63,  9,  31,  43,
        27,  32,  58,  62, 80, 67,  26,  44,
        -5,  19,  26,  36, 17, 45,  61,  16,
       -24, -11,   7,  26, 24, 35,  -8, -20,
       -36, -26, -12,  -1,  9, -7,   6, -23,
       -45, -25, -16, -17,  3,  0,  -5, -33,
       -44, -16, -20,  -9, -1, 11,  -6, -71,
       -19, -13,   1,  17, 16,  7, -37, -26,
    ]
    cdef int eg_rook[64]
    eg_rook[:] = [
        13, 10, 18, 15, 12,  12,   8,   5,
        11, 13, 13, 11, -3,   3,   8,   3,
         7,  7,  7,  5,  4,  -3,  -5,  -3,
         4,  3, 13,  1,  2,   1,  -1,   2,
         3,  5,  8,  4, -5,  -6,  -8, -11,
        -4,  0, -5, -1, -7, -12,  -8, -16,
        -6, -6,  0,  2, -9,  -9, -11,  -3,
        -9,  2,  3, -1, -5, -13,   4, -20,
    ]
    cdef int mg_queen[64]
    mg_queen[:] = [
       -28,   0,  29,  12,  59,  44,  43,  45,
       -24, -39,  -5,   1, -16,  57,  28,  54,
       -13, -17,   7,   8,  29,  56,  47,  57,
       -27, -27, -16, -16,  -1,  17,  -2,   1,
        -9, -26,  -9, -10,  -2,  -4,   3,  -3,
       -14,   2, -11,  -2,  -5,   2,  14,   5,
       -35,  -8,  11,   2,   8,  15,  -3,   1,
        -1, -18,  -9,  10, -15, -25, -31, -50,
    ]
    cdef int eg_queen[64]
    eg_queen[:] = [
        -9,  22,  22,  27,  27,  19,  10,  20,
       -17,  20,  32,  41,  58,  25,  30,   0,
       -20,   6,   9,  49,  47,  35,  19,   9,
         3,  22,  24,  45,  57,  40,  57,  36,
       -18,  28,  19,  47,  31,  34,  39,  23,
       -16, -27,  15,   6,   9,  17,  10,   5,
       -22, -23, -30, -16, -16, -23, -36, -32,
       -33, -28, -22, -43,  -5, -32, -20, -41,
    ]
    cdef int mg_king[64]
    mg_king[:] = [
       -65,  23,  16, -15, -56, -34,   2,  13,
        29,  -1, -20,  -7,  -8,  -4, -38, -29,
        -9,  24,   2, -16, -20,   6,  22, -22,
       -17, -20, -12, -27, -30, -25, -14, -36,
       -49,  -1, -27, -39, -46, -44, -33, -51,
       -14, -14, -22, -46, -44, -30, -15, -27,
         1,   7,  -8, -64, -43, -16,   9,   8,
       -15,  36,  12, -54,   8, -28,  24,  14,
    ]
    cdef int eg_king[64]
    eg_king[:] = [
       -74, -35, -18, -18, -11,  15,   4, -17,
       -12,  17,  14,  17,  17,  38,  23,  11,
        10,  17,  23,  15,  20,  45,  44,  13,
        -8,  22,  24,  27,  26,  33,  26,   3,
       -18,  -4,  21,  24,  27,  23,   9, -11,
       -19,  -3,  11,  21,  23,  16,   7,  -9,
       -27, -11,   4,  13,  14,   4,  -5, -17,
       -53, -33, -21, -14, -19, -14, -24, -40,
    ]

    cdef int sq, src
    for sq in range(64):
        src = sq ^ 56  # Convert LERF rel_sq (r=0 rank1..r=7 rank8) from top-down PeSTO layout
        MG_PST[PAWN][sq] = mg_pawn[src]
        EG_PST[PAWN][sq] = eg_pawn[src]
        MG_PST[KNIGHT][sq] = mg_knight[src]
        EG_PST[KNIGHT][sq] = eg_knight[src]
        MG_PST[BISHOP][sq] = mg_bishop[src]
        EG_PST[BISHOP][sq] = eg_bishop[src]
        MG_PST[ROOK][sq] = mg_rook[src]
        EG_PST[ROOK][sq] = eg_rook[src]
        MG_PST[QUEEN][sq] = mg_queen[src]
        EG_PST[QUEEN][sq] = eg_queen[src]
        MG_PST[KING][sq] = mg_king[src]
        EG_PST[KING][sq] = eg_king[src]

    # Mobility tables
    cdef int i
    for i in range(28):
        # Knight (0..8)
        MOB_MG[0][i] = (i - 4) * 5 if i <= 8 else 20
        MOB_EG[0][i] = (i - 4) * 5 if i <= 8 else 20
        # Bishop (0..13)
        MOB_MG[1][i] = (i - 5) * 5 if i <= 13 else 40
        MOB_EG[1][i] = (i - 5) * 6 if i <= 13 else 48
        # Rook (0..14)
        MOB_MG[2][i] = (i - 6) * 3 if i <= 14 else 24
        MOB_EG[2][i] = (i - 6) * 6 if i <= 14 else 48
        # Queen (0..27)
        MOB_MG[3][i] = (i - 10) * 2
        MOB_EG[3][i] = (i - 10) * 4

    # King danger curve (saturating quadratic)
    cdef int d
    for i in range(100):
        d = (i * i) // 11
        if d > 550:
            d = 550
        SAFETY_TABLE[i] = d


_init_eval_tables()


cdef void init_eval_params(EvalParams* params, object profile=None):
    if profile is None:
        prof = get_profile("default")
    elif isinstance(profile, str):
        prof = get_profile(profile)
    else:
        prof = profile
    params.king_hunt = prof.king_hunt
    params.imbalance_chaos = prof.imbalance_chaos
    params.complexity = prof.complexity
    params.space_squeeze = prof.space_squeeze
    params.castling_disruption = prof.castling_disruption
    params.contempt = prof.contempt
    params.modern_search = prof.modern_search
    params.correction_history = prof.correction_history
    params.adaptive_time = prof.adaptive_time
    params.trap_margin = prof.trap_margin
    params.anti_simplify = prof.anti_simplify


cdef void pawn_table_init(PawnTable* pt) noexcept nogil:
    pt.entries = <PawnEntry*>calloc(PAWN_HASH_SIZE, sizeof(PawnEntry))


cdef void pawn_table_free(PawnTable* pt) noexcept nogil:
    if pt.entries != NULL:
        free(pt.entries)
        pt.entries = NULL


cdef inline uint64_t _pawn_attacks_bb(uint64_t pawns, int side) noexcept nogil:
    if side == WHITE:
        return ((pawns & ~FILE_MASKS[0]) << 7) | ((pawns & ~FILE_MASKS[7]) << 9)
    else:
        return ((pawns & ~FILE_MASKS[7]) >> 7) | ((pawns & ~FILE_MASKS[0]) >> 9)


cdef void _eval_pawns_uncached(Position* pos, PawnEntry* out) noexcept nogil:
    cdef uint64_t wp = pos.pieces[WHITE][PAWN]
    cdef uint64_t bp = pos.pieces[BLACK][PAWN]
    cdef uint64_t pawns_by_side[2]
    pawns_by_side[WHITE] = wp
    pawns_by_side[BLACK] = bp

    cdef int32_t mg = 0
    cdef int32_t eg = 0
    cdef int side, opp, sq, r, f, rr, sign, cnt, stop_sq
    cdef uint64_t bb, ours, theirs, same_file, adj_pawns, stop_mask, support, phalanx, behind_span
    cdef bint is_isolated, is_passed, is_connected

    out.key = pos.pawn_hash
    out.passed_bb[WHITE] = 0
    out.passed_bb[BLACK] = 0

    for side in range(2):
        opp = side ^ 1
        ours = pawns_by_side[side]
        theirs = pawns_by_side[opp]
        sign = 1 if side == WHITE else -1

        bb = ours
        while bb:
            sq = pop_lsb64(&bb)
            r = sq >> 3
            f = sq & 7
            rr = r if side == WHITE else (7 - r)

            same_file = FILE_MASKS[f] & ours
            adj_pawns = ADJACENT_FILES[f] & ours

            # Doubled pawn (count once per extra pawn ahead)
            if same_file != (1ULL << sq):
                if side == WHITE and (same_file & ~((1ULL << (sq + 1)) - 1ULL)) != 0:
                    mg -= sign * 12
                    eg -= sign * 22
                elif side == BLACK and (same_file & ((1ULL << sq) - 1ULL)) != 0:
                    mg -= sign * 12
                    eg -= sign * 22

            is_isolated = (adj_pawns == 0)
            if is_isolated:
                if (FILE_MASKS[f] & theirs) == 0:
                    mg -= sign * 18
                    eg -= sign * 22
                else:
                    mg -= sign * 10
                    eg -= sign * 14

            # Connected / phalanx pawns
            phalanx = adj_pawns & RANK_MASKS[r]
            support = adj_pawns & RANK_MASKS[r - 1 if side == WHITE else r + 1]
            is_connected = (phalanx != 0) or (support != 0)
            if is_connected:
                mg += sign * CONNECTED_MG[rr]
                eg += sign * CONNECTED_EG[rr]
            elif not is_isolated:
                # Check backward pawn: no friendly pawn behind or adjacent-even, and stop square controlled by enemy pawn
                behind_span = 0
                if side == WHITE:
                    if r > 0:
                        behind_span = adj_pawns & ((1ULL << (r * 8)) - 1ULL)
                else:
                    if r < 7:
                        behind_span = adj_pawns & ~((1ULL << ((r + 1) * 8)) - 1ULL)
                if behind_span == 0:
                    stop_sq = sq + 8 if side == WHITE else sq - 8
                    if 0 <= stop_sq < 64 and (PAWN_ATTACKS[side][stop_sq] & theirs) != 0:
                        mg -= sign * 10
                        eg -= sign * 14

            # Passed pawn
            is_passed = (PASSED_MASK[side][sq] & theirs) == 0
            if is_passed:
                # Only count front-most pawn on a file as passed
                if side == WHITE:
                    stop_mask = FILE_MASKS[f] & ~((1ULL << (sq + 1)) - 1ULL)
                else:
                    stop_mask = FILE_MASKS[f] & ((1ULL << sq) - 1ULL)
                if (stop_mask & ours) == 0:
                    out.passed_bb[side] |= 1ULL << sq
                    mg += sign * PASSED_MG[rr]
                    eg += sign * PASSED_EG[rr]
                    if is_connected:
                        mg += sign * (PASSED_MG[rr] // 3)
                        eg += sign * (PASSED_EG[rr] // 2)

    out.mg = mg
    out.eg = eg


cdef int evaluate(Position* pos, const EvalParams* params, PawnTable* pt) noexcept nogil:
    cdef int32_t mg = 0
    cdef int32_t eg = 0
    cdef int phase = 0
    cdef int side, opp, p, sq, rel_sq, r, f, rr, sign
    cdef uint64_t bb, occ, all_occ, empty, pawn_atk_us, pawn_atk_them
    cdef uint64_t safe_sq, mob_bb, outpost_ranks, king_ring_them
    cdef int mob, ksq_w, ksq_b, ksq, opp_ksq, kfile, opp_kfile, krank
    cdef int atk_units[2]
    cdef int atk_count[2]
    cdef uint64_t king_rings[2]
    cdef uint64_t pawn_attacks[2]
    cdef uint64_t chk_n[2]
    cdef uint64_t chk_b[2]
    cdef uint64_t chk_r[2]

    all_occ = pos.all_occ
    pawn_attacks[WHITE] = _pawn_attacks_bb(pos.pieces[WHITE][PAWN], WHITE)
    pawn_attacks[BLACK] = _pawn_attacks_bb(pos.pieces[BLACK][PAWN], BLACK)

    ksq_w = lsb64(pos.pieces[WHITE][KING]) if pos.pieces[WHITE][KING] else 4
    ksq_b = lsb64(pos.pieces[BLACK][KING]) if pos.pieces[BLACK][KING] else 60
    king_rings[WHITE] = KING_ATTACKS[ksq_w] | (1ULL << ksq_w)
    if (ksq_w >> 3) < 7:
        king_rings[WHITE] |= KING_ATTACKS[ksq_w + 8]
    king_rings[BLACK] = KING_ATTACKS[ksq_b] | (1ULL << ksq_b)
    if (ksq_b >> 3) > 0:
        king_rings[BLACK] |= KING_ATTACKS[ksq_b - 8]

    chk_n[WHITE] = KNIGHT_ATTACKS[ksq_b]
    chk_n[BLACK] = KNIGHT_ATTACKS[ksq_w]
    chk_b[WHITE] = bishop_attacks(ksq_b, all_occ)
    chk_b[BLACK] = bishop_attacks(ksq_w, all_occ)
    chk_r[WHITE] = rook_attacks(ksq_b, all_occ)
    chk_r[BLACK] = rook_attacks(ksq_w, all_occ)

    atk_units[WHITE] = 0
    atk_units[BLACK] = 0
    atk_count[WHITE] = 0
    atk_count[BLACK] = 0

    # 1. Material + PST + Phase + Mobility + Outposts + Rooks + King-ring attackers
    for side in range(2):
        opp = side ^ 1
        sign = 1 if side == WHITE else -1
        pawn_atk_them = pawn_attacks[opp]
        safe_sq = ~(pos.occ[side] | pawn_atk_them)
        king_ring_them = king_rings[opp]
        opp_ksq = ksq_b if side == WHITE else ksq_w
        outpost_ranks = (RANK_MASKS[3] | RANK_MASKS[4] | RANK_MASKS[5]) if side == WHITE else (RANK_MASKS[4] | RANK_MASKS[3] | RANK_MASKS[2])

        for p in range(6):
            bb = pos.pieces[side][p]
            while bb:
                sq = pop_lsb64(&bb)
                rel_sq = sq if side == WHITE else (sq ^ 56)
                mg += sign * (MG_VAL[p] + MG_PST[p][rel_sq])
                eg += sign * (EG_VAL[p] + EG_PST[p][rel_sq])
                phase += PHASE_WEIGHT[p]

                if p == KNIGHT:
                    mob_bb = KNIGHT_ATTACKS[sq]
                    mob = popcount64(mob_bb & safe_sq)
                    mg += sign * MOB_MG[0][mob]
                    eg += sign * MOB_EG[0][mob]
                    if mob_bb & king_ring_them:
                        atk_count[side] += 1
                        atk_units[side] += 2 * popcount64(mob_bb & king_ring_them)
                    if mob_bb & chk_n[side] & safe_sq:
                        atk_units[side] += 3
                    # Outpost
                    if (1ULL << sq) & outpost_ranks:
                        if (PAWN_ATTACKS[opp][sq] & pos.pieces[side][PAWN]) != 0:
                            if (PASSED_MASK[side][sq] & ADJACENT_FILES[sq & 7] & pos.pieces[opp][PAWN]) == 0:
                                mg += sign * 24
                                eg += sign * 14

                elif p == BISHOP:
                    mob_bb = bishop_attacks(sq, all_occ)
                    mob = popcount64(mob_bb & safe_sq)
                    mg += sign * MOB_MG[1][mob]
                    eg += sign * MOB_EG[1][mob]
                    if mob_bb & king_ring_them:
                        atk_count[side] += 1
                        atk_units[side] += 2 * popcount64(mob_bb & king_ring_them)
                    if mob_bb & chk_b[side] & safe_sq:
                        atk_units[side] += 3
                    if (1ULL << sq) & outpost_ranks:
                        if (PAWN_ATTACKS[opp][sq] & pos.pieces[side][PAWN]) != 0:
                            if (PASSED_MASK[side][sq] & ADJACENT_FILES[sq & 7] & pos.pieces[opp][PAWN]) == 0:
                                mg += sign * 18
                                eg += sign * 10

                elif p == ROOK:
                    mob_bb = rook_attacks(sq, all_occ)
                    mob = popcount64(mob_bb & safe_sq)
                    mg += sign * MOB_MG[2][mob]
                    eg += sign * MOB_EG[2][mob]
                    if mob_bb & king_ring_them:
                        atk_count[side] += 1
                        atk_units[side] += 3 * popcount64(mob_bb & king_ring_them)
                    if mob_bb & chk_r[side] & safe_sq:
                        atk_units[side] += 4
                    # Open / semi-open file
                    f = sq & 7
                    if (FILE_MASKS[f] & pos.pieces[side][PAWN]) == 0:
                        if (FILE_MASKS[f] & pos.pieces[opp][PAWN]) == 0:
                            mg += sign * 24
                            eg += sign * 14
                        else:
                            mg += sign * 12
                            eg += sign * 7
                    # 7th rank
                    rr = (sq >> 3) if side == WHITE else (7 - (sq >> 3))
                    if rr == 6:
                        if ((opp_ksq >> 3) == (7 if side == WHITE else 0)) or (pos.pieces[opp][PAWN] & RANK_MASKS[6 if side == WHITE else 1]):
                            mg += sign * 20
                            eg += sign * 28

                elif p == QUEEN:
                    mob_bb = queen_attacks(sq, all_occ)
                    mob = popcount64(mob_bb & safe_sq)
                    if mob > 27:
                        mob = 27
                    mg += sign * MOB_MG[3][mob]
                    eg += sign * MOB_EG[3][mob]
                    if mob_bb & king_ring_them:
                        atk_count[side] += 1
                        atk_units[side] += 4 * popcount64(mob_bb & king_ring_them)
                    if mob_bb & (chk_b[side] | chk_r[side]) & safe_sq:
                        atk_units[side] += 5

    # Bishop pair (stronger when fewer pawns remain)
    cdef int total_pawns = popcount64(pos.pieces[WHITE][PAWN] | pos.pieces[BLACK][PAWN])
    cdef int bp_bonus_mg = 32 + (16 - total_pawns)
    cdef int bp_bonus_eg = 46 + (16 - total_pawns)
    if popcount64(pos.pieces[WHITE][BISHOP]) >= 2:
        mg += bp_bonus_mg
        eg += bp_bonus_eg
    if popcount64(pos.pieces[BLACK][BISHOP]) >= 2:
        mg -= bp_bonus_mg
        eg -= bp_bonus_eg

    # 2. Pawn structure (cached)
    cdef PawnEntry local_pe
    cdef PawnEntry* pe = &local_pe
    cdef uint32_t pt_idx
    if pt != NULL and pt.entries != NULL:
        pt_idx = <uint32_t>(pos.pawn_hash & PAWN_HASH_MASK)
        if pt.entries[pt_idx].key == pos.pawn_hash:
            pe = &pt.entries[pt_idx]
        else:
            _eval_pawns_uncached(pos, &pt.entries[pt_idx])
            pe = &pt.entries[pt_idx]
    else:
        _eval_pawns_uncached(pos, &local_pe)

    mg += pe.mg
    eg += pe.eg

    # Dynamic passed pawn modifiers (blockade & king proximity)
    cdef int stop_sq, df, dr, d_own, d_opp
    for side in range(2):
        opp = side ^ 1
        sign = 1 if side == WHITE else -1
        ksq = ksq_w if side == WHITE else ksq_b
        opp_ksq = ksq_b if side == WHITE else ksq_w
        bb = pe.passed_bb[side]
        while bb:
            sq = pop_lsb64(&bb)
            rr = (sq >> 3) if side == WHITE else (7 - (sq >> 3))
            stop_sq = sq + 8 if side == WHITE else sq - 8
            if 0 <= stop_sq < 64:
                if (all_occ & (1ULL << stop_sq)) == 0:
                    eg += sign * (rr * 4)
                elif (pos.occ[opp] & (1ULL << stop_sq)) != 0:
                    eg -= sign * (rr * 5)
            # Rook behind passed pawn (endgame)
            if (FILE_MASKS[sq & 7] & pos.pieces[side][ROOK]) != 0:
                if (rook_attacks(sq, all_occ) & pos.pieces[side][ROOK] & (
                    ((1ULL << sq) - 1ULL) if side == WHITE else ~((1ULL << (sq + 1)) - 1ULL)
                )) != 0:
                    eg += sign * (12 + rr * 3)
            # King proximity in endgame
            df = (stop_sq & 7) - (ksq & 7)
            dr = (stop_sq >> 3) - (ksq >> 3)
            d_own = (df if df >= 0 else -df)
            if (dr if dr >= 0 else -dr) > d_own:
                d_own = (dr if dr >= 0 else -dr)
            df = (stop_sq & 7) - (opp_ksq & 7)
            dr = (stop_sq >> 3) - (opp_ksq >> 3)
            d_opp = (df if df >= 0 else -df)
            if (dr if dr >= 0 else -dr) > d_opp:
                d_opp = (dr if dr >= 0 else -dr)
            eg += sign * ((d_opp * 5 - d_own * 2) * rr) // 3

    # 3. Threats (pawn attacks on minors/majors)
    cdef uint64_t non_pawn_b = pos.occ[BLACK] & ~(pos.pieces[BLACK][PAWN] | pos.pieces[BLACK][KING])
    cdef uint64_t non_pawn_w = pos.occ[WHITE] & ~(pos.pieces[WHITE][PAWN] | pos.pieces[WHITE][KING])
    cdef int th_w = popcount64(pawn_attacks[WHITE] & non_pawn_b)
    cdef int th_b = popcount64(pawn_attacks[BLACK] & non_pawn_w)
    mg += (th_w - th_b) * 28
    eg += (th_w - th_b) * 18

    # 4. King safety (shield + open files + attack danger)
    cdef int shield_rank1, shield_rank2, ff, f_start, f_end, units
    cdef int storm_mg[2]
    storm_mg[WHITE] = 0
    storm_mg[BLACK] = 0
    cdef int opp_castling_diff = (ksq_w & 7) - (ksq_b & 7)
    if opp_castling_diff < 0:
        opp_castling_diff = -opp_castling_diff
    cdef bint opp_side_castling = (opp_castling_diff >= 3) and ((ksq_w >> 3) <= 1) and ((ksq_b >> 3) >= 6)

    for side in range(2):
        opp = side ^ 1
        sign = 1 if side == WHITE else -1
        ksq = ksq_w if side == WHITE else ksq_b
        kfile = ksq & 7
        krank = ksq >> 3
        f_start = kfile - 1 if kfile > 0 else 0
        f_end = kfile + 1 if kfile < 7 else 7

        # Shield & open files on own king wing (only meaningful when king is near back rank)
        if (side == WHITE and krank <= 1) or (side == BLACK and krank >= 6):
            shield_rank1 = 1 if side == WHITE else 6
            shield_rank2 = 2 if side == WHITE else 5
            for ff in range(f_start, f_end + 1):
                if pos.pieces[side][PAWN] & FILE_MASKS[ff] & RANK_MASKS[shield_rank1]:
                    mg += sign * 16
                elif pos.pieces[side][PAWN] & FILE_MASKS[ff] & RANK_MASKS[shield_rank2]:
                    mg += sign * 9
                else:
                    mg -= sign * 14
                    if (FILE_MASKS[ff] & pos.pieces[opp][PAWN]) == 0:
                        mg -= sign * 12
                # Enemy pawn storm advancing on king wing
                bb = pos.pieces[opp][PAWN] & FILE_MASKS[ff]
                while bb:
                    sq = pop_lsb64(&bb)
                    rr = (7 - (sq >> 3)) if side == WHITE else (sq >> 3)
                    if rr >= 3:
                        storm_mg[opp] += (rr - 2) * 8

        # Attack units against `side`'s king (coming from `opp`)
        if atk_count[opp] >= 2 and pos.pieces[opp][QUEEN] != 0:
            units = atk_units[opp] + atk_count[opp] * 3
            if opp_side_castling and params.king_hunt > 0:
                units = units + (units * params.king_hunt) // 250
            if units > 99:
                units = 99
            mg -= sign * SAFETY_TABLE[units]

    if opp_side_castling and params.king_hunt > 0:
        storm_mg[WHITE] = storm_mg[WHITE] + (storm_mg[WHITE] * params.king_hunt) // 100
        storm_mg[BLACK] = storm_mg[BLACK] + (storm_mg[BLACK] * params.king_hunt) // 100
    mg += storm_mg[WHITE] - storm_mg[BLACK]

    # 5. Unorthodox anti-NNUE terms (active when params > 0)
    # 5a. Castling disruption: uncastled king stuck on central files d/e with queens on
    cdef int center_pen_w = 0
    cdef int center_pen_b = 0
    if params.castling_disruption > 0 and (pos.pieces[WHITE][QUEEN] | pos.pieces[BLACK][QUEEN]) != 0:
        if (ksq_w == 3 or ksq_w == 4 or ksq_w == 12) and (pos.castling & 3) == 0:
            center_pen_w = 24
            if (FILE_MASKS[ksq_w & 7] & pos.pieces[WHITE][PAWN]) == 0:
                center_pen_w += 24
        if (ksq_b == 59 or ksq_b == 60 or ksq_b == 52) and (pos.castling & 12) == 0:
            center_pen_b = 24
            if (FILE_MASKS[ksq_b & 7] & pos.pieces[BLACK][PAWN]) == 0:
                center_pen_b += 24
        mg -= ((center_pen_w - center_pen_b) * params.castling_disruption) // 100

    # 5b. Imbalance & Chaos: OCB attack asymmetry, knight/bishop closed/open fit, exchange comp
    cdef int wb_cnt, bb_cnt, wn_cnt, bn_cnt, wr_cnt, br_cnt, wq_cnt, bq_cnt
    cdef int closed_factor, imb_mg = 0, imb_eg = 0
    if params.imbalance_chaos > 0:
        wb_cnt = popcount64(pos.pieces[WHITE][BISHOP])
        bb_cnt = popcount64(pos.pieces[BLACK][BISHOP])
        wn_cnt = popcount64(pos.pieces[WHITE][KNIGHT])
        bn_cnt = popcount64(pos.pieces[BLACK][KNIGHT])
        wr_cnt = popcount64(pos.pieces[WHITE][ROOK])
        br_cnt = popcount64(pos.pieces[BLACK][ROOK])
        wq_cnt = popcount64(pos.pieces[WHITE][QUEEN])
        bq_cnt = popcount64(pos.pieces[BLACK][QUEEN])

        # Knights thrive in closed positions (many pawns), bishops in open
        closed_factor = total_pawns - 10
        imb_mg += (wn_cnt - bn_cnt) * closed_factor * 3
        imb_eg += (wn_cnt - bn_cnt) * closed_factor * 2
        imb_mg -= (wb_cnt - bb_cnt) * closed_factor * 2

        # Opposite-colored bishops with majors: attacker with better king attack gets sharp bonus
        if wb_cnt == 1 and bb_cnt == 1 and (wr_cnt + br_cnt + wq_cnt + bq_cnt) > 0:
            if ((pos.pieces[WHITE][BISHOP] & DARK_SQUARES) != 0) != ((pos.pieces[BLACK][BISHOP] & DARK_SQUARES) != 0):
                imb_mg += (atk_units[WHITE] - atk_units[BLACK]) * 3

        # Exchange imbalance compensation when sacrificing exchange for bishop pair + initiative
        if wr_cnt < br_cnt and (wb_cnt + wn_cnt) > (bb_cnt + bn_cnt) and wb_cnt >= 2:
            imb_mg += 22
            imb_eg += 12
        elif br_cnt < wr_cnt and (bb_cnt + bn_cnt) > (wb_cnt + wn_cnt) and bb_cnt >= 2:
            imb_mg -= 22
            imb_eg -= 12

        mg += (imb_mg * params.imbalance_chaos) // 100
        eg += (imb_eg * params.imbalance_chaos) // 100

    # 5c. Space squeeze: safe squares on ranks 3..6 in central files (c..f)
    cdef uint64_t center_files = FILE_MASKS[2] | FILE_MASKS[3] | FILE_MASKS[4] | FILE_MASKS[5]
    cdef uint64_t w_space_zone, b_space_zone
    cdef int sp_w, sp_b
    if params.space_squeeze > 0 and phase >= 8:
        w_space_zone = (RANK_MASKS[2] | RANK_MASKS[3] | RANK_MASKS[4]) & center_files
        b_space_zone = (RANK_MASKS[5] | RANK_MASKS[4] | RANK_MASKS[3]) & center_files
        sp_w = popcount64(w_space_zone & ~pos.pieces[WHITE][PAWN] & ~pawn_attacks[BLACK])
        sp_b = popcount64(b_space_zone & ~pos.pieces[BLACK][PAWN] & ~pawn_attacks[WHITE])
        mg += ((sp_w - sp_b) * 3 * params.space_squeeze) // 100

    # 5d. Complexity & initiative tension: reward keeping queens & pawn tension when ahead in activity
    cdef uint64_t pawn_tension
    cdef int tension_cnt, act_diff
    if params.complexity > 0 and (pos.pieces[WHITE][QUEEN] != 0 and pos.pieces[BLACK][QUEEN] != 0):
        pawn_tension = pawn_attacks[WHITE] & pos.pieces[BLACK][PAWN]
        tension_cnt = popcount64(pawn_tension)
        act_diff = (atk_units[WHITE] + th_w * 4) - (atk_units[BLACK] + th_b * 4)
        if act_diff > 0:
            mg += ((tension_cnt * 4 + 8) * params.complexity) // 100
        elif act_diff < 0:
            mg -= ((tension_cnt * 4 + 8) * params.complexity) // 100

    # 6. Tapered score + Tempo from side-to-move perspective
    if phase > 24:
        phase = 24
    cdef int score = (mg * phase + eg * (24 - phase)) // 24
    if pos.side == BLACK:
        score = -score

    # Tempo bonus for side to move
    score += (12 * phase + 6 * (24 - phase)) // 24
    return score


def eval_fen(str fen, str profile="default") -> int:
    cdef Position pos
    cdef EvalParams params
    pos_set_fen(&pos, fen.encode("ascii"))
    init_eval_params(&params, profile)
    return evaluate(&pos, &params, NULL)
