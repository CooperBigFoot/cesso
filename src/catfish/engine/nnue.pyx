# cython: language_level=3, boundscheck=False, wraparound=False, cdivision=True
from libc.math cimport exp as c_exp, log as c_log, round as c_round, tanh as c_tanh
from libc.stdint cimport int8_t, int16_t, int32_t, int64_t, uint8_t, uint32_t, uint64_t
from libc.stdlib cimport calloc, free, malloc
from libc.string cimport memcpy, memset

import array
import struct
import sys
from pathlib import Path

from cesso.engine.attacks cimport (
    WHITE, BLACK, PAWN, KNIGHT, BISHOP, ROOK, QUEEN, KING, NO_PIECE,
    ensure_initialized, popcount64, lsb64, pop_lsb64,
)
from cesso.engine.position cimport (
    Position, MAX_PLY, FLAG_EP, FLAG_CASTLE,
    move_from, move_to, move_promo, move_flag, move_piece, move_captured,
    pos_set_fen, make_move, unmake_move, make_null_move, unmake_null_move,
    generate_legal_moves,
)
from cesso.engine.position import move_to_uci

ensure_initialized()

cdef int EXPECTED_FILE_BYTES = (
    32
    + 2 * (768 * 64 + 64 + 8 * 128)
    + 4 * 8
    + 2 * (6144 * 256 + 256)
    + 1 * (512 * 32)
    + 4 * 32
    + 2 * (8 * 3 * 512 + 8 * 5 * 32)
    + 4 * (8 * 5)
    + 2 * (32 * 64)
    + 4 * 64
    + 2 * (32 * 64)
    + 4 * 64
)


cdef inline int _clamp_int(int x, int lo, int hi) noexcept nogil:
    if x < lo:
        return lo
    if x > hi:
        return hi
    return x


cdef inline double _clamp_double(double x, double lo, double hi) noexcept nogil:
    if x < lo:
        return lo
    if x > hi:
        return hi
    return x


cdef inline int _out_bucket(Position* pos) noexcept nogil:
    cdef int cnt = popcount64(pos.all_occ)
    cdef int b = (cnt - 2) // 4
    if b < 0:
        return 0
    if b > 7:
        return 7
    return b


cdef inline int _small_feature(int persp, int c, int p, int sq) noexcept nogil:
    cdef int rel_c = 0 if c == persp else 1
    cdef int rel_sq = (sq ^ 56) if persp == BLACK else sq
    return (rel_c * 6 + p) * 64 + rel_sq


cdef inline void _king_bucket_mirror(Position* pos, int persp, int* out_bucket, int* out_mirror) noexcept nogil:
    cdef uint64_t kbb = pos.pieces[persp][KING]
    cdef int ksq = lsb64(kbb) if kbb else 0
    cdef int p_ksq = (ksq ^ 56) if persp == BLACK else ksq
    cdef int mirror = 1 if (p_ksq & 7) >= 4 else 0
    cdef int m_ksq = (p_ksq ^ 7) if mirror else p_ksq
    cdef int rank = m_ksq >> 3
    cdef int file_idx = m_ksq & 7
    out_bucket[0] = (rank >> 1) * 2 + (file_idx >> 1)
    out_mirror[0] = mirror


cdef inline int _big_feature(int persp, int bucket, int mirror, int c, int p, int sq) noexcept nogil:
    cdef int rel_c = 0 if c == persp else 1
    cdef int rel_sq = (sq ^ 56) if persp == BLACK else sq
    if mirror:
        rel_sq ^= 7
    return bucket * 768 + (rel_c * 6 + p) * 64 + rel_sq


cdef void nnue_weights_init(NnueWeights* w) noexcept nogil:
    memset(w, 0, sizeof(NnueWeights))


cdef void nnue_weights_free(NnueWeights* w) noexcept nogil:
    if w.small_ft_w != NULL:
        free(w.small_ft_w)
    if w.small_ft_b != NULL:
        free(w.small_ft_b)
    if w.small_out_w != NULL:
        free(w.small_out_w)
    if w.small_out_b != NULL:
        free(w.small_out_b)
    if w.big_ft_w != NULL:
        free(w.big_ft_w)
    if w.big_ft_b != NULL:
        free(w.big_ft_b)
    if w.l1_w != NULL:
        free(w.l1_w)
    if w.l1_b != NULL:
        free(w.l1_b)
    if w.wdl_skip_w != NULL:
        free(w.wdl_skip_w)
    if w.head_w != NULL:
        free(w.head_w)
    if w.head_b != NULL:
        free(w.head_b)
    if w.pol_from_w != NULL:
        free(w.pol_from_w)
    if w.pol_from_b != NULL:
        free(w.pol_from_b)
    if w.pol_to_w != NULL:
        free(w.pol_to_w)
    if w.pol_to_b != NULL:
        free(w.pol_to_b)
    memset(w, 0, sizeof(NnueWeights))


cdef void _alloc_weights(NnueWeights* w) noexcept nogil:
    nnue_weights_free(w)
    w.small_ft_w = <int16_t*>calloc(768 * 64, sizeof(int16_t))
    w.small_ft_b = <int16_t*>calloc(64, sizeof(int16_t))
    w.small_out_w = <int16_t*>calloc(8 * 128, sizeof(int16_t))
    w.small_out_b = <int32_t*>calloc(8, sizeof(int32_t))

    w.big_ft_w = <int16_t*>calloc(6144 * 256, sizeof(int16_t))
    w.big_ft_b = <int16_t*>calloc(256, sizeof(int16_t))
    w.l1_w = <int8_t*>calloc(512 * 32, sizeof(int8_t))
    w.l1_b = <int32_t*>calloc(32, sizeof(int32_t))
    w.wdl_skip_w = <int16_t*>calloc(8 * 3 * 512, sizeof(int16_t))
    w.head_w = <int16_t*>calloc(8 * 5 * 32, sizeof(int16_t))
    w.head_b = <int32_t*>calloc(8 * 5, sizeof(int32_t))
    w.pol_from_w = <int16_t*>calloc(32 * 64, sizeof(int16_t))
    w.pol_from_b = <int32_t*>calloc(64, sizeof(int32_t))
    w.pol_to_w = <int16_t*>calloc(32 * 64, sizeof(int16_t))
    w.pol_to_b = <int32_t*>calloc(64, sizeof(int32_t))
    w.loaded = True


cdef void nnue_state_init(NnueState* st) noexcept nogil:
    st.stack = <AccStackEntry*>calloc(MAX_PLY, sizeof(AccStackEntry))
    memset(&st.finny, 0, sizeof(FinnyTable))


cdef void nnue_state_reset(NnueState* st) noexcept nogil:
    if st.stack != NULL:
        memset(st.stack, 0, MAX_PLY * sizeof(AccStackEntry))
    memset(&st.finny, 0, sizeof(FinnyTable))


cdef void nnue_state_free(NnueState* st) noexcept nogil:
    if st.stack != NULL:
        free(st.stack)
        st.stack = NULL
    memset(&st.finny, 0, sizeof(FinnyTable))


cdef inline void _sub1_add1_small(int16_t* dst, const int16_t* src, const int16_t* ft_w, int r0, int a0) noexcept nogil:
    cdef const int16_t* wr0 = ft_w + r0 * 64
    cdef const int16_t* wa0 = ft_w + a0 * 64
    cdef int i
    for i in range(64):
        dst[i] = src[i] - wr0[i] + wa0[i]


cdef inline void _sub2_add1_small(int16_t* dst, const int16_t* src, const int16_t* ft_w, int r0, int r1, int a0) noexcept nogil:
    cdef const int16_t* wr0 = ft_w + r0 * 64
    cdef const int16_t* wr1 = ft_w + r1 * 64
    cdef const int16_t* wa0 = ft_w + a0 * 64
    cdef int i
    for i in range(64):
        dst[i] = src[i] - wr0[i] - wr1[i] + wa0[i]


cdef inline void _sub1_add1_big(int16_t* dst, const int16_t* src, const int16_t* ft_w, int r0, int a0) noexcept nogil:
    cdef const int16_t* wr0 = ft_w + r0 * 256
    cdef const int16_t* wa0 = ft_w + a0 * 256
    cdef int i
    for i in range(256):
        dst[i] = src[i] - wr0[i] + wa0[i]


cdef inline void _sub2_add1_big(int16_t* dst, const int16_t* src, const int16_t* ft_w, int r0, int r1, int a0) noexcept nogil:
    cdef const int16_t* wr0 = ft_w + r0 * 256
    cdef const int16_t* wr1 = ft_w + r1 * 256
    cdef const int16_t* wa0 = ft_w + a0 * 256
    cdef int i
    for i in range(256):
        dst[i] = src[i] - wr0[i] - wr1[i] + wa0[i]


cdef void _add_small_feat(int16_t* acc, const int16_t* ft_w, int feat) noexcept nogil:
    cdef const int16_t* col = ft_w + feat * 64
    cdef int i
    for i in range(64):
        acc[i] += col[i]


cdef void _sub_small_feat(int16_t* acc, const int16_t* ft_w, int feat) noexcept nogil:
    cdef const int16_t* col = ft_w + feat * 64
    cdef int i
    for i in range(64):
        acc[i] -= col[i]


cdef void _add_big_feat(int16_t* acc, const int16_t* ft_w, int feat) noexcept nogil:
    cdef const int16_t* col = ft_w + feat * 256
    cdef int i
    for i in range(256):
        acc[i] += col[i]


cdef void _sub_big_feat(int16_t* acc, const int16_t* ft_w, int feat) noexcept nogil:
    cdef const int16_t* col = ft_w + feat * 256
    cdef int i
    for i in range(256):
        acc[i] -= col[i]


cdef void _refresh_small_full(AccStackEntry* entry, const NnueWeights* w, Position* pos) noexcept nogil:
    cdef int persp, c, p, sq, feat
    cdef uint64_t bb
    for persp in range(2):
        memcpy(entry.small[persp], w.small_ft_b, 64 * sizeof(int16_t))
        for c in range(2):
            for p in range(6):
                bb = pos.pieces[c][p]
                while bb:
                    sq = pop_lsb64(&bb)
                    feat = _small_feature(persp, c, p, sq)
                    _add_small_feat(entry.small[persp], w.small_ft_w, feat)
    entry.small_valid = True


cdef void _refresh_big_finny(
    NnueState* st, AccStackEntry* entry, const NnueWeights* w, Position* pos, int persp, int bucket, int mirror
) noexcept nogil:
    cdef FinnyEntry* fe = &st.finny.entries[persp][bucket][mirror]
    cdef int c, p, sq, feat
    cdef uint64_t cur_bb, old_bb, added, removed

    if not fe.initialized:
        memcpy(fe.acc, w.big_ft_b, 256 * sizeof(int16_t))
        memset(fe.pieces, 0, sizeof(fe.pieces))
        fe.initialized = True

    for c in range(2):
        for p in range(6):
            cur_bb = pos.pieces[c][p]
            old_bb = fe.pieces[c][p]
            if cur_bb == old_bb:
                continue
            added = cur_bb & ~old_bb
            removed = old_bb & ~cur_bb
            while removed:
                sq = pop_lsb64(&removed)
                feat = _big_feature(persp, bucket, mirror, c, p, sq)
                _sub_big_feat(fe.acc, w.big_ft_w, feat)
            while added:
                sq = pop_lsb64(&added)
                feat = _big_feature(persp, bucket, mirror, c, p, sq)
                _add_big_feat(fe.acc, w.big_ft_w, feat)
            fe.pieces[c][p] = cur_bb

    memcpy(entry.big[persp], fe.acc, 256 * sizeof(int16_t))
    entry.big_bucket[persp] = bucket
    entry.big_mirror[persp] = mirror
    entry.big_valid[persp] = True


cdef void nnue_refresh_root(NnueState* st, const NnueWeights* w, Position* pos) noexcept nogil:
    cdef AccStackEntry* e = &st.stack[0]
    cdef int bucket, mirror, persp
    _refresh_small_full(e, w, pos)
    for persp in range(2):
        _king_bucket_mirror(pos, persp, &bucket, &mirror)
        _refresh_big_finny(st, e, w, pos, persp, bucket, mirror)


cdef void nnue_record_move(NnueState* st, int us, uint32_t m, int ply) noexcept nogil:
    cdef int them = us ^ 1
    cdef int from_sq = move_from(m)
    cdef int to_sq = move_to(m)
    cdef int promo = move_promo(m)
    cdef int flag = move_flag(m)
    cdef int piece = move_piece(m)
    cdef int captured = move_captured(m)
    cdef AccStackEntry* nxt = &st.stack[ply + 1]
    cdef DirtyPiece* dp = &nxt.dirty
    cdef int ep_cap_sq, rook_from, rook_to

    nxt.small_valid = False
    nxt.big_valid[0] = False
    nxt.big_valid[1] = False

    dp.is_null = False
    dp.n_rem = 0
    dp.n_add = 0

    dp.rem_c[0] = us
    dp.rem_p[0] = piece
    dp.rem_sq[0] = from_sq
    dp.n_rem = 1

    dp.add_c[0] = us
    dp.add_p[0] = promo if promo != NO_PIECE else piece
    dp.add_sq[0] = to_sq
    dp.n_add = 1

    if flag == FLAG_EP:
        ep_cap_sq = to_sq - 8 if us == WHITE else to_sq + 8
        dp.rem_c[1] = them
        dp.rem_p[1] = PAWN
        dp.rem_sq[1] = ep_cap_sq
        dp.n_rem = 2
    elif captured != NO_PIECE:
        dp.rem_c[1] = them
        dp.rem_p[1] = captured
        dp.rem_sq[1] = to_sq
        dp.n_rem = 2

    if flag == FLAG_CASTLE:
        if to_sq == 6:
            rook_from = 7; rook_to = 5
        elif to_sq == 2:
            rook_from = 0; rook_to = 3
        elif to_sq == 62:
            rook_from = 63; rook_to = 61
        else:
            rook_from = 56; rook_to = 59
        dp.rem_c[dp.n_rem] = us
        dp.rem_p[dp.n_rem] = ROOK
        dp.rem_sq[dp.n_rem] = rook_from
        dp.n_rem += 1
        dp.add_c[1] = us
        dp.add_p[1] = ROOK
        dp.add_sq[1] = rook_to
        dp.n_add = 2


cdef void nnue_record_null(NnueState* st, int ply) noexcept nogil:
    cdef AccStackEntry* nxt = &st.stack[ply + 1]
    nxt.small_valid = False
    nxt.big_valid[0] = False
    nxt.big_valid[1] = False
    nxt.dirty.is_null = True
    nxt.dirty.n_rem = 0
    nxt.dirty.n_add = 0


cdef void _ensure_small(NnueState* st, const NnueWeights* w, Position* pos, int ply) noexcept nogil:
    if st.stack[ply].small_valid:
        return
    cdef int v = ply - 1
    while v >= 0 and not st.stack[v].small_valid:
        v -= 1
    if v < 0:
        _refresh_small_full(&st.stack[ply], w, pos)
        return

    cdef int p, persp, k, r0, r1, a0, feat
    cdef DirtyPiece* dp
    cdef AccStackEntry* src
    cdef AccStackEntry* dst
    for p in range(v + 1, ply + 1):
        src = &st.stack[p - 1]
        dst = &st.stack[p]
        dp = &dst.dirty
        if dp.is_null:
            memcpy(dst.small, src.small, 2 * 64 * sizeof(int16_t))
        else:
            for persp in range(2):
                if dp.n_rem == 1 and dp.n_add == 1:
                    r0 = _small_feature(persp, dp.rem_c[0], dp.rem_p[0], dp.rem_sq[0])
                    a0 = _small_feature(persp, dp.add_c[0], dp.add_p[0], dp.add_sq[0])
                    _sub1_add1_small(dst.small[persp], src.small[persp], w.small_ft_w, r0, a0)
                elif dp.n_rem == 2 and dp.n_add == 1:
                    r0 = _small_feature(persp, dp.rem_c[0], dp.rem_p[0], dp.rem_sq[0])
                    r1 = _small_feature(persp, dp.rem_c[1], dp.rem_p[1], dp.rem_sq[1])
                    a0 = _small_feature(persp, dp.add_c[0], dp.add_p[0], dp.add_sq[0])
                    _sub2_add1_small(dst.small[persp], src.small[persp], w.small_ft_w, r0, r1, a0)
                else:
                    memcpy(dst.small[persp], src.small[persp], 64 * sizeof(int16_t))
                    for k in range(dp.n_rem):
                        feat = _small_feature(persp, dp.rem_c[k], dp.rem_p[k], dp.rem_sq[k])
                        _sub_small_feat(dst.small[persp], w.small_ft_w, feat)
                    for k in range(dp.n_add):
                        feat = _small_feature(persp, dp.add_c[k], dp.add_p[k], dp.add_sq[k])
                        _add_small_feat(dst.small[persp], w.small_ft_w, feat)
        dst.small_valid = True


cdef void _ensure_big(NnueState* st, const NnueWeights* w, Position* pos, int ply, int persp) noexcept nogil:
    cdef int bucket, mirror
    _king_bucket_mirror(pos, persp, &bucket, &mirror)

    if st.stack[ply].big_valid[persp] and st.stack[ply].big_bucket[persp] == bucket and st.stack[ply].big_mirror[persp] == mirror:
        return

    cdef int v = ply - 1
    while v >= 0 and not st.stack[v].big_valid[persp]:
        v -= 1

    if v < 0 or st.stack[v].big_bucket[persp] != bucket or st.stack[v].big_mirror[persp] != mirror:
        _refresh_big_finny(st, &st.stack[ply], w, pos, persp, bucket, mirror)
        return

    cdef int p, k, r0, r1, a0, feat
    cdef DirtyPiece* dp
    cdef AccStackEntry* src
    cdef AccStackEntry* dst
    for p in range(v + 1, ply + 1):
        src = &st.stack[p - 1]
        dst = &st.stack[p]
        dp = &dst.dirty
        if dp.is_null:
            memcpy(dst.big[persp], src.big[persp], 256 * sizeof(int16_t))
        elif dp.n_rem == 1 and dp.n_add == 1:
            r0 = _big_feature(persp, bucket, mirror, dp.rem_c[0], dp.rem_p[0], dp.rem_sq[0])
            a0 = _big_feature(persp, bucket, mirror, dp.add_c[0], dp.add_p[0], dp.add_sq[0])
            _sub1_add1_big(dst.big[persp], src.big[persp], w.big_ft_w, r0, a0)
        elif dp.n_rem == 2 and dp.n_add == 1:
            r0 = _big_feature(persp, bucket, mirror, dp.rem_c[0], dp.rem_p[0], dp.rem_sq[0])
            r1 = _big_feature(persp, bucket, mirror, dp.rem_c[1], dp.rem_p[1], dp.rem_sq[1])
            a0 = _big_feature(persp, bucket, mirror, dp.add_c[0], dp.add_p[0], dp.add_sq[0])
            _sub2_add1_big(dst.big[persp], src.big[persp], w.big_ft_w, r0, r1, a0)
        else:
            memcpy(dst.big[persp], src.big[persp], 256 * sizeof(int16_t))
            for k in range(dp.n_rem):
                feat = _big_feature(persp, bucket, mirror, dp.rem_c[k], dp.rem_p[k], dp.rem_sq[k])
                _sub_big_feat(dst.big[persp], w.big_ft_w, feat)
            for k in range(dp.n_add):
                feat = _big_feature(persp, bucket, mirror, dp.add_c[k], dp.add_p[k], dp.add_sq[k])
                _add_big_feat(dst.big[persp], w.big_ft_w, feat)
        dst.big_bucket[persp] = bucket
        dst.big_mirror[persp] = mirror
        dst.big_valid[persp] = True


cdef int nnue_eval_small(NnueState* st, const NnueWeights* w, Position* pos, int ply) noexcept nogil:
    _ensure_small(st, w, pos, ply)
    cdef int stm = pos.side
    cdef int nstm = stm ^ 1
    cdef int b = _out_bucket(pos)
    cdef const int16_t* acc_stm = st.stack[ply].small[stm]
    cdef const int16_t* acc_nstm = st.stack[ply].small[nstm]
    cdef const int16_t* out_w = w.small_out_w + b * 128

    cdef int32_t acc_sum = w.small_out_b[b]
    cdef int i, v
    for i in range(64):
        v = _clamp_int(<int>acc_stm[i], 0, QA)
        acc_sum += ((v * v + 128) >> 8) * <int32_t>out_w[i]
    for i in range(64):
        v = _clamp_int(<int>acc_nstm[i], 0, QA)
        acc_sum += ((v * v + 128) >> 8) * <int32_t>out_w[64 + i]

    cdef double raw = (<double>acc_sum * <double>EVAL_SCALE) / 130050.0
    return _clamp_int(<int>c_round(raw), -2500, 2500)


cdef void nnue_eval_policy(
    const NnueWeights* w, const int16_t* h1, int16_t* from_scores, int16_t* to_scores
) noexcept nogil:
    cdef int32_t f_acc[64]
    cdef int32_t t_acc[64]
    cdef int j, m
    cdef int32_t hj, sum_f = 0, sum_t = 0, fval, tval, mean_f, mean_t
    cdef const int16_t* fw_row
    cdef const int16_t* tw_row

    for m in range(64):
        f_acc[m] = w.pol_from_b[m]
        t_acc[m] = w.pol_to_b[m]

    for j in range(32):
        hj = <int32_t>h1[j]
        if hj != 0:
            fw_row = w.pol_from_w + j * 64
            tw_row = w.pol_to_w + j * 64
            for m in range(64):
                f_acc[m] += hj * <int32_t>fw_row[m]
                t_acc[m] += hj * <int32_t>tw_row[m]

    for m in range(64):
        fval = f_acc[m] // 256
        tval = t_acc[m] // 256
        from_scores[m] = <int16_t>fval
        to_scores[m] = <int16_t>tval
        sum_f += fval
        sum_t += tval

    mean_f = sum_f // 64
    mean_t = sum_t // 64
    for m in range(64):
        from_scores[m] = <int16_t>(<int32_t>from_scores[m] - mean_f)
        to_scores[m] = <int16_t>(<int32_t>to_scores[m] - mean_t)


cdef void nnue_eval_big(
    NnueState* st, const NnueWeights* w, Position* pos, int ply,
    bint compute_aux, bint compute_policy, BigEvalResult* out
) noexcept nogil:
    _ensure_big(st, w, pos, ply, WHITE)
    _ensure_big(st, w, pos, ply, BLACK)

    cdef int stm = pos.side
    cdef int nstm = stm ^ 1
    cdef int b = _out_bucket(pos)
    out.stm_mirror = st.stack[ply].big_mirror[stm]

    cdef const int16_t* acc_stm = st.stack[ply].big[stm]
    cdef const int16_t* acc_nstm = st.stack[ply].big[nstm]
    cdef const int16_t* sk0 = w.wdl_skip_w + (b * 3) * 512
    cdef const int16_t* sk1 = sk0 + 512
    cdef const int16_t* sk2 = sk1 + 512

    cdef int32_t h1_acc[32]
    cdef int32_t skip0 = 0
    cdef int32_t skip1 = 0
    cdef int32_t skip2 = 0
    cdef int i, j, k, av, sq_v
    cdef const int8_t* l1_row

    for j in range(32):
        h1_acc[j] = w.l1_b[j]

    for i in range(256):
        av = _clamp_int(<int>acc_stm[i], 0, QA)
        if av != 0:
            sq_v = (av * av + 128) >> 8
            skip0 += sq_v * <int32_t>sk0[i]
            skip1 += sq_v * <int32_t>sk1[i]
            skip2 += sq_v * <int32_t>sk2[i]
            l1_row = w.l1_w + i * 32
            for j in range(32):
                h1_acc[j] += av * <int32_t>l1_row[j]

    for i in range(256):
        av = _clamp_int(<int>acc_nstm[i], 0, QA)
        if av != 0:
            sq_v = (av * av + 128) >> 8
            skip0 += sq_v * <int32_t>sk0[256 + i]
            skip1 += sq_v * <int32_t>sk1[256 + i]
            skip2 += sq_v * <int32_t>sk2[256 + i]
            l1_row = w.l1_w + (256 + i) * 32
            for j in range(32):
                h1_acc[j] += av * <int32_t>l1_row[j]

    cdef int32_t shifted
    for j in range(32):
        if h1_acc[j] <= 0:
            out.h1[j] = 0
        else:
            shifted = (h1_acc[j] + 32) >> 6
            out.h1[j] = 255 if shifted >= 255 else <int16_t>shifted

    # 3 WDL logits = SCReLU skip + head[0..2]
    cdef double wdl_logits[3]
    cdef int32_t skip_sums[3]
    skip_sums[0] = skip0
    skip_sums[1] = skip1
    skip_sums[2] = skip2
    cdef const int16_t* head_ptr
    cdef int32_t head_sum

    for k in range(3):
        head_ptr = w.head_w + (b * 5 + k) * 32
        head_sum = w.head_b[b * 5 + k]
        for j in range(32):
            head_sum += <int32_t>out.h1[j] * <int32_t>head_ptr[j]
        wdl_logits[k] = (<double>skip_sums[k] / 130050.0) + (<double>head_sum / 130560.0)

    cdef double max_l = wdl_logits[0]
    if wdl_logits[1] > max_l:
        max_l = wdl_logits[1]
    if wdl_logits[2] > max_l:
        max_l = wdl_logits[2]

    cdef double ew = c_exp(wdl_logits[0] - max_l)
    cdef double ed = c_exp(wdl_logits[1] - max_l)
    cdef double el = c_exp(wdl_logits[2] - max_l)
    cdef double inv_s = 1.0 / (ew + ed + el)
    out.p_win = ew * inv_s
    out.p_draw = ed * inv_s
    out.p_loss = el * inv_s

    cdef double expected = _clamp_double(out.p_win + 0.5 * out.p_draw, 1e-4, 1.0 - 1e-4)
    out.v_true = _clamp_int(<int>c_round(400.0 * c_log(expected / (1.0 - expected))), -2500, 2500)

    cdef double z_cliff, sig_cliff, z_mirage
    if compute_aux:
        # Head 3: sigma_cliff in [0, 600]
        head_ptr = w.head_w + (b * 5 + 3) * 32
        head_sum = w.head_b[b * 5 + 3]
        for j in range(32):
            head_sum += <int32_t>out.h1[j] * <int32_t>head_ptr[j]
        z_cliff = _clamp_double(<double>head_sum / 130560.0, -20.0, 20.0)
        sig_cliff = 1.0 / (1.0 + c_exp(-z_cliff))
        out.sigma_cliff = _clamp_int(<int>c_round(600.0 * sig_cliff), 0, 600)

        # Head 4: delta_mirage in [-400, 400]
        head_ptr = w.head_w + (b * 5 + 4) * 32
        head_sum = w.head_b[b * 5 + 4]
        for j in range(32):
            head_sum += <int32_t>out.h1[j] * <int32_t>head_ptr[j]
        z_mirage = _clamp_double(<double>head_sum / 130560.0, -20.0, 20.0)
        out.delta_mirage = _clamp_int(<int>c_round(400.0 * c_tanh(z_mirage)), -400, 400)
    else:
        out.sigma_cliff = 80
        out.delta_mirage = 0

    if compute_policy:
        nnue_eval_policy(w, out.h1, out.from_scores, out.to_scores)


cdef Py_ssize_t _copy_i16(int16_t* dst, bytes data, Py_ssize_t off, Py_ssize_t count):
    cdef Py_ssize_t nbytes = count * 2
    arr = array.array("h")
    arr.frombytes(data[off : off + nbytes])
    if sys.byteorder != "little":
        arr.byteswap()
    cdef const int16_t[:] mv = arr
    memcpy(dst, &mv[0], nbytes)
    return off + nbytes


cdef Py_ssize_t _copy_i8(int8_t* dst, bytes data, Py_ssize_t off, Py_ssize_t count):
    cdef Py_ssize_t nbytes = count
    cdef const uint8_t[:] mv = data[off : off + nbytes]
    memcpy(dst, &mv[0], nbytes)
    return off + nbytes


cdef Py_ssize_t _copy_i32(int32_t* dst, bytes data, Py_ssize_t off, Py_ssize_t count):
    cdef Py_ssize_t nbytes = count * 4
    arr = array.array("i")
    arr.frombytes(data[off : off + nbytes])
    if sys.byteorder != "little":
        arr.byteswap()
    cdef const int32_t[:] mv = arr
    memcpy(dst, &mv[0], nbytes)
    return off + nbytes


cdef void _load_weights_from_bytes(NnueWeights* w, bytes data) except *:
    if len(data) < 32:
        raise ValueError(f"Weight file too small (size {len(data)} < 32 bytes)")
    magic, version, small_hl, big_buckets, big_hl, l1_size, out_buckets, flags = struct.unpack_from("<4s7I", data, 0)
    if magic != b"CFSH":
        raise ValueError(f"Invalid weight file magic: {magic!r} (expected b'CFSH')")
    if version != 1:
        raise ValueError(f"Unsupported CFSH weight version: {version}")
    if (small_hl, big_buckets, big_hl, l1_size, out_buckets) != (64, 8, 256, 32, 8):
        raise ValueError(
            f"Incompatible CFSH dimensions: {(small_hl, big_buckets, big_hl, l1_size, out_buckets)}"
        )
    if len(data) != EXPECTED_FILE_BYTES:
        raise ValueError(f"Unexpected CFSH file size {len(data)} (expected {EXPECTED_FILE_BYTES})")

    _alloc_weights(w)
    cdef Py_ssize_t off = 32
    off = _copy_i16(w.small_ft_w, data, off, 768 * 64)
    off = _copy_i16(w.small_ft_b, data, off, 64)
    off = _copy_i16(w.small_out_w, data, off, 8 * 128)
    off = _copy_i32(w.small_out_b, data, off, 8)
    off = _copy_i16(w.big_ft_w, data, off, 6144 * 256)
    off = _copy_i16(w.big_ft_b, data, off, 256)
    off = _copy_i8(w.l1_w, data, off, 512 * 32)
    off = _copy_i32(w.l1_b, data, off, 32)
    off = _copy_i16(w.wdl_skip_w, data, off, 8 * 3 * 512)
    off = _copy_i16(w.head_w, data, off, 8 * 5 * 32)
    off = _copy_i32(w.head_b, data, off, 8 * 5)
    off = _copy_i16(w.pol_from_w, data, off, 32 * 64)
    off = _copy_i32(w.pol_from_b, data, off, 64)
    off = _copy_i16(w.pol_to_w, data, off, 32 * 64)
    off = _copy_i32(w.pol_to_b, data, off, 64)


def default_weights_path() -> Path:
    return Path(__file__).resolve().parents[1] / "weights" / "catfish-net.bin"


cdef class NnueNetwork:
    """Thread-safe shared holder for Catfish quantized Dual-NNUE weights."""

    def __cinit__(self):
        nnue_weights_init(&self.weights)

    def __dealloc__(self):
        nnue_weights_free(&self.weights)

    @property
    def small_hl(self) -> int:
        return SMALL_HL

    @property
    def big_hl(self) -> int:
        return BIG_HL

    @property
    def big_buckets(self) -> int:
        return BIG_K_BUCKETS

    @property
    def is_loaded(self) -> bool:
        return bool(self.weights.loaded)

    @classmethod
    def from_file(cls, str path) -> NnueNetwork:
        data = Path(path).read_bytes()
        obj = cls()
        _load_weights_from_bytes(&(<NnueNetwork>obj).weights, data)
        return obj

    @classmethod
    def from_bytes(cls, bytes data) -> NnueNetwork:
        obj = cls()
        _load_weights_from_bytes(&(<NnueNetwork>obj).weights, data)
        return obj

    @classmethod
    def empty_for_testing(cls) -> NnueNetwork:
        """Allocate zeroed weights for unit tests that only exercise search plumbing."""
        obj = cls()
        _alloc_weights(&(<NnueNetwork>obj).weights)
        return obj

    def eval_fen(self, str fen, bint include_policy=False) -> dict:
        cdef Position pos
        cdef NnueState st
        cdef BigEvalResult res
        pos_set_fen(&pos, fen.encode("ascii"))
        nnue_state_init(&st)
        try:
            nnue_refresh_root(&st, &self.weights, &pos)
            small_cp = nnue_eval_small(&st, &self.weights, &pos, 0)
            nnue_eval_big(&st, &self.weights, &pos, 0, True, include_policy, &res)
            out = {
                "small_cp": int(small_cp),
                "v_true": int(res.v_true),
                "sigma_cliff": int(res.sigma_cliff),
                "delta_mirage": int(res.delta_mirage),
                "p_win": float(res.p_win),
                "p_draw": float(res.p_draw),
                "p_loss": float(res.p_loss),
                "stm_mirror": int(res.stm_mirror),
            }
            if include_policy:
                out["from_scores"] = [int(res.from_scores[i]) for i in range(64)]
                out["to_scores"] = [int(res.to_scores[i]) for i in range(64)]
            return out
        finally:
            nnue_state_free(&st)

    def verify_incremental_sequence(self, str start_fen, list moves) -> bool:
        """Check that incremental accumulator updates + Finny refreshes match full refresh bit-for-bit."""
        cdef Position pos
        cdef NnueState inc_st
        cdef NnueState full_st
        cdef uint32_t legal[256]
        cdef uint32_t hist_moves[256]
        cdef int ply = 0
        cdef int n, i, inc_small, full_small
        cdef BigEvalResult inc_big, full_big
        cdef uint32_t chosen

        pos_set_fen(&pos, start_fen.encode("ascii"))
        nnue_state_init(&inc_st)
        nnue_state_init(&full_st)
        try:
            nnue_refresh_root(&inc_st, &self.weights, &pos)
            for uci in moves:
                if uci == "0000":
                    nnue_record_null(&inc_st, ply)
                    make_null_move(&pos)
                    hist_moves[ply] = 0
                    ply += 1
                else:
                    n = generate_legal_moves(&pos, legal)
                    chosen = 0
                    for i in range(n):
                        if move_to_uci(legal[i]) == uci:
                            chosen = legal[i]
                            break
                    if chosen == 0:
                        raise ValueError(f"Illegal move '{uci}' in verify_incremental_sequence")
                    nnue_record_move(&inc_st, pos.side, chosen, ply)
                    if not make_move(&pos, chosen):
                        raise ValueError(f"Failed make_move for '{uci}'")
                    hist_moves[ply] = chosen
                    ply += 1

                inc_small = nnue_eval_small(&inc_st, &self.weights, &pos, ply)
                nnue_eval_big(&inc_st, &self.weights, &pos, ply, True, True, &inc_big)

                nnue_state_reset(&full_st)
                nnue_refresh_root(&full_st, &self.weights, &pos)
                full_small = nnue_eval_small(&full_st, &self.weights, &pos, 0)
                nnue_eval_big(&full_st, &self.weights, &pos, 0, True, True, &full_big)

                if inc_small != full_small:
                    return False
                if (
                    inc_big.v_true != full_big.v_true
                    or inc_big.sigma_cliff != full_big.sigma_cliff
                    or inc_big.delta_mirage != full_big.delta_mirage
                ):
                    return False
                for i in range(64):
                    if inc_big.from_scores[i] != full_big.from_scores[i]:
                        return False
                    if inc_big.to_scores[i] != full_big.to_scores[i]:
                        return False

            # Also verify unmake_null / unmake_move doesn't corrupt ancestor accumulators
            while ply > 0:
                ply -= 1
                if hist_moves[ply] == 0:
                    unmake_null_move(&pos)
                else:
                    unmake_move(&pos, hist_moves[ply])
                inc_small = nnue_eval_small(&inc_st, &self.weights, &pos, ply)
                nnue_eval_big(&inc_st, &self.weights, &pos, ply, True, True, &inc_big)

                nnue_state_reset(&full_st)
                nnue_refresh_root(&full_st, &self.weights, &pos)
                full_small = nnue_eval_small(&full_st, &self.weights, &pos, 0)
                nnue_eval_big(&full_st, &self.weights, &pos, 0, True, True, &full_big)
                if inc_small != full_small or inc_big.v_true != full_big.v_true:
                    return False
            return True
        finally:
            nnue_state_free(&inc_st)
            nnue_state_free(&full_st)
