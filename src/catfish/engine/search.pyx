# cython: language_level=3, boundscheck=False, wraparound=False, cdivision=True
from libc.math cimport log as c_log, round as c_round
from libc.stdint cimport int16_t, int32_t, int64_t, uint8_t, uint16_t, uint32_t, uint64_t
from libc.stdlib cimport calloc, free
from libc.string cimport memcpy, memset
from posix.time cimport CLOCK_MONOTONIC, clock_gettime, timespec

import threading

from cesso.engine.attacks cimport (
    WHITE, BLACK, PAWN, KNIGHT, BISHOP, ROOK, QUEEN, KING, NO_PIECE,
    PAWN_ATTACKS, KNIGHT_ATTACKS, KING_ATTACKS, BETWEEN_BB, LINE_BB, PASSED_MASK,
    ensure_initialized, popcount64, lsb64, pop_lsb64,
    rook_attacks, bishop_attacks,
)
from cesso.engine.position cimport (
    Position, MAX_PLY, MAX_MOVES, MOVE_NONE, NO_PIECE_MB,
    FLAG_EP, FLAG_CASTLE,
    move_from, move_to, move_promo, move_flag, move_piece, move_captured, move_is_tactical,
    in_check, is_square_attacked, has_non_pawn_material,
    is_repetition, is_insufficient_material,
    pos_init_start, pos_set_fen,
    make_move, unmake_move, make_null_move, unmake_null_move,
    generate_pseudo_moves, generate_pseudo_tactical, generate_legal_moves,
)
from cesso.engine.position import move_to_uci
from catfish.engine.nnue cimport (
    NnueWeights, NnueState, BigEvalResult, NnueNetwork,
    nnue_state_init, nnue_state_free,
    nnue_refresh_root, nnue_record_move, nnue_record_null,
    nnue_eval_small, nnue_eval_big, nnue_eval_policy,
)
from catfish.engine.nnue import default_weights_path

ensure_initialized()

cdef int PIECE_VALUES[7]
PIECE_VALUES[:] = [100, 320, 330, 500, 900, 20000, 0]

cdef int LMR_TABLE[64][64]

RISK_PRESETS = {
    "objective": 0,
    "disciplined_predator": 35,
    "chaos_gambler": 75,
}


cdef void _init_lmr() noexcept nogil:
    cdef int d, m
    for d in range(64):
        for m in range(64):
            if d >= 1 and m >= 1:
                LMR_TABLE[d][m] = <int>(0.55 + c_log(<double>d) * c_log(<double>m) / 2.15)
            else:
                LMR_TABLE[d][m] = 0


_init_lmr()


cdef inline int64_t now_ms() noexcept nogil:
    cdef timespec ts
    clock_gettime(CLOCK_MONOTONIC, &ts)
    return (<int64_t>ts.tv_sec) * 1000 + (<int64_t>ts.tv_nsec) // 1000000


cdef inline int _clamp_i(int x, int lo, int hi) noexcept nogil:
    if x < lo:
        return lo
    if x > hi:
        return hi
    return x


cdef inline int _rel_sq(int sq, int side, int mirror) noexcept nogil:
    cdef int r = (sq ^ 56) if side == BLACK else sq
    if mirror:
        r ^= 7
    return r


cdef inline int _phase(Position* pos) noexcept nogil:
    return (
        popcount64(pos.pieces[WHITE][KNIGHT] | pos.pieces[BLACK][KNIGHT])
        + popcount64(pos.pieces[WHITE][BISHOP] | pos.pieces[BLACK][BISHOP])
        + 2 * popcount64(pos.pieces[WHITE][ROOK] | pos.pieces[BLACK][ROOK])
        + 4 * popcount64(pos.pieces[WHITE][QUEEN] | pos.pieces[BLACK][QUEEN])
    )


cdef inline int _shape_practical_eval_c(
    int v_true,
    double p_draw,
    int sigma_cliff,
    int delta_mirage,
    int phase,
    int root_sign,
    int risk_level,
    bint enabled,
) noexcept nogil:
    if not enabled or risk_level <= 0 or phase < 10:
        return 0
    if v_true >= MATE_BOUND or v_true <= -MATE_BOUND:
        return 0

    cdef int v_for_root = v_true * root_sign
    cdef int mirage_for_root = delta_mirage * root_sign
    cdef int cap = <int>c_round(<double>risk_level * 0.40)
    if cap < 1:
        cap = 1
    cdef double risk_f = <double>risk_level / 100.0
    cdef double win_scale, raw, cliff_pen
    cdef int root_adj = 0

    if v_for_root >= 150:
        win_scale = (<double>(v_for_root - 150)) / 250.0
        if win_scale > 1.0:
            win_scale = 1.0
        cliff_pen = <double>sigma_cliff * 0.12
        if cliff_pen > 35.0:
            cliff_pen = 35.0
        root_adj = -<int>c_round(win_scale * risk_f * cliff_pen)
    elif v_for_root >= -200 and v_for_root <= 120:
        if mirage_for_root > 150:
            mirage_for_root = 150
        elif mirage_for_root < -150:
            mirage_for_root = -150
        raw = (
            (1.0 - p_draw) * (<double>sigma_cliff / 200.0) * 18.0
            + (<double>mirage_for_root) * 0.10
        ) * (<double>risk_level / 50.0)
        root_adj = _clamp_i(<int>c_round(raw), -cap, cap)
    elif v_for_root < -200:
        root_adj = <int>c_round(risk_f * (<double>sigma_cliff) * 0.06)
        if root_adj > cap // 2:
            root_adj = cap // 2
    else:
        # Transition band (120, 150): gentle zero-centered blend
        root_adj = 0

    return root_sign * root_adj


def shape_practical_eval(
    int v_true,
    double p_draw,
    int sigma_cliff,
    int delta_mirage,
    int phase,
    int root_sign,
    int risk_level,
    bint enabled=True,
) -> int:
    """Return signed practical eval adjustment (STM perspective) for testing and inspection."""
    return _shape_practical_eval_c(
        v_true, p_draw, sigma_cliff, delta_mirage, phase, root_sign, risk_level, enabled
    )


cdef void tt_init(TranspositionTable* tt, int mb) noexcept nogil:
    cdef uint64_t bytes_size = <uint64_t>mb * 1024ULL * 1024ULL
    cdef uint64_t n = 1024
    while (n * 2) * sizeof(TTEntry) <= bytes_size:
        n *= 2
    tt.entries = <TTEntry*>calloc(n, sizeof(TTEntry))
    tt.size = n
    tt.mask = n - 1
    tt.age = 0


cdef void tt_clear(TranspositionTable* tt) noexcept nogil:
    if tt.entries != NULL:
        memset(tt.entries, 0, tt.size * sizeof(TTEntry))
    tt.age = 0


cdef void tt_free(TranspositionTable* tt) noexcept nogil:
    if tt.entries != NULL:
        free(tt.entries)
        tt.entries = NULL
    tt.size = 0
    tt.mask = 0


cdef inline int score_to_tt(int score, int ply) noexcept nogil:
    if score >= MATE_BOUND:
        return score + ply
    if score <= -MATE_BOUND:
        return score - ply
    return score


cdef inline int score_from_tt(int score, int ply) noexcept nogil:
    if score >= MATE_BOUND:
        return score - ply
    if score <= -MATE_BOUND:
        return score + ply
    return score


cdef inline uint64_t _pack_tt(uint32_t move, int score, int depth, int bound, int age) noexcept nogil:
    cdef uint16_t sc16 = <uint16_t>(<int16_t>score)
    return (
        (<uint64_t>move)
        | ((<uint64_t>sc16) << 32)
        | ((<uint64_t>(depth & 0xFF)) << 48)
        | ((<uint64_t>(bound & 0x3)) << 56)
        | ((<uint64_t>(age & 0x3F)) << 58)
    )


cdef inline bint tt_probe(
    TranspositionTable* tt, uint64_t key,
    uint32_t* out_move, int* out_score, int* out_depth, int* out_bound
) noexcept nogil:
    cdef TTEntry entry = tt.entries[key & tt.mask]
    cdef uint64_t data = entry.data
    if (entry.key_xor_data ^ data) != key or data == 0:
        out_move[0] = MOVE_NONE
        return False
    out_move[0] = <uint32_t>(data & 0xFFFFFFFFULL)
    out_score[0] = <int>(<int16_t>((data >> 32) & 0xFFFFULL))
    out_depth[0] = <int>((data >> 48) & 0xFFULL)
    out_bound[0] = <int>((data >> 56) & 0x3ULL)
    return True


cdef inline void tt_store(
    TranspositionTable* tt, uint64_t key, uint32_t move, int score, int depth, int bound
) noexcept nogil:
    cdef uint64_t idx = key & tt.mask
    cdef TTEntry existing = tt.entries[idx]
    cdef uint64_t old_data = existing.data
    cdef uint64_t old_key = existing.key_xor_data ^ old_data
    cdef int old_depth = <int>((old_data >> 48) & 0xFFULL)
    cdef int old_age = <int>((old_data >> 58) & 0x3FULL)
    cdef uint32_t old_move = <uint32_t>(old_data & 0xFFFFFFFFULL)

    if old_data != 0:
        if depth == 0 and old_age == tt.age and old_depth > 0:
            return
        if old_key == key:
            if move == MOVE_NONE:
                move = old_move
            if bound != BOUND_EXACT and depth + 2 < old_depth and old_age == tt.age:
                return
        elif old_age == tt.age and old_depth > depth + 1:
            return

    cdef uint64_t new_data = _pack_tt(move, score, depth, bound, tt.age)
    tt.entries[idx].key_xor_data = key ^ new_data
    tt.entries[idx].data = new_data


cdef inline uint64_t _attackers_to(Position* pos, int sq, uint64_t occ) noexcept nogil:
    cdef uint64_t bishops = pos.pieces[WHITE][BISHOP] | pos.pieces[BLACK][BISHOP] | pos.pieces[WHITE][QUEEN] | pos.pieces[BLACK][QUEEN]
    cdef uint64_t rooks = pos.pieces[WHITE][ROOK] | pos.pieces[BLACK][ROOK] | pos.pieces[WHITE][QUEEN] | pos.pieces[BLACK][QUEEN]
    return (
        (PAWN_ATTACKS[BLACK][sq] & pos.pieces[WHITE][PAWN])
        | (PAWN_ATTACKS[WHITE][sq] & pos.pieces[BLACK][PAWN])
        | (KNIGHT_ATTACKS[sq] & (pos.pieces[WHITE][KNIGHT] | pos.pieces[BLACK][KNIGHT]))
        | (KING_ATTACKS[sq] & (pos.pieces[WHITE][KING] | pos.pieces[BLACK][KING]))
        | (bishop_attacks(sq, occ) & bishops)
        | (rook_attacks(sq, occ) & rooks)
    )


cdef bint see_ge(Position* pos, uint32_t m, int threshold) noexcept nogil:
    cdef int flag = move_flag(m)
    cdef int promo = move_promo(m)
    if flag != 0 and flag != FLAG_EP:
        return 0 >= threshold

    cdef int from_sq = move_from(m)
    cdef int to_sq = move_to(m)
    cdef int captured = move_captured(m)
    cdef int piece = move_piece(m)

    cdef int swap = PIECE_VALUES[captured] - threshold
    if promo != NO_PIECE:
        swap += PIECE_VALUES[promo] - PIECE_VALUES[PAWN]
    if swap < 0:
        return False

    cdef int next_victim = promo if promo != NO_PIECE else piece
    swap = PIECE_VALUES[next_victim] - swap
    if swap <= 0:
        return True

    cdef uint64_t occ = pos.all_occ ^ (1ULL << from_sq) ^ (1ULL << to_sq)
    if flag == FLAG_EP:
        occ ^= (1ULL << (to_sq - 8 if pos.side == WHITE else to_sq + 8))

    cdef uint64_t attackers = _attackers_to(pos, to_sq, occ) & occ
    cdef uint64_t diag_sliders = pos.pieces[WHITE][BISHOP] | pos.pieces[BLACK][BISHOP] | pos.pieces[WHITE][QUEEN] | pos.pieces[BLACK][QUEEN]
    cdef uint64_t ortho_sliders = pos.pieces[WHITE][ROOK] | pos.pieces[BLACK][ROOK] | pos.pieces[WHITE][QUEEN] | pos.pieces[BLACK][QUEEN]

    cdef int stm = pos.side ^ 1
    cdef int res = 1
    cdef uint64_t stm_atk, bb
    cdef int p

    while True:
        attackers &= occ
        stm_atk = attackers & pos.occ[stm]
        if stm_atk == 0:
            break

        next_victim = KING
        for p in range(6):
            bb = stm_atk & pos.pieces[stm][p]
            if bb != 0:
                next_victim = p
                occ ^= (1ULL << lsb64(bb))
                break

        if next_victim == PAWN or next_victim == BISHOP or next_victim == QUEEN:
            attackers |= bishop_attacks(to_sq, occ) & diag_sliders
        if next_victim == ROOK or next_victim == QUEEN:
            attackers |= rook_attacks(to_sq, occ) & ortho_sliders

        stm ^= 1
        res ^= 1
        swap = PIECE_VALUES[next_victim] - swap
        if swap <= 0:
            if next_victim == KING and (attackers & pos.occ[stm]) != 0:
                res ^= 1
            break

    return res != 0


cdef inline void _check_limits(SearchState* st) noexcept nogil:
    if st.stop_flag != NULL and st.stop_flag[0] != 0:
        st.timed_out = True
        return
    if st.ponder_flag != NULL and st.ponder_flag[0] != 0:
        return
    if st.node_limit > 0 and st.nodes >= st.node_limit:
        st.timed_out = True
        return
    if st.hard_deadline_ms > 0 and now_ms() >= st.hard_deadline_ms:
        st.timed_out = True


cdef inline int _draw_score(SearchState* st) noexcept nogil:
    cdef int c = st.cfg.contempt
    if c == 0:
        return 0
    cdef int phase = _phase(&st.pos)
    if phase > 24:
        phase = 24
    c = (c * phase) // 24
    if st.pos.side == st.root_side:
        return -c
    return c


cdef inline uint32_t _non_pawn_hash(Position* pos, int side) noexcept nogil:
    cdef uint64_t h = (
        pos.pieces[side][KNIGHT] * 0x9E3779B97F4A7C15ULL
        ^ pos.pieces[side][BISHOP] * 0xBF58476D1CE4E5B9ULL
        ^ pos.pieces[side][ROOK] * 0x94D049BB133111EBULL
        ^ pos.pieces[side][QUEEN] * 0xD6E8FEB86659FD93ULL
    )
    h ^= h >> 30
    h *= 0xBF58476D1CE4E5B9ULL
    h ^= h >> 27
    return <uint32_t>(h & 16383ULL)


cdef inline bint _is_direct_check(Position* pos, uint32_t m, int opp_ksq, uint64_t occ) noexcept nogil:
    cdef int to_sq = move_to(m)
    cdef int piece = move_piece(m)
    cdef uint64_t to_bb = 1ULL << to_sq
    if move_promo(m) != NO_PIECE:
        return True
    if piece == PAWN:
        return (PAWN_ATTACKS[pos.side ^ 1][opp_ksq] & to_bb) != 0
    elif piece == KNIGHT:
        return (KNIGHT_ATTACKS[opp_ksq] & to_bb) != 0
    elif piece == BISHOP:
        return (bishop_attacks(opp_ksq, occ) & to_bb) != 0
    elif piece == ROOK:
        return (rook_attacks(opp_ksq, occ) & to_bb) != 0
    elif piece == QUEEN:
        return ((bishop_attacks(opp_ksq, occ) | rook_attacks(opp_ksq, occ)) & to_bb) != 0
    return False


cdef inline uint64_t _dc_blockers(Position* pos, int opp_ksq, uint64_t occ) noexcept nogil:
    cdef int side = pos.side
    cdef uint64_t own_occ = pos.occ[side]
    cdef uint64_t snipers = (
        (bishop_attacks(opp_ksq, 0ULL) & (pos.pieces[side][BISHOP] | pos.pieces[side][QUEEN]))
        | (rook_attacks(opp_ksq, 0ULL) & (pos.pieces[side][ROOK] | pos.pieces[side][QUEEN]))
    )
    cdef uint64_t blockers = 0ULL
    cdef uint64_t between
    cdef int sq
    while snipers:
        sq = pop_lsb64(&snipers)
        between = BETWEEN_BB[sq][opp_ksq] & occ
        if between != 0ULL and (between & (between - 1ULL)) == 0ULL:
            blockers |= (between & own_occ)
    return blockers


cdef inline bint _is_exact_check(
    Position* pos, uint32_t m, int opp_ksq, uint64_t occ, uint64_t dc_blockers
) noexcept nogil:
    if _is_direct_check(pos, m, opp_ksq, occ):
        return True
    cdef int from_sq = move_from(m)
    if (dc_blockers & (1ULL << from_sq)) != 0ULL:
        if (LINE_BB[from_sq][opp_ksq] & (1ULL << move_to(m))) == 0ULL:
            return True
    return False


cdef inline bint _is_advanced_passed_push(Position* pos, uint32_t m) noexcept nogil:
    if move_piece(m) != PAWN:
        return False
    cdef int to_sq = move_to(m)
    cdef int rr = (to_sq >> 3) if pos.side == WHITE else (7 - (to_sq >> 3))
    if rr < 5:
        return False
    return (PASSED_MASK[pos.side][to_sq] & pos.pieces[pos.side ^ 1][PAWN]) == 0


cdef inline int _eval_node(
    SearchState* st,
    int ply,
    int alpha,
    int beta,
    int depth,
    bint pv_node,
    bint compute_policy,
    BigEvalResult* out_big,
    bint* out_used_big,
) noexcept nogil:
    cdef int small_sc, margin, root_sign, shaped, adj
    cdef int phase = _phase(&st.pos)
    cdef bint need_aux
    out_used_big[0] = False

    if st.mind_mode == 2:
        nnue_eval_big(&st.nnue, st.weights, &st.pos, ply, True, False, out_big)
        out_used_big[0] = True
        return _clamp_i(out_big.v_true - out_big.delta_mirage, -2500, 2500)

    if st.cfg.use_small_net and not pv_node and ply > 0 and depth <= 6:
        small_sc = nnue_eval_small(&st.nnue, st.weights, &st.pos, ply)
        margin = st.cfg.small_lazy_margin + (40 * depth if depth > 0 else 0)
        if small_sc >= beta + margin or small_sc <= alpha - margin:
            out_big.v_true = small_sc
            out_big.sigma_cliff = 80
            out_big.delta_mirage = 0
            out_big.p_draw = 0.5
            out_big.p_win = 0.25
            out_big.p_loss = 0.25
            return small_sc

    need_aux = (
        depth > 0
        and (st.cfg.use_volatility_search or (st.cfg.use_risk_inversion and st.cfg.risk_level > 0))
    ) or (st.mind_mode == 2)
    nnue_eval_big(&st.nnue, st.weights, &st.pos, ply, need_aux, False, out_big)
    out_used_big[0] = True
    root_sign = 1 if st.pos.side == st.root_side else -1
    adj = _shape_practical_eval_c(
        out_big.v_true,
        out_big.p_draw,
        out_big.sigma_cliff,
        out_big.delta_mirage,
        phase,
        root_sign,
        st.cfg.risk_level,
        st.cfg.use_risk_inversion,
    )
    shaped = _clamp_i(out_big.v_true + adj, -2500, 2500)
    return shaped


cdef void _score_moves(
    SearchState* st,
    uint32_t* moves,
    int* scores,
    int n,
    uint32_t tt_move,
    int ply,
    bint is_qsearch,
    bint has_policy,
    const BigEvalResult* big_res,
) noexcept nogil:
    cdef int i, piece, cap, promo, from_sq, to_sq, sc, rf, rt
    cdef uint32_t m, cm = MOVE_NONE
    cdef int prev_p = st.prev_piece[ply] if ply > 0 else NO_PIECE
    cdef int prev_to = move_to(st.prev_move[ply]) if (ply > 0 and st.prev_move[ply] != MOVE_NONE) else -1
    cdef int prev2_p = st.prev_piece[ply - 1] if ply > 1 else NO_PIECE
    cdef int prev2_to = move_to(st.prev_move[ply - 1]) if (ply > 1 and st.prev_move[ply - 1] != MOVE_NONE) else -1
    cdef int stm = st.pos.side
    cdef int stm_mirror = big_res.stm_mirror if has_policy else 0

    if not is_qsearch and prev_to >= 0 and prev_p < 6:
        cm = st.countermoves[prev_p][prev_to]

    for i in range(n):
        m = moves[i]
        if m == tt_move:
            scores[i] = 10000000
            continue
        cap = move_captured(m)
        promo = move_promo(m)
        piece = move_piece(m)
        from_sq = move_from(m)
        to_sq = move_to(m)

        if cap != NO_PIECE or promo == QUEEN:
            sc = PIECE_VALUES[cap] * 16 - PIECE_VALUES[piece]
            if promo != NO_PIECE:
                sc += PIECE_VALUES[promo] * 16
            if cap < 6:
                sc += st.caphist[piece][to_sq][cap] // 32
            if see_ge(&st.pos, m, 0):
                scores[i] = 1000000 + sc
            else:
                scores[i] = -1000000 + sc
        elif promo != NO_PIECE:
            scores[i] = -500000 + PIECE_VALUES[promo]
        elif not is_qsearch:
            if m == st.killers[ply][0]:
                scores[i] = 900000
            elif m == st.killers[ply][1]:
                scores[i] = 850000
            elif m == cm:
                scores[i] = 800000
            else:
                sc = st.history[stm][from_sq][to_sq]
                if prev_to >= 0 and prev_p < 6:
                    sc += st.conthist[prev_p][prev_to][piece][to_sq]
                if prev2_to >= 0 and prev2_p < 6:
                    sc += st.conthist2[prev2_p][prev2_to][piece][to_sq]
                if has_policy:
                    rf = _rel_sq(from_sq, stm, stm_mirror)
                    rt = _rel_sq(to_sq, stm, stm_mirror)
                    sc += _clamp_i(<int>big_res.from_scores[rf] + <int>big_res.to_scores[rt], -600, 600)
                scores[i] = sc
        else:
            scores[i] = 50000


cdef inline void _pick_best(uint32_t* moves, int* scores, int n, int idx) noexcept nogil:
    cdef int best_i = idx
    cdef int best_s = scores[idx]
    cdef int j
    for j in range(idx + 1, n):
        if scores[j] > best_s:
            best_s = scores[j]
            best_i = j
    if best_i != idx:
        moves[idx], moves[best_i] = moves[best_i], moves[idx]
        scores[idx], scores[best_i] = scores[best_i], scores[idx]


cdef int _qsearch(SearchState* st, int alpha, int beta, int ply, int qply) noexcept nogil:
    st.nodes += 1
    if (st.nodes & 2047) == 0 or (st.node_limit > 0 and st.nodes >= st.node_limit):
        _check_limits(st)
    if st.timed_out:
        return 0

    if ply > st.seldepth:
        st.seldepth = ply

    cdef BigEvalResult big_res
    cdef bint used_big = False
    if ply >= MAX_PLY - 1:
        return _eval_node(st, ply, alpha, beta, 0, True, False, &big_res, &used_big)

    cdef bint pv_node = (beta - alpha) > 1
    cdef int orig_alpha = alpha
    cdef uint32_t tt_move = MOVE_NONE
    cdef int tt_score = 0
    cdef int tt_depth = 0
    cdef int tt_bound = BOUND_NONE
    cdef bint tt_hit = False
    if st.mind_mode == 0:
        tt_hit = tt_probe(st.tt, st.pos.hash, &tt_move, &tt_score, &tt_depth, &tt_bound)
        if tt_hit:
            tt_score = score_from_tt(tt_score, ply)
            if not pv_node:
                if tt_bound == BOUND_EXACT:
                    return tt_score
                if tt_bound == BOUND_LOWER and tt_score >= beta:
                    return tt_score
                if tt_bound == BOUND_UPPER and tt_score <= alpha:
                    return tt_score

    cdef bint in_ck = in_check(&st.pos)
    cdef int stand_pat = 0
    cdef int best_score = -INF_SCORE
    if not in_ck:
        stand_pat = _eval_node(st, ply, alpha, beta, 0, pv_node, False, &big_res, &used_big)
        if tt_hit and st.mind_mode == 0 and tt_score > -MATE_BOUND and tt_score < MATE_BOUND:
            if (
                tt_bound == BOUND_EXACT
                or (tt_bound == BOUND_LOWER and tt_score > stand_pat)
                or (tt_bound == BOUND_UPPER and tt_score < stand_pat)
            ):
                stand_pat = tt_score
        if stand_pat >= beta:
            return stand_pat
        best_score = stand_pat
        if stand_pat > alpha:
            alpha = stand_pat

    cdef uint32_t moves[256]
    cdef int scores[256]
    cdef bint gen_qchecks = (not in_ck and qply == 0 and (pv_node or stand_pat + 150 >= alpha))
    cdef int n = generate_pseudo_moves(&st.pos, moves) if (in_ck or gen_qchecks) else generate_pseudo_tactical(&st.pos, moves)
    cdef uint64_t opp_kbb = st.pos.pieces[st.pos.side ^ 1][KING]
    cdef int opp_ksq = lsb64(opp_kbb) if opp_kbb else 0
    cdef uint64_t all_occ = st.pos.all_occ
    cdef uint64_t q_dc = 0ULL
    cdef int n_filtered = n
    cdef int k
    if gen_qchecks:
        q_dc = _dc_blockers(&st.pos, opp_ksq, all_occ)
        n_filtered = 0
        for k in range(n):
            if move_is_tactical(moves[k]) or _is_exact_check(&st.pos, moves[k], opp_ksq, all_occ, q_dc):
                moves[n_filtered] = moves[k]
                n_filtered += 1
        n = n_filtered
    _score_moves(st, moves, scores, n, tt_move, ply, True, False, &big_res)

    cdef int legal_count = 0
    cdef int i, sc, promo
    cdef uint32_t m, best_move = MOVE_NONE
    cdef bint is_tac, gives_ck

    for i in range(n):
        _pick_best(moves, scores, n, i)
        m = moves[i]
        promo = move_promo(m)
        is_tac = move_is_tactical(m)
        if not in_ck:
            if not is_tac:
                if not see_ge(&st.pos, m, 0):
                    continue
            else:
                if scores[i] < 0 and m != tt_move:
                    continue
                if promo == NO_PIECE and stand_pat + PIECE_VALUES[move_captured(m)] + 220 < alpha:
                    continue

        nnue_record_move(&st.nnue, st.pos.side, m, ply)
        if not make_move(&st.pos, m):
            continue
        if not in_ck and not is_tac:
            gives_ck = in_check(&st.pos)
            if not gives_ck:
                unmake_move(&st.pos, m)
                continue
        legal_count += 1
        sc = -_qsearch(st, -beta, -alpha, ply + 1, qply + 1)
        unmake_move(&st.pos, m)

        if st.timed_out:
            return 0
        if sc > best_score:
            best_score = sc
            best_move = m
        if sc >= beta:
            if st.mind_mode == 0:
                tt_store(st.tt, st.pos.hash, best_move, score_to_tt(best_score, ply), 0, BOUND_LOWER)
            return sc
        if sc > alpha:
            alpha = sc

    if in_ck and legal_count == 0:
        return -MATE_SCORE + ply
    if st.mind_mode == 0:
        tt_store(
            st.tt,
            st.pos.hash,
            best_move,
            score_to_tt(best_score, ply),
            0,
            BOUND_EXACT if best_score > orig_alpha else BOUND_UPPER,
        )
    return alpha


cdef int _negamax(
    SearchState* st, int depth, int alpha, int beta, int ply, bint allow_null, bint cut_node
) noexcept nogil:
    st.pv_len[ply] = 0
    st.nodes += 1
    if (st.nodes & 2047) == 0 or (st.node_limit > 0 and st.nodes >= st.node_limit):
        _check_limits(st)
    if st.timed_out:
        return 0

    if ply > st.seldepth:
        st.seldepth = ply

    cdef bint root_node = (ply == 0)
    cdef bint pv_node = (beta - alpha) > 1
    cdef bint in_ck = in_check(&st.pos)

    cdef uint32_t legal_chk[256]
    if not root_node:
        if is_insufficient_material(&st.pos):
            return 0
        if is_repetition(&st.pos, 2):
            return _draw_score(st)
        if st.pos.halfmove >= 100:
            if in_ck and generate_legal_moves(&st.pos, legal_chk) == 0:
                return -MATE_SCORE + ply
            return _draw_score(st)

        if alpha < -MATE_SCORE + ply:
            alpha = -MATE_SCORE + ply
        if beta > MATE_SCORE - ply - 1:
            beta = MATE_SCORE - ply - 1
        if alpha >= beta:
            return alpha

    cdef BigEvalResult big_res
    cdef bint used_big = False
    if ply >= MAX_PLY - 1:
        return _eval_node(st, ply, alpha, beta, 0, True, False, &big_res, &used_big)

    if depth <= 0:
        return _qsearch(st, alpha, beta, ply, 0)

    cdef uint32_t tt_move = MOVE_NONE
    cdef int tt_score = 0
    cdef int tt_depth = 0
    cdef int tt_bound = BOUND_NONE
    cdef uint32_t excluded = st.excluded_move[ply]
    cdef bint tt_hit = False
    if excluded == MOVE_NONE and st.mind_mode == 0:
        tt_hit = tt_probe(st.tt, st.pos.hash, &tt_move, &tt_score, &tt_depth, &tt_bound)
        if tt_hit:
            tt_score = score_from_tt(tt_score, ply)
            if not root_node and not pv_node and tt_depth >= depth:
                if tt_bound == BOUND_EXACT:
                    return tt_score
                if tt_bound == BOUND_LOWER and tt_score >= beta:
                    return tt_score
                if tt_bound == BOUND_UPPER and tt_score <= alpha:
                    return tt_score

    cdef bint want_policy = (st.cfg.use_quiet_intuition and depth >= 6 and st.mind_mode == 0)
    cdef int eval_score = 0
    cdef int uncorr_eval = 0
    cdef int corr_idx = <int>(st.pos.pawn_hash & 16383ULL)
    cdef uint32_t npw_idx = _non_pawn_hash(&st.pos, WHITE)
    cdef uint32_t npb_idx = _non_pawn_hash(&st.pos, BLACK)
    cdef int corr_adj
    cdef bint improving = False
    cdef int sigma_cliff = 80
    cdef double p_draw = 0.5
    cdef bint has_policy = False

    if not in_ck:
        uncorr_eval = _eval_node(
            st, ply, alpha, beta, depth, pv_node or root_node, want_policy, &big_res, &used_big
        )
        if used_big:
            sigma_cliff = big_res.sigma_cliff
            p_draw = big_res.p_draw
            has_policy = want_policy
        if root_node and used_big:
            st.root_cliff = big_res.sigma_cliff
            st.root_p_draw = big_res.p_draw

    if not in_ck:
        eval_score = uncorr_eval
        if st.mind_mode == 0:
            corr_adj = (
                (st.pawn_corr[st.pos.side][corr_idx] // 32)
                + (st.np_corr[st.pos.side][0][npw_idx] // 48)
                + (st.np_corr[st.pos.side][1][npb_idx] // 48)
            )
            corr_adj = _clamp_i(corr_adj, -200, 200)
            eval_score += corr_adj
            if tt_hit and tt_score > -MATE_BOUND and tt_score < MATE_BOUND:
                if (
                    tt_bound == BOUND_EXACT
                    or (tt_bound == BOUND_LOWER and tt_score > eval_score)
                    or (tt_bound == BOUND_UPPER and tt_score < eval_score)
                ):
                    eval_score = tt_score
        st.static_eval[ply] = eval_score
        st.node_cliff[ply] = sigma_cliff
        if ply >= 2 and st.static_eval[ply - 2] != INF_SCORE:
            improving = eval_score > st.static_eval[ply - 2]
    else:
        st.static_eval[ply] = INF_SCORE
        st.node_cliff[ply] = 160

    # Reverse Futility Pruning (RFP)
    if not root_node and not pv_node and not in_ck and excluded == MOVE_NONE and depth <= 7:
        if has_non_pawn_material(&st.pos, st.pos.side):
            if eval_score - 85 * (depth - (1 if improving else 0)) >= beta:
                return eval_score

    # Razoring
    cdef int razor_sc
    if not root_node and not pv_node and not in_ck and excluded == MOVE_NONE and depth <= 2:
        if eval_score + 200 * depth <= alpha:
            razor_sc = _qsearch(st, alpha, beta, ply, 0)
            if st.timed_out:
                return 0
            if razor_sc <= alpha:
                return razor_sc

    # Null Move Pruning (NMP)
    cdef int null_r, null_sc, ver_sc, nmp_diff
    if not root_node and not pv_node and not in_ck and excluded == MOVE_NONE and allow_null and depth >= 3:
        if has_non_pawn_material(&st.pos, st.pos.side) and eval_score >= beta:
            nmp_diff = _clamp_i((eval_score - beta) // 200, 0, 3)
            null_r = 3 + depth // 3 + nmp_diff
            if null_r > depth - 1:
                null_r = depth - 1
            nnue_record_null(&st.nnue, ply)
            make_null_move(&st.pos)
            st.prev_move[ply + 1] = MOVE_NONE
            st.prev_piece[ply + 1] = NO_PIECE
            st.excluded_move[ply + 1] = MOVE_NONE
            null_sc = -_negamax(st, depth - 1 - null_r, -beta, -beta + 1, ply + 1, False, not cut_node)
            unmake_null_move(&st.pos)
            if st.timed_out:
                return 0
            if null_sc >= beta:
                if null_sc >= MATE_BOUND:
                    null_sc = beta
                if depth >= 10:
                    ver_sc = _negamax(st, depth - 1 - null_r, beta - 1, beta, ply, False, False)
                    if st.timed_out:
                        return 0
                    if ver_sc >= beta:
                        return null_sc
                else:
                    return null_sc

    # ProbCut
    cdef uint32_t pc_moves[256]
    cdef int pc_scores[256]
    cdef int pc_n, pc_i, pc_sc, prob_beta
    cdef uint32_t pc_m
    if (
        not root_node
        and not pv_node
        and not in_ck
        and excluded == MOVE_NONE
        and depth >= 5
        and beta > -MATE_BOUND
        and beta < MATE_BOUND
    ):
        prob_beta = beta + 180
        if eval_score < prob_beta and prob_beta < MATE_BOUND and not (tt_hit and tt_depth >= depth - 3 and tt_score < prob_beta):
            pc_n = generate_pseudo_tactical(&st.pos, pc_moves)
            _score_moves(st, pc_moves, pc_scores, pc_n, MOVE_NONE, ply, True, False, &big_res)
            for pc_i in range(pc_n):
                _pick_best(pc_moves, pc_scores, pc_n, pc_i)
                if pc_scores[pc_i] < 1000000:
                    break
                pc_m = pc_moves[pc_i]
                if not see_ge(&st.pos, pc_m, prob_beta - eval_score):
                    continue
                nnue_record_move(&st.nnue, st.pos.side, pc_m, ply)
                if not make_move(&st.pos, pc_m):
                    continue
                st.prev_move[ply + 1] = pc_m
                st.prev_piece[ply + 1] = move_piece(pc_m)
                st.excluded_move[ply + 1] = MOVE_NONE
                pc_sc = -_qsearch(st, -prob_beta, -prob_beta + 1, ply + 1, 0)
                if pc_sc >= prob_beta and not st.timed_out:
                    pc_sc = -_negamax(st, depth - 4, -prob_beta, -prob_beta + 1, ply + 1, True, not cut_node)
                unmake_move(&st.pos, pc_m)
                if st.timed_out:
                    return 0
                if pc_sc >= prob_beta:
                    if st.mind_mode == 0:
                        tt_store(st.tt, st.pos.hash, pc_m, score_to_tt(pc_sc, ply), depth - 3, BOUND_LOWER)
                    return pc_sc

    # IIR
    if depth >= 4 and (tt_move == MOVE_NONE or tt_depth == 0) and excluded == MOVE_NONE:
        depth -= 1

    if has_policy and depth >= 6:
        nnue_eval_policy(st.weights, big_res.h1, big_res.from_scores, big_res.to_scores)
    else:
        has_policy = False

    # Move generation & ordering
    cdef uint32_t moves[256]
    cdef int scores[256]
    cdef int n = generate_pseudo_moves(&st.pos, moves)
    _score_moves(st, moves, scores, n, tt_move, ply, False, has_policy, &big_res)

    cdef int orig_alpha = alpha
    cdef int best_score = -INF_SCORE
    cdef uint32_t best_move = MOVE_NONE
    cdef int legal_count = 0
    cdef uint32_t quiets[64]
    cdef int n_quiets = 0
    cdef uint32_t tacticals[64]
    cdef int n_tacticals = 0
    cdef int i, j, sc, new_depth, ext, r, lmp_limit, bonus, hist_adj, s_beta, s_depth, s_sc
    cdef uint32_t m, qm, cm = MOVE_NONE
    cdef bint is_tactical, gives_check, is_killer, pot_chk, in_kzone, is_passed_push, did_vol_ext
    cdef int prev_p = st.prev_piece[ply] if ply > 0 else NO_PIECE
    cdef int prev_to = move_to(st.prev_move[ply]) if (ply > 0 and st.prev_move[ply] != MOVE_NONE) else -1
    cdef int prev2_p = st.prev_piece[ply - 1] if ply > 1 else NO_PIECE
    cdef int prev2_to = move_to(st.prev_move[ply - 1]) if (ply > 1 and st.prev_move[ply - 1] != MOVE_NONE) else -1
    if prev_to >= 0 and prev_p < 6:
        cm = st.countermoves[prev_p][prev_to]
    cdef uint64_t opp_kbb = st.pos.pieces[st.pos.side ^ 1][KING]
    cdef int opp_ksq = lsb64(opp_kbb) if opp_kbb else 0
    cdef uint64_t opp_kzone = KING_ATTACKS[opp_ksq] | (1ULL << opp_ksq)
    if st.pos.side == WHITE and (opp_ksq >> 3) > 0:
        opp_kzone |= KING_ATTACKS[opp_ksq - 8]
    elif st.pos.side == BLACK and (opp_ksq >> 3) < 7:
        opp_kzone |= KING_ATTACKS[opp_ksq + 8]
    cdef uint64_t all_occ = st.pos.all_occ
    cdef uint64_t dc_blockers = (
        _dc_blockers(&st.pos, opp_ksq, all_occ)
        if (not root_node and not pv_node and not in_ck and depth <= 6)
        else 0ULL
    )
    cdef int cap_p, mv_p, mv_to, q_hist, target_err, old_c, new_c, corr_w, pol_sc, rf, rt
    cdef int pre_stm = st.pos.side
    cdef int stm_mirror = big_res.stm_mirror if has_policy else 0
    cdef uint64_t mv_start_nodes = 0
    cdef bint tt_capture = (tt_move != MOVE_NONE and move_is_tactical(tt_move))

    for i in range(n):
        _pick_best(moves, scores, n, i)
        m = moves[i]
        if m == excluded:
            continue
        is_tactical = move_is_tactical(m)
        is_killer = (m == st.killers[ply][0] or m == st.killers[ply][1])
        in_kzone = ((1ULL << move_to(m)) & opp_kzone) != 0
        is_passed_push = _is_advanced_passed_push(&st.pos, m) if not is_tactical else False

        if not root_node and not pv_node and not in_ck and legal_count > 0 and best_score > -MATE_BOUND:
            pot_chk = _is_exact_check(&st.pos, m, opp_ksq, all_occ, dc_blockers)
            if not pot_chk and not is_passed_push:
                if not is_tactical:
                    if depth <= 4:
                        lmp_limit = (3 + depth * depth) // (1 if improving else 2)
                        if legal_count >= lmp_limit:
                            continue
                    if depth <= 6 and eval_score + 105 * depth <= alpha:
                        continue
                    if depth <= 6 and not see_ge(&st.pos, m, -20 * depth * depth):
                        continue
                    if depth <= 3 and not is_killer and m != cm:
                        mv_p = move_piece(m)
                        mv_to = move_to(m)
                        q_hist = st.history[pre_stm][move_from(m)][mv_to]
                        if prev_to >= 0 and prev_p < 6:
                            q_hist += st.conthist[prev_p][prev_to][mv_p][mv_to]
                        if prev2_to >= 0 and prev2_p < 6:
                            q_hist += st.conthist2[prev2_p][prev2_to][mv_p][mv_to]
                        if q_hist < -3000 * depth:
                            continue
                elif depth <= 4 and move_promo(m) == NO_PIECE:
                    if in_kzone:
                        if not see_ge(&st.pos, m, -250):
                            continue
                    elif not see_ge(&st.pos, m, -80 * depth):
                        continue

        # Singular extension
        ext = 0
        if (
            not root_node
            and st.mind_mode == 0
            and m == tt_move
            and excluded == MOVE_NONE
            and depth >= 8
            and tt_depth >= depth - 3
            and (tt_bound == BOUND_LOWER or tt_bound == BOUND_EXACT)
            and tt_score > -MATE_BOUND
            and tt_score < MATE_BOUND
            and ply < MAX_PLY - 4
        ):
            s_beta = tt_score - 2 * depth
            s_depth = (depth - 1) // 2
            st.excluded_move[ply] = m
            s_sc = _negamax(st, s_depth, s_beta - 1, s_beta, ply, False, cut_node)
            st.excluded_move[ply] = MOVE_NONE
            if st.timed_out:
                return 0
            if s_sc < s_beta:
                if not pv_node and s_sc < s_beta - 25 and ply < MAX_PLY - 8:
                    ext = 2
                else:
                    ext = 1
            elif s_beta >= beta:
                return s_beta
            elif tt_score >= beta:
                ext = -1

        nnue_record_move(&st.nnue, pre_stm, m, ply)
        if not make_move(&st.pos, m):
            continue
        legal_count += 1
        gives_check = in_check(&st.pos)

        did_vol_ext = False
        if ext == 0 and ply < MAX_PLY - 4 and in_ck:
            ext = 1
        elif (
            ext == 0
            and st.cfg.use_volatility_search
            and st.vol_ext_used < 2
            and pv_node
            and depth >= 6
            and legal_count == 1
            and sigma_cliff >= 280
            and ply > 0
            and sigma_cliff - st.node_cliff[ply - 1] >= 120
            and ply < MAX_PLY - 6
        ):
            ext = 1
            did_vol_ext = True
            st.vol_ext_used += 1

        new_depth = depth - 1 + ext
        st.prev_move[ply + 1] = m
        st.prev_piece[ply + 1] = move_piece(m)
        st.excluded_move[ply + 1] = MOVE_NONE
        if root_node:
            mv_start_nodes = st.nodes

        if legal_count == 1:
            sc = -_negamax(st, new_depth, -beta, -alpha, ply + 1, True, False if pv_node else (not cut_node))
        else:
            r = 0
            if depth >= 3 and legal_count >= 2 and not in_ck and not gives_check and (not is_tactical or scores[i] < 0):
                r = LMR_TABLE[depth if depth < 64 else 63][legal_count if legal_count < 64 else 63]
                if pv_node:
                    r -= 1
                if not improving:
                    r += 1
                if cut_node and not pv_node:
                    r += 1
                if tt_capture:
                    r += 1
                if is_killer:
                    r -= 1
                if m == cm:
                    r -= 1
                if is_passed_push:
                    r -= 1
                if st.cfg.use_volatility_search:
                    if sigma_cliff >= 220:
                        r -= 1
                    elif not pv_node and sigma_cliff <= 60 and p_draw >= 0.50:
                        r += 1
                if not is_tactical:
                    mv_p = move_piece(m)
                    mv_to = move_to(m)
                    q_hist = st.history[pre_stm][move_from(m)][mv_to]
                    if prev_to >= 0 and prev_p < 6:
                        q_hist += st.conthist[prev_p][prev_to][mv_p][mv_to]
                    if prev2_to >= 0 and prev2_p < 6:
                        q_hist += st.conthist2[prev2_p][prev2_to][mv_p][mv_to]
                    hist_adj = _clamp_i(q_hist // 6000, -2, 2)
                    r -= hist_adj
                r = _clamp_i(r, 0, new_depth - 1 if new_depth > 1 else 0)

            sc = -_negamax(st, new_depth - r, -alpha - 1, -alpha, ply + 1, True, True)
            if sc > alpha and r > 0 and not st.timed_out:
                sc = -_negamax(st, new_depth, -alpha - 1, -alpha, ply + 1, True, not cut_node)
            if sc > alpha and (pv_node or (root_node and sc < beta)) and not st.timed_out:
                sc = -_negamax(st, new_depth, -beta, -alpha, ply + 1, True, False)

        unmake_move(&st.pos, m)
        if did_vol_ext:
            st.vol_ext_used -= 1

        if st.timed_out:
            return 0

        if not is_tactical and n_quiets < 64:
            quiets[n_quiets] = m
            n_quiets += 1
        elif is_tactical and n_tacticals < 64:
            tacticals[n_tacticals] = m
            n_tacticals += 1

        if sc > best_score:
            best_score = sc
            best_move = m
            if root_node:
                st.root_best_nodes = st.nodes - mv_start_nodes
            if sc > alpha:
                alpha = sc
                st.pv_table[ply][0] = m
                if st.pv_len[ply + 1] > 0:
                    memcpy(&st.pv_table[ply][1], &st.pv_table[ply + 1][0], st.pv_len[ply + 1] * sizeof(uint32_t))
                st.pv_len[ply] = 1 + st.pv_len[ply + 1]

                if alpha >= beta:
                    bonus = _clamp_i(300 * depth - 250, 16, 2000)
                    if not is_tactical:
                        if st.killers[ply][0] != m:
                            st.killers[ply][1] = st.killers[ply][0]
                            st.killers[ply][0] = m
                        if prev_to >= 0 and prev_p < 6:
                            st.countermoves[prev_p][prev_to] = m
                        _update_hist(&st.history[pre_stm][move_from(m)][move_to(m)], bonus)
                        if prev_to >= 0 and prev_p < 6:
                            _update_hist(&st.conthist[prev_p][prev_to][move_piece(m)][move_to(m)], bonus)
                        if prev2_to >= 0 and prev2_p < 6:
                            _update_hist(&st.conthist2[prev2_p][prev2_to][move_piece(m)][move_to(m)], bonus)
                        for j in range(n_quiets - 1):
                            qm = quiets[j]
                            _update_hist(&st.history[pre_stm][move_from(qm)][move_to(qm)], -bonus)
                            if prev_to >= 0 and prev_p < 6:
                                _update_hist(&st.conthist[prev_p][prev_to][move_piece(qm)][move_to(qm)], -bonus)
                            if prev2_to >= 0 and prev2_p < 6:
                                _update_hist(&st.conthist2[prev2_p][prev2_to][move_piece(qm)][move_to(qm)], -bonus)
                    else:
                        cap_p = move_captured(m)
                        if cap_p < 6:
                            _update_hist(&st.caphist[move_piece(m)][move_to(m)][cap_p], bonus)
                        for j in range(n_tacticals - 1):
                            qm = tacticals[j]
                            cap_p = move_captured(qm)
                            if cap_p < 6:
                                _update_hist(&st.caphist[move_piece(qm)][move_to(qm)][cap_p], -bonus)
                    break

    if legal_count == 0:
        if excluded != MOVE_NONE:
            return alpha
        return -MATE_SCORE + ply if in_ck else 0

    if st.pos.halfmove >= 100 and not root_node:
        return _draw_score(st)

    cdef int bound
    if excluded == MOVE_NONE and st.mind_mode == 0:
        bound = BOUND_EXACT if best_score > orig_alpha and best_score < beta else (BOUND_LOWER if best_score >= beta else BOUND_UPPER)
        tt_store(st.tt, st.pos.hash, best_move, score_to_tt(best_score, ply), depth, bound)
        if (
            not in_ck
            and best_score > -MATE_BOUND
            and best_score < MATE_BOUND
            and (best_move == MOVE_NONE or not move_is_tactical(best_move))
            and not (bound == BOUND_LOWER and best_score <= eval_score)
            and not (bound == BOUND_UPPER and best_score >= eval_score)
        ):
            target_err = _clamp_i(best_score - uncorr_eval, -256, 256)
            corr_w = depth if depth < 16 else 16
            old_c = st.pawn_corr[pre_stm][corr_idx]
            new_c = _clamp_i((old_c * (256 - corr_w) + target_err * 32 * corr_w) // 256, -4096, 4096)
            st.pawn_corr[pre_stm][corr_idx] = <int16_t>new_c
            old_c = st.np_corr[pre_stm][0][npw_idx]
            new_c = _clamp_i((old_c * (256 - corr_w) + target_err * 32 * corr_w) // 256, -4096, 4096)
            st.np_corr[pre_stm][0][npw_idx] = <int16_t>new_c
            old_c = st.np_corr[pre_stm][1][npb_idx]
            new_c = _clamp_i((old_c * (256 - corr_w) + target_err * 32 * corr_w) // 256, -4096, 4096)
            st.np_corr[pre_stm][1][npb_idx] = <int16_t>new_c
    return best_score


cdef inline void _update_hist(int* entry, int delta) noexcept nogil:
    cdef int clamped = _clamp_i(delta, -2000, 2000)
    cdef int cur = entry[0]
    cdef int abs_c = clamped if clamped >= 0 else -clamped
    entry[0] = cur + clamped - (cur * abs_c) // 16384


cdef void _worker_search(SearchState* st, int max_depth) noexcept nogil:
    cdef int d, alpha, beta, delta, sc
    cdef uint32_t legal[256]
    cdef int n_legal = generate_legal_moves(&st.pos, legal)
    if n_legal == 0:
        st.best_move = MOVE_NONE
        st.best_score = -MATE_SCORE if in_check(&st.pos) else 0
        return
    st.best_move = legal[0]
    st.best_score = 0

    for d in range(1, max_depth + 1):
        if st.thread_id > 0 and d > 1 and ((d + st.thread_id) & 1) == 0 and d < max_depth:
            continue
        st.seldepth = 0
        if d < 4 or st.best_score >= MATE_BOUND or st.best_score <= -MATE_BOUND:
            sc = _negamax(st, d, -INF_SCORE, INF_SCORE, 0, True, False)
        else:
            delta = 14
            alpha = st.best_score - delta
            beta = st.best_score + delta
            while True:
                sc = _negamax(st, d, alpha, beta, 0, True, False)
                if st.timed_out:
                    break
                if sc <= alpha:
                    beta = (alpha + beta) // 2
                    alpha = sc - delta
                    if alpha < -INF_SCORE:
                        alpha = -INF_SCORE
                    delta = delta + delta // 2 + 5
                elif sc >= beta:
                    beta = sc + delta
                    if beta > INF_SCORE:
                        beta = INF_SCORE
                    delta = delta + delta // 2 + 5
                else:
                    break
                if delta > 1000:
                    alpha = -INF_SCORE
                    beta = INF_SCORE

        if st.timed_out:
            break
        if st.pv_len[0] > 0 and st.pv_table[0][0] != MOVE_NONE:
            st.best_move = st.pv_table[0][0]
            st.best_score = sc


cdef uint32_t _two_mind_root_search(
    SearchState* st, int completed_depth, int best_score, uint32_t current_best
) noexcept nogil:
    if not st.cfg.use_two_mind or st.cfg.risk_level <= 0 or completed_depth < 6 or st.timed_out:
        return current_best
    if best_score < -220 or best_score > 220 or current_best == MOVE_NONE:
        return current_best
    if st.node_limit > 0 and st.nodes >= st.node_limit:
        return current_best
    if st.nodes > 0 and st.root_best_nodes * 100 >= st.nodes * 75:
        return current_best
    if _phase(&st.pos) < 12:
        return current_best

    cdef uint32_t legal[256]
    cdef int n_legal = generate_legal_moves(&st.pos, legal)
    if n_legal < 2:
        return current_best

    cdef int scores[256]
    cdef BigEvalResult big_res
    nnue_eval_big(&st.nnue, st.weights, &st.pos, 0, True, False, &big_res)
    _score_moves(st, legal, scores, n_legal, current_best, 0, False, False, &big_res)

    cdef int guardrail = _clamp_i(<int>c_round(<double>st.cfg.risk_level * 0.50), 8, 45)
    cdef int d_probe = _clamp_i(completed_depth - 2, 4, 8)
    cdef int k_limit = 4 if n_legal > 4 else n_legal
    cdef uint32_t cand_moves[4]
    cdef uint32_t cand_rtrue[4]
    cdef int cand_scores[4]
    cdef int i, sc, best_cand_sc = -INF_SCORE
    cdef uint32_t m

    st.mind_mode = 0
    for i in range(k_limit):
        _pick_best(legal, scores, n_legal, i)
        m = legal[i]
        cand_moves[i] = m
        cand_rtrue[i] = MOVE_NONE
        nnue_record_move(&st.nnue, st.pos.side, m, 0)
        if not make_move(&st.pos, m):
            cand_scores[i] = -INF_SCORE
            continue
        st.prev_move[1] = m
        st.prev_piece[1] = move_piece(m)
        st.excluded_move[1] = MOVE_NONE
        st.pv_len[1] = 0
        sc = -_negamax(st, d_probe - 1, -INF_SCORE, INF_SCORE, 1, True, False)
        cand_rtrue[i] = st.pv_table[1][0] if st.pv_len[1] > 0 else MOVE_NONE
        unmake_move(&st.pos, m)
        if st.timed_out:
            return current_best
        cand_scores[i] = sc
        if sc > best_cand_sc:
            best_cand_sc = sc

    if best_cand_sc < -220 or best_cand_sc > 220:
        return current_best

    cdef uint32_t chosen = current_best
    cdef uint32_t chosen_reply = cand_rtrue[0]
    cdef int best_eff = -INF_SCORE
    cdef int best_tie = -INF_SCORE
    cdef uint32_t r_true, r_tempt
    cdef int s_tempt_true, mirage_drop, child_bonus, total_bonus, eff_sc, thresh, opp_sc
    cdef BigEvalResult child_res

    for i in range(k_limit):
        m = cand_moves[i]
        sc = cand_scores[i]
        if sc < best_cand_sc - guardrail:
            continue
        nnue_record_move(&st.nnue, st.pos.side, m, 0)
        if not make_move(&st.pos, m):
            continue
        st.prev_move[1] = m
        st.prev_piece[1] = move_piece(m)
        st.excluded_move[1] = MOVE_NONE
        r_true = cand_rtrue[i]

        # Mind 2: what shallow V_opp finds tempting from child position
        st.mind_mode = 2
        st.pv_len[1] = 0
        _negamax(st, 3, -INF_SCORE, INF_SCORE, 1, True, False)
        r_tempt = st.pv_table[1][0] if st.pv_len[1] > 0 else MOVE_NONE
        st.mind_mode = 0

        if st.timed_out:
            unmake_move(&st.pos, m)
            return current_best

        mirage_drop = 0
        if r_tempt != MOVE_NONE and r_tempt != r_true:
            nnue_record_move(&st.nnue, st.pos.side, r_tempt, 1)
            if make_move(&st.pos, r_tempt):
                st.prev_move[2] = r_tempt
                st.prev_piece[2] = move_piece(r_tempt)
                st.excluded_move[2] = MOVE_NONE
                s_tempt_true = _negamax(st, d_probe - 2 if d_probe >= 5 else 3, -INF_SCORE, INF_SCORE, 2, True, False)
                unmake_move(&st.pos, r_tempt)
                if st.timed_out:
                    unmake_move(&st.pos, m)
                    return current_best
                if s_tempt_true > sc:
                    mirage_drop = _clamp_i((s_tempt_true - sc) // 6, 0, guardrail)

        nnue_eval_big(&st.nnue, st.weights, &st.pos, 1, True, False, &child_res)
        child_bonus = _clamp_i((child_res.sigma_cliff // 40) + (-child_res.delta_mirage // 25), 0, guardrail // 2)
        unmake_move(&st.pos, m)

        total_bonus = _clamp_i(mirage_drop + child_bonus, 0, guardrail)
        eff_sc = sc + total_bonus
        if eff_sc > best_eff or (eff_sc == best_eff and sc > best_tie):
            best_eff = eff_sc
            best_tie = sc
            chosen = m
            chosen_reply = r_true

    if chosen != current_best:
        nnue_record_move(&st.nnue, st.pos.side, chosen, 0)
        if not make_move(&st.pos, chosen):
            return current_best
        st.prev_move[1] = chosen
        st.prev_piece[1] = move_piece(chosen)
        st.excluded_move[1] = MOVE_NONE
        thresh = best_score - guardrail
        opp_sc = _negamax(st, completed_depth - 1, -thresh, -thresh + 1, 1, True, True)
        unmake_move(&st.pos, chosen)
        if st.timed_out or opp_sc >= -thresh + 1:
            return current_best
        st.second_best_move = chosen_reply
        st.second_best_score = -opp_sc

    return chosen


cdef void _prep_worker_state(
    SearchState* st, Position* src_pos, const NnueWeights* weights, const CatfishConfig* cfg,
    TranspositionTable* tt, volatile int* stop_flag, volatile int* ponder_flag,
    uint64_t node_limit, int64_t hard_deadline_ms, int thread_id, bint clear_tables
) noexcept nogil:
    memcpy(&st.pos, src_pos, sizeof(Position))
    st.pos.search_ply = 0
    st.weights = weights
    st.cfg = cfg[0]
    if st.nnue.stack == NULL:
        nnue_state_init(&st.nnue)
    nnue_refresh_root(&st.nnue, weights, &st.pos)
    st.tt = tt
    st.stop_flag = stop_flag
    st.ponder_flag = ponder_flag
    st.nodes = 0
    st.node_limit = node_limit
    st.hard_deadline_ms = hard_deadline_ms
    st.start_ms = now_ms()
    st.root_side = src_pos.side
    st.seldepth = 0
    st.best_move = MOVE_NONE
    st.best_score = 0
    st.second_best_move = MOVE_NONE
    st.second_best_score = 0
    st.root_best_nodes = 0
    st.root_cliff = 80
    st.root_p_draw = 0.5
    st.mind_mode = 0
    st.vol_ext_used = 0
    st.thread_id = thread_id
    st.timed_out = False
    memset(st.killers, 0, sizeof(st.killers))
    memset(st.pv_len, 0, sizeof(st.pv_len))
    memset(st.pv_table, 0, sizeof(st.pv_table))
    memset(st.prev_move, 0, sizeof(st.prev_move))
    memset(st.prev_piece, 0, sizeof(st.prev_piece))
    memset(st.excluded_move, 0, sizeof(st.excluded_move))
    if clear_tables:
        memset(st.history, 0, sizeof(st.history))
        memset(st.countermoves, 0, sizeof(st.countermoves))
        memset(st.conthist, 0, sizeof(st.conthist))
        memset(st.conthist2, 0, sizeof(st.conthist2))
        memset(st.pawn_corr, 0, sizeof(st.pawn_corr))
        memset(st.np_corr, 0, sizeof(st.np_corr))
        memset(st.caphist, 0, sizeof(st.caphist))


cdef class CatfishEngine:
    cdef TranspositionTable tt
    cdef CatfishConfig cfg
    cdef Position pos
    cdef object _network
    cdef const NnueWeights* _weights
    cdef int threads
    cdef int hash_mb
    cdef int move_overhead_ms
    cdef str risk_name
    cdef volatile int stop_flag
    cdef volatile int ponder_mode
    cdef int64_t _ponder_soft_ms
    cdef int64_t _ponder_hard_ms
    cdef int64_t _ponder_hit_ms
    cdef int64_t _ponder_start_ms
    cdef int64_t _ponder_credit_ms
    cdef object _ponder_event
    cdef object _search_lock
    cdef SearchState* _states
    cdef int _allocated_threads
    cdef bint _clear_tables_next
    cdef bint _prepared

    def __init__(
        self,
        str weights_path=None,
        object network=None,
        int hash_mb=32,
        int threads=1,
        str risk="chaos_gambler",
        int move_overhead_ms=50,
        int contempt=0,
    ):
        self.hash_mb = max(1, min(4096, hash_mb))
        self.threads = max(1, min(64, threads))
        self.move_overhead_ms = max(0, min(5000, move_overhead_ms))
        self.stop_flag = 0
        self.ponder_mode = 0
        self._ponder_soft_ms = 0
        self._ponder_hard_ms = 0
        self._ponder_hit_ms = 0
        self._ponder_start_ms = 0
        self._ponder_credit_ms = 0
        self._ponder_event = threading.Event()
        self._search_lock = threading.Lock()
        self._states = NULL
        self._allocated_threads = 0
        self._clear_tables_next = True
        self._prepared = False

        self.cfg.risk_level = 35
        self.cfg.contempt = max(-200, min(200, contempt))
        self.cfg.small_lazy_margin = 160
        self.cfg.use_small_net = True
        self.cfg.use_volatility_search = True
        self.cfg.use_risk_inversion = True
        self.cfg.use_quiet_intuition = False
        self.cfg.use_two_mind = False
        self.set_risk(risk)

        if network is not None:
            self._network = network
        else:
            p = default_weights_path() if weights_path is None else weights_path
            self._network = NnueNetwork.from_file(str(p))
        self._weights = &(<NnueNetwork>self._network).weights

        tt_init(&self.tt, self.hash_mb)
        pos_init_start(&self.pos)
        self._ensure_workers(self.threads)

    @property
    def risk_level(self) -> int:
        return int(self.cfg.risk_level)

    def load_weights(self, str path) -> None:
        net = NnueNetwork.from_file(path)
        self._network = net
        self._weights = &(<NnueNetwork>self._network).weights
        self.clear_hash()
        cdef int t
        if self._states != NULL:
            for t in range(self._allocated_threads):
                nnue_state_free(&self._states[t].nnue)
                nnue_state_init(&self._states[t].nnue)

    def _free_workers(self) -> None:
        cdef int t
        if self._states != NULL:
            for t in range(self._allocated_threads):
                nnue_state_free(&self._states[t].nnue)
            free(self._states)
            self._states = NULL
            self._allocated_threads = 0

    def _ensure_workers(self, int n_threads) -> None:
        cdef int t
        if self._allocated_threads == n_threads and self._states != NULL:
            return
        self._free_workers()
        self._states = <SearchState*>calloc(n_threads, sizeof(SearchState))
        self._allocated_threads = n_threads
        for t in range(n_threads):
            nnue_state_init(&self._states[t].nnue)

    def __dealloc__(self):
        self._free_workers()
        tt_free(&self.tt)

    def set_hash(self, int mb) -> None:
        mb = max(1, min(4096, mb))
        if mb != self.hash_mb:
            self.hash_mb = mb
            tt_free(&self.tt)
            tt_init(&self.tt, mb)

    def set_threads(self, int n) -> None:
        self.threads = max(1, min(64, n))
        self._ensure_workers(self.threads)

    def set_move_overhead(self, int ms) -> None:
        self.move_overhead_ms = max(0, min(5000, ms))

    def set_contempt(self, int contempt) -> None:
        self.cfg.contempt = max(-200, min(200, contempt))

    def set_risk(self, str value) -> None:
        key = value.strip().lower()
        if key in RISK_PRESETS:
            self.risk_name = key
            self.cfg.risk_level = int(RISK_PRESETS[key])
        else:
            lvl = max(0, min(100, int(key)))
            self.risk_name = str(lvl)
            self.cfg.risk_level = lvl
        self.clear_hash()

    def set_ablation_flags(
        self,
        *,
        use_small_net=None,
        use_volatility_search=None,
        use_risk_inversion=None,
        use_quiet_intuition=None,
        use_two_mind=None,
        small_lazy_margin=None,
    ) -> None:
        if use_small_net is not None:
            self.cfg.use_small_net = bool(use_small_net)
        if use_volatility_search is not None:
            self.cfg.use_volatility_search = bool(use_volatility_search)
        if use_risk_inversion is not None:
            self.cfg.use_risk_inversion = bool(use_risk_inversion)
        if use_quiet_intuition is not None:
            self.cfg.use_quiet_intuition = bool(use_quiet_intuition)
        if use_two_mind is not None:
            self.cfg.use_two_mind = bool(use_two_mind)
        if small_lazy_margin is not None:
            self.cfg.small_lazy_margin = max(20, min(800, int(small_lazy_margin)))
        self.clear_hash()

    def clear_hash(self) -> None:
        tt_clear(&self.tt)
        self._clear_tables_next = True

    def set_startpos(self, list moves=None) -> None:
        pos_init_start(&self.pos)
        if moves:
            for uci in moves:
                self.push_uci(uci)

    def set_fen(self, str fen, list moves=None) -> None:
        pos_set_fen(&self.pos, fen.encode("ascii"))
        if moves:
            for uci in moves:
                self.push_uci(uci)

    def push_uci(self, str uci) -> None:
        cdef uint32_t legal[256]
        cdef int n = generate_legal_moves(&self.pos, legal)
        cdef int i
        for i in range(n):
            if move_to_uci(legal[i]) == uci:
                make_move(&self.pos, legal[i])
                return
        raise ValueError(f"Illegal move '{uci}'")

    def prepare_search(self, bint ponder=False) -> None:
        with self._search_lock:
            self.stop_flag = 0
            self.ponder_mode = 1 if ponder else 0
            self._ponder_soft_ms = 0
            self._ponder_hard_ms = 0
            self._ponder_hit_ms = 0
            self._ponder_start_ms = now_ms() if ponder else 0
            self._ponder_credit_ms = 0
            self._ponder_event.clear()
            self._prepared = True

    def request_stop(self) -> None:
        with self._search_lock:
            self.stop_flag = 1
            self.ponder_mode = 0
            self._ponder_event.set()

    def ponderhit(self) -> None:
        cdef int64_t hit_t = now_ms()
        cdef int t
        with self._search_lock:
            self._ponder_hit_ms = hit_t
            if self._ponder_start_ms > 0 and hit_t > self._ponder_start_ms:
                self._ponder_credit_ms = (hit_t - self._ponder_start_ms) // 2
            if self._states != NULL and self._ponder_hard_ms > 0:
                for t in range(self._allocated_threads):
                    self._states[t].hard_deadline_ms = hit_t + self._ponder_hard_ms
            self.ponder_mode = 0
            self._ponder_event.set()

    def _compute_time_limits(
        self, int movetime_ms, int wtime_ms, int btime_ms, int winc_ms, int binc_ms, int movestogo
    ) -> tuple[int, int]:
        cdef int rem, inc, usable, mtg, soft, hard, phase
        if movetime_ms > 0:
            hard = max(10, movetime_ms - min(self.move_overhead_ms, movetime_ms // 4))
            return hard, hard

        rem = wtime_ms if self.pos.side == WHITE else btime_ms
        inc = winc_ms if self.pos.side == WHITE else binc_ms
        if rem <= 0:
            return 0, 0

        usable = max(10, rem - self.move_overhead_ms)
        if movestogo > 0:
            mtg = movestogo
        else:
            phase = _phase(&self.pos)
            if phase >= 20:
                mtg = 38
            elif phase >= 10:
                mtg = 28
            else:
                mtg = 22
        soft = usable // mtg + (inc * 3) // 4
        hard = min(usable // 2, soft * 3)
        if soft > usable // 3:
            soft = usable // 3
        if hard < soft:
            hard = soft
        soft = max(10, min(soft, usable))
        hard = max(15, min(hard, usable))
        return soft, hard

    def search_fen(
        self,
        str fen,
        int depth=64,
        int movetime_ms=0,
        uint64_t nodes=0,
        int wtime_ms=0,
        int btime_ms=0,
        int winc_ms=0,
        int binc_ms=0,
        int movestogo=0,
        bint ponder=False,
        object info_cb=None,
        object stop_event=None,
    ) -> dict:
        self.set_fen(fen)
        return self.search(
            depth=depth,
            movetime_ms=movetime_ms,
            nodes=nodes,
            wtime_ms=wtime_ms,
            btime_ms=btime_ms,
            winc_ms=winc_ms,
            binc_ms=binc_ms,
            movestogo=movestogo,
            ponder=ponder,
            info_cb=info_cb,
            stop_event=stop_event,
        )

    def search(
        self,
        int depth=64,
        int movetime_ms=0,
        uint64_t nodes=0,
        int wtime_ms=0,
        int btime_ms=0,
        int winc_ms=0,
        int binc_ms=0,
        int movestogo=0,
        bint ponder=False,
        object info_cb=None,
        object stop_event=None,
    ) -> dict:
        cdef uint32_t legal[256]
        cdef int n_legal = generate_legal_moves(&self.pos, legal)
        if n_legal == 0:
            return {
                "bestmove": "0000",
                "ponder": None,
                "score_cp": 0,
                "mate_in": None,
                "depth": 0,
                "seldepth": 0,
                "nodes": 0,
                "nps": 0,
                "time_ms": 0,
                "pv": [],
            }

        cdef int soft_ms = 0
        cdef int hard_ms = 0
        soft_ms, hard_ms = self._compute_time_limits(movetime_ms, wtime_ms, btime_ms, winc_ms, binc_ms, movestogo)
        cdef bint is_timed_clock = (wtime_ms > 0 or btime_ms > 0) and movetime_ms <= 0 and nodes == 0

        if n_legal == 1 and is_timed_clock and not ponder:
            mv_uci = move_to_uci(legal[0])
            if info_cb is not None:
                info_cb({"depth": 1, "seldepth": 1, "score_cp": 0, "mate_in": None, "nodes": 1, "nps": 1, "time_ms": 1, "pv": [mv_uci]})
            return {
                "bestmove": mv_uci,
                "ponder": None,
                "score_cp": 0,
                "mate_in": None,
                "depth": 1,
                "seldepth": 1,
                "nodes": 1,
                "nps": 1,
                "time_ms": 1,
                "pv": [mv_uci],
            }

        cdef int max_d = max(1, min(MAX_PLY - 4, depth))
        cdef int64_t start_t = now_ms()
        cdef int64_t hard_deadline = 0
        cdef int64_t eff_start = 0
        cdef int n_threads = self.threads
        cdef SearchState* states
        cdef int t
        cdef bint do_clear
        cdef bint was_prepared

        with self._search_lock:
            was_prepared = self._prepared
            self._prepared = False
            if not was_prepared:
                self.stop_flag = 0
                self.ponder_mode = 1 if ponder else 0
                self._ponder_hit_ms = 0
                self._ponder_start_ms = start_t if ponder else 0
                self._ponder_credit_ms = 0
                self._ponder_event.clear()
            if stop_event is not None and stop_event.is_set():
                self.stop_flag = 1
            self._ponder_soft_ms = soft_ms
            self._ponder_hard_ms = hard_ms
            if self.ponder_mode == 0 and hard_ms > 0:
                eff_start = self._ponder_hit_ms if self._ponder_hit_ms > 0 else start_t
                hard_deadline = eff_start + hard_ms
            self.tt.age = <uint8_t>((self.tt.age + 1) & 0x3F)

            self._ensure_workers(n_threads)
            states = self._states
            do_clear = self._clear_tables_next
            self._clear_tables_next = False
            for t in range(n_threads):
                _prep_worker_state(
                    &states[t], &self.pos, self._weights, &self.cfg, &self.tt,
                    &self.stop_flag, &self.ponder_mode, nodes, hard_deadline, t, do_clear
                )

        helper_threads = []
        for t in range(1, n_threads):
            th = threading.Thread(target=self._run_helper, args=(<uint64_t>(&states[t]), max_d), daemon=True)
            th.start()
            helper_threads.append(th)

        cdef SearchState* main_st = &states[0]
        main_st.best_move = legal[0]
        cdef uint32_t last_best = MOVE_NONE
        cdef int stable_iters = 0
        cdef int prev_best_sc = 0
        cdef int d, alpha, beta, delta, sc = 0
        cdef int completed_depth = 0
        cdef int final_score = 0
        cdef int final_seldepth = 0
        cdef uint32_t final_pv[256]
        cdef int final_pv_len = 0
        cdef int64_t elapsed, soft_adj, floor_ms, elapsed_now
        cdef uint64_t total_nodes
        cdef uint32_t tm_mv = MOVE_NONE
        cdef int best_frac
        cdef int root_phase = _phase(&self.pos)
        cdef bint has_two_mind = (self.cfg.use_two_mind and self.cfg.risk_level > 0 and root_phase >= 12)

        try:
            for d in range(1, max_d + 1):
                if stop_event is not None and stop_event.is_set():
                    self.stop_flag = 1
                    break
                if self.ponder_mode == 0 and soft_ms > 0 and d > 1:
                    eff_start = self._ponder_hit_ms if self._ponder_hit_ms > 0 else start_t
                    soft_adj = soft_ms
                    if is_timed_clock:
                        if self._ponder_credit_ms > 0:
                            floor_ms = max(150, soft_adj // 4)
                            if soft_adj > floor_ms:
                                soft_adj = max(floor_ms, soft_adj - self._ponder_credit_ms)
                        if d >= 5 and stable_iters >= 4 and sc >= prev_best_sc - 15:
                            soft_adj = (soft_adj * 55) // 100
                        elif stable_iters >= 2 and sc >= prev_best_sc - 15:
                            soft_adj = (soft_adj * 75) // 100
                        if d > 2 and sc < prev_best_sc - 30:
                            soft_adj = (soft_adj * 165) // 100
                        elif d > 4 and stable_iters == 0:
                            soft_adj = (soft_adj * 130) // 100
                        if d >= 5 and main_st.nodes > 0:
                            best_frac = <int>((main_st.root_best_nodes * 100) // main_st.nodes)
                            if best_frac >= 80 and stable_iters >= 2:
                                soft_adj = (soft_adj * 75) // 100
                            elif best_frac <= 38 and d >= 6:
                                soft_adj = (soft_adj * 135) // 100
                        if self.cfg.use_volatility_search:
                            if main_st.root_cliff >= 180:
                                soft_adj = (soft_adj * 125) // 100
                            elif main_st.root_cliff <= 40 and main_st.root_p_draw >= 0.70 and stable_iters >= 2:
                                soft_adj = (soft_adj * 75) // 100
                        if hard_ms > 0 and soft_adj > hard_ms:
                            soft_adj = hard_ms
                        elapsed_now = now_ms() - eff_start
                        if d >= 5 and stable_iters >= 2 and sc >= prev_best_sc - 15 and elapsed_now >= (soft_adj * 60) // 100:
                            break
                    if has_two_mind and d >= 6 and is_timed_clock and -220 <= final_score <= 220 and now_ms() >= eff_start + (soft_adj * 95) // 100:
                        break
                    if now_ms() >= eff_start + soft_adj:
                        break

                main_st.seldepth = 0
                with nogil:
                    if d < 4 or main_st.best_score >= MATE_BOUND or main_st.best_score <= -MATE_BOUND:
                        sc = _negamax(main_st, d, -INF_SCORE, INF_SCORE, 0, True, False)
                    else:
                        delta = 14
                        alpha = main_st.best_score - delta
                        beta = main_st.best_score + delta
                        while True:
                            sc = _negamax(main_st, d, alpha, beta, 0, True, False)
                            if main_st.timed_out:
                                break
                            if sc <= alpha:
                                beta = (alpha + beta) // 2
                                alpha = sc - delta
                                if alpha < -INF_SCORE:
                                    alpha = -INF_SCORE
                                delta = delta + delta // 2 + 5
                            elif sc >= beta:
                                beta = sc + delta
                                if beta > INF_SCORE:
                                    beta = INF_SCORE
                                delta = delta + delta // 2 + 5
                            else:
                                break
                            if delta > 1000:
                                alpha = -INF_SCORE
                                beta = INF_SCORE

                if main_st.timed_out:
                    break

                completed_depth = d
                prev_best_sc = main_st.best_score
                main_st.best_score = sc
                final_score = sc
                final_seldepth = main_st.seldepth
                if main_st.pv_len[0] > 0 and main_st.pv_table[0][0] != MOVE_NONE:
                    if main_st.pv_table[0][0] == last_best:
                        stable_iters += 1
                    else:
                        last_best = main_st.pv_table[0][0]
                        stable_iters = 0
                    main_st.best_move = main_st.pv_table[0][0]
                    final_pv_len = main_st.pv_len[0]
                    memcpy(final_pv, &main_st.pv_table[0][0], final_pv_len * sizeof(uint32_t))

                if info_cb is not None:
                    elapsed = max(1, now_ms() - start_t)
                    total_nodes = 0
                    for t in range(n_threads):
                        total_nodes += states[t].nodes
                    pv_list = [move_to_uci(final_pv[t]) for t in range(final_pv_len)]
                    mate_val = _score_to_mate(final_score)
                    info_cb({
                        "depth": completed_depth,
                        "seldepth": final_seldepth,
                        "score_cp": None if mate_val is not None else final_score,
                        "mate_in": mate_val,
                        "nodes": int(total_nodes),
                        "nps": int((total_nodes * 1000) // <uint64_t>elapsed),
                        "time_ms": int(elapsed),
                        "pv": pv_list,
                    })

                mate_val = _score_to_mate(final_score)
                if self.ponder_mode == 0 and mate_val is not None and d >= abs(mate_val) * 2 + 2 and is_timed_clock:
                    break

            if (
                has_two_mind
                and completed_depth >= 6
                and not main_st.timed_out
                and self.stop_flag == 0
            ):
                with nogil:
                    tm_mv = _two_mind_root_search(main_st, completed_depth, final_score, main_st.best_move)
                if tm_mv != MOVE_NONE and tm_mv != main_st.best_move:
                    main_st.best_move = tm_mv
                    final_pv[0] = tm_mv
                    if main_st.second_best_move != MOVE_NONE:
                        final_pv[1] = main_st.second_best_move
                        final_pv_len = 2
                    else:
                        final_pv_len = 1
                    if info_cb is not None:
                        elapsed = max(1, now_ms() - start_t)
                        total_nodes = 0
                        for t in range(n_threads):
                            total_nodes += states[t].nodes
                        pv_list = [move_to_uci(final_pv[t]) for t in range(final_pv_len)]
                        mate_val = _score_to_mate(final_score)
                        info_cb({
                            "depth": completed_depth,
                            "seldepth": final_seldepth,
                            "score_cp": None if mate_val is not None else final_score,
                            "mate_in": mate_val,
                            "nodes": int(total_nodes),
                            "nps": int((total_nodes * 1000) // <uint64_t>elapsed),
                            "time_ms": int(elapsed),
                            "pv": pv_list,
                        })

            while self.ponder_mode != 0 and self.stop_flag == 0:
                if stop_event is not None and stop_event.is_set():
                    self.stop_flag = 1
                    break
                self._ponder_event.wait(0.02)
        finally:
            self.stop_flag = 1
            self.ponder_mode = 0
            self._ponder_event.set()
            for th in helper_threads:
                th.join(timeout=1.0)
            total_nodes = 0
            for t in range(n_threads):
                total_nodes += states[t].nodes
            best_mv = main_st.best_move

        elapsed = max(1, now_ms() - start_t)
        pv_list = [move_to_uci(final_pv[t]) for t in range(final_pv_len)] if final_pv_len > 0 else [move_to_uci(best_mv)]
        ponder_mv = pv_list[1] if len(pv_list) >= 2 else None
        mate_val = _score_to_mate(final_score)
        return {
            "bestmove": move_to_uci(best_mv),
            "ponder": ponder_mv,
            "score_cp": None if mate_val is not None else final_score,
            "mate_in": mate_val,
            "depth": max(1, completed_depth),
            "seldepth": max(1, final_seldepth),
            "nodes": int(total_nodes),
            "nps": int((total_nodes * 1000) // <uint64_t>elapsed),
            "time_ms": int(elapsed),
            "pv": pv_list,
        }

    def _run_helper(self, uint64_t ptr_val, int max_d) -> None:
        cdef SearchState* st = <SearchState*>ptr_val
        with nogil:
            _worker_search(st, max_d)


def _score_to_mate(int score):
    if score >= MATE_BOUND:
        plies = MATE_SCORE - score
        return (plies + 1) // 2
    if score <= -MATE_BOUND:
        plies = MATE_SCORE + score
        return -((plies + 1) // 2)
    return None
