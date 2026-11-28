# cython: language_level=3, boundscheck=False, wraparound=False, cdivision=True
from libc.math cimport log as c_log
from libc.stdint cimport int16_t, int32_t, int64_t, uint8_t, uint16_t, uint32_t, uint64_t
from libc.stdlib cimport calloc, free
from libc.string cimport memcpy, memset
from posix.time cimport CLOCK_MONOTONIC, clock_gettime, timespec

import threading

from cesso.engine.attacks cimport (
    WHITE, BLACK, PAWN, KNIGHT, BISHOP, ROOK, QUEEN, KING, NO_PIECE,
    PAWN_ATTACKS, KNIGHT_ATTACKS, KING_ATTACKS,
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
from cesso.engine.evaluation cimport (
    PAWN_HASH_SIZE, EvalParams, PawnEntry, PawnTable, PIECE_VALUES,
    init_eval_params, pawn_table_init, pawn_table_free, evaluate,
)

ensure_initialized()

cdef int LMR_TABLE[64][64]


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

        # Find least valuable attacker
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
    cdef int c = st.eval_params.contempt
    if c == 0:
        return 0
    cdef int phase = (
        popcount64(st.pos.pieces[WHITE][KNIGHT] | st.pos.pieces[BLACK][KNIGHT])
        + popcount64(st.pos.pieces[WHITE][BISHOP] | st.pos.pieces[BLACK][BISHOP])
        + 2 * popcount64(st.pos.pieces[WHITE][ROOK] | st.pos.pieces[BLACK][ROOK])
        + 4 * popcount64(st.pos.pieces[WHITE][QUEEN] | st.pos.pieces[BLACK][QUEEN])
    )
    if phase > 24:
        phase = 24
    c = (c * phase) // 24
    if st.pos.side == st.root_side:
        return -c
    return c


cdef void _score_moves(
    SearchState* st, uint32_t* moves, int* scores, int n, uint32_t tt_move, int ply, bint is_qsearch
) noexcept nogil:
    cdef int i, piece, cap, promo, from_sq, to_sq, sc
    cdef uint32_t m, cm = MOVE_NONE
    cdef int prev_p = st.prev_piece[ply] if ply > 0 else NO_PIECE
    cdef int prev_to = move_to(st.prev_move[ply]) if (ply > 0 and st.prev_move[ply] != MOVE_NONE) else -1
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
                sc = st.history[st.pos.side][from_sq][to_sq]
                if prev_to >= 0 and prev_p < 6:
                    sc += st.conthist[prev_p][prev_to][piece][to_sq]
                scores[i] = sc
        else:
            scores[i] = 0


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


cdef int _qsearch(SearchState* st, int alpha, int beta, int ply) noexcept nogil:
    st.nodes += 1
    if (st.nodes & 2047) == 0 or (st.node_limit > 0 and st.nodes >= st.node_limit):
        _check_limits(st)
    if st.timed_out:
        return 0

    if ply > st.seldepth:
        st.seldepth = ply
    if ply >= MAX_PLY - 1:
        return evaluate(&st.pos, &st.eval_params, &st.pawn_table)

    cdef bint in_ck = in_check(&st.pos)
    cdef int stand_pat = 0
    if not in_ck:
        stand_pat = evaluate(&st.pos, &st.eval_params, &st.pawn_table)
        if stand_pat >= beta:
            return stand_pat
        if stand_pat > alpha:
            alpha = stand_pat

    cdef uint32_t moves[256]
    cdef int scores[256]
    cdef int n = generate_pseudo_moves(&st.pos, moves) if in_ck else generate_pseudo_tactical(&st.pos, moves)
    _score_moves(st, moves, scores, n, MOVE_NONE, ply, True)

    cdef int legal_count = 0
    cdef int i, sc, promo
    cdef uint32_t m

    for i in range(n):
        _pick_best(moves, scores, n, i)
        m = moves[i]
        promo = move_promo(m)
        if not in_ck:
            # Skip losing captures in qsearch
            if scores[i] < 0:
                continue
            # Delta pruning
            if promo == NO_PIECE and stand_pat + PIECE_VALUES[move_captured(m)] + 220 < alpha:
                continue

        if not make_move(&st.pos, m):
            continue
        legal_count += 1
        sc = -_qsearch(st, -beta, -alpha, ply + 1)
        unmake_move(&st.pos, m)

        if st.timed_out:
            return 0
        if sc >= beta:
            return sc
        if sc > alpha:
            alpha = sc

    if in_ck and legal_count == 0:
        return -MATE_SCORE + ply
    return alpha


cdef int _negamax(SearchState* st, int depth, int alpha, int beta, int ply, bint allow_null) noexcept nogil:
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

        # Mate distance pruning
        if alpha < -MATE_SCORE + ply:
            alpha = -MATE_SCORE + ply
        if beta > MATE_SCORE - ply - 1:
            beta = MATE_SCORE - ply - 1
        if alpha >= beta:
            return alpha

    if ply >= MAX_PLY - 1:
        return evaluate(&st.pos, &st.eval_params, &st.pawn_table)

    if depth <= 0:
        return _qsearch(st, alpha, beta, ply)

    # Transposition table probe
    cdef uint32_t tt_move = MOVE_NONE
    cdef int tt_score = 0
    cdef int tt_depth = 0
    cdef int tt_bound = BOUND_NONE
    cdef bint tt_hit = tt_probe(st.tt, st.pos.hash, &tt_move, &tt_score, &tt_depth, &tt_bound)
    if tt_hit:
        tt_score = score_from_tt(tt_score, ply)
        if not root_node and not pv_node and tt_depth >= depth:
            if tt_bound == BOUND_EXACT:
                return tt_score
            if tt_bound == BOUND_LOWER and tt_score >= beta:
                return tt_score
            if tt_bound == BOUND_UPPER and tt_score <= alpha:
                return tt_score

    # Static evaluation & improving flag
    cdef int eval_score = 0
    cdef bint improving = False
    if not in_ck:
        eval_score = evaluate(&st.pos, &st.eval_params, &st.pawn_table)
        st.static_eval[ply] = eval_score
        if ply >= 2 and st.static_eval[ply - 2] != INF_SCORE:
            improving = eval_score > st.static_eval[ply - 2]
    else:
        st.static_eval[ply] = INF_SCORE

    # Reverse Futility Pruning (RFP)
    if not root_node and not pv_node and not in_ck and depth <= 7:
        if eval_score - 85 * (depth - (1 if improving else 0)) >= beta:
            return eval_score

    # Razoring
    cdef int razor_sc
    if not root_node and not pv_node and not in_ck and depth <= 2:
        if eval_score + 200 * depth <= alpha:
            razor_sc = _qsearch(st, alpha, beta, ply)
            if st.timed_out:
                return 0
            if razor_sc <= alpha:
                return razor_sc

    # Null Move Pruning (NMP)
    cdef int null_r, null_sc
    if not root_node and not pv_node and not in_ck and allow_null and depth >= 3:
        if has_non_pawn_material(&st.pos, st.pos.side) and eval_score >= beta:
            null_r = 3 + depth // 4
            if eval_score - beta >= 200:
                null_r += 1
            if null_r > depth - 1:
                null_r = depth - 1
            make_null_move(&st.pos)
            st.prev_move[ply + 1] = MOVE_NONE
            st.prev_piece[ply + 1] = NO_PIECE
            null_sc = -_negamax(st, depth - 1 - null_r, -beta, -beta + 1, ply + 1, False)
            unmake_null_move(&st.pos)
            if st.timed_out:
                return 0
            if null_sc >= beta:
                if null_sc >= MATE_BOUND:
                    null_sc = beta
                return null_sc

    # Internal Iterative Reduction (IIR)
    if depth >= 4 and tt_move == MOVE_NONE:
        depth -= 1

    # Move generation & ordering
    cdef uint32_t moves[256]
    cdef int scores[256]
    cdef int n = generate_pseudo_moves(&st.pos, moves)
    _score_moves(st, moves, scores, n, tt_move, ply, False)

    cdef int orig_alpha = alpha
    cdef int best_score = -INF_SCORE
    cdef uint32_t best_move = MOVE_NONE
    cdef int legal_count = 0
    cdef uint32_t quiets[64]
    cdef int n_quiets = 0
    cdef int i, j, sc, new_depth, ext, r, lmp_limit, bonus, hist_adj
    cdef uint32_t m, qm
    cdef bint is_tactical, gives_check, is_killer
    cdef int prev_p = st.prev_piece[ply] if ply > 0 else NO_PIECE
    cdef int prev_to = move_to(st.prev_move[ply]) if (ply > 0 and st.prev_move[ply] != MOVE_NONE) else -1

    for i in range(n):
        _pick_best(moves, scores, n, i)
        m = moves[i]
        is_tactical = move_is_tactical(m)
        is_killer = (m == st.killers[ply][0] or m == st.killers[ply][1])

        # Quiet move pruning & shallow SEE capture pruning when >= 1 legal move already searched
        if not root_node and not pv_node and not in_ck and legal_count > 0 and best_score > -MATE_BOUND:
            if not is_tactical:
                if depth <= 4:
                    lmp_limit = (3 + depth * depth) // (1 if improving else 2)
                    if legal_count >= lmp_limit:
                        continue
                if depth <= 6 and eval_score + 110 * depth <= alpha:
                    continue
            elif depth <= 4 and move_promo(m) == NO_PIECE and not see_ge(&st.pos, m, -80 * depth):
                continue

        if not make_move(&st.pos, m):
            continue
        legal_count += 1
        gives_check = in_check(&st.pos)

        ext = 1 if (in_ck and ply < MAX_PLY - 4) else 0
        new_depth = depth - 1 + ext

        st.prev_move[ply + 1] = m
        st.prev_piece[ply + 1] = move_piece(m)

        if legal_count == 1:
            sc = -_negamax(st, new_depth, -beta, -alpha, ply + 1, True)
        else:
            # Late Move Reductions (LMR) with history modulation
            r = 0
            if depth >= 3 and legal_count >= 2 and not in_ck and not gives_check and (not is_tactical or scores[i] < 0):
                r = LMR_TABLE[depth if depth < 64 else 63][legal_count if legal_count < 64 else 63]
                if pv_node:
                    r -= 1
                if improving:
                    r -= 1
                if is_killer:
                    r -= 1
                if not is_tactical:
                    hist_adj = st.history[st.pos.side ^ 1][move_from(m)][move_to(m)] // 5000
                    if hist_adj > 1:
                        hist_adj = 1
                    elif hist_adj < -1:
                        hist_adj = -1
                    r -= hist_adj
                if r < 0:
                    r = 0
                if r > new_depth - 1:
                    r = new_depth - 1
                if r < 0:
                    r = 0

            sc = -_negamax(st, new_depth - r, -alpha - 1, -alpha, ply + 1, True)
            if sc > alpha and r > 0 and not st.timed_out:
                sc = -_negamax(st, new_depth, -alpha - 1, -alpha, ply + 1, True)
            if sc > alpha and (pv_node or (root_node and sc < beta)) and not st.timed_out:
                sc = -_negamax(st, new_depth, -beta, -alpha, ply + 1, True)

        unmake_move(&st.pos, m)

        if st.timed_out:
            return 0

        if not is_tactical and n_quiets < 64:
            quiets[n_quiets] = m
            n_quiets += 1

        if sc > best_score:
            best_score = sc
            best_move = m
            if sc > alpha:
                alpha = sc
                st.pv_table[ply][0] = m
                if st.pv_len[ply + 1] > 0:
                    memcpy(&st.pv_table[ply][1], &st.pv_table[ply + 1][0], st.pv_len[ply + 1] * sizeof(uint32_t))
                st.pv_len[ply] = 1 + st.pv_len[ply + 1]

                if alpha >= beta:
                    if not is_tactical:
                        # Update killer moves
                        if st.killers[ply][0] != m:
                            st.killers[ply][1] = st.killers[ply][0]
                            st.killers[ply][0] = m
                        # Update countermove
                        if prev_to >= 0 and prev_p < 6:
                            st.countermoves[prev_p][prev_to] = m
                        # Update history & continuation history
                        bonus = depth * depth
                        _update_hist(&st.history[st.pos.side][move_from(m)][move_to(m)], bonus)
                        if prev_to >= 0 and prev_p < 6:
                            _update_hist(&st.conthist[prev_p][prev_to][move_piece(m)][move_to(m)], bonus)
                        for j in range(n_quiets - 1):
                            qm = quiets[j]
                            _update_hist(&st.history[st.pos.side][move_from(qm)][move_to(qm)], -bonus)
                            if prev_to >= 0 and prev_p < 6:
                                _update_hist(&st.conthist[prev_p][prev_to][move_piece(qm)][move_to(qm)], -bonus)
                    break

    if legal_count == 0:
        return -MATE_SCORE + ply if in_ck else 0

    if st.pos.halfmove >= 100 and not root_node:
        return _draw_score(st)

    cdef int bound = BOUND_EXACT if best_score > orig_alpha and best_score < beta else (BOUND_LOWER if best_score >= beta else BOUND_UPPER)
    tt_store(st.tt, st.pos.hash, best_move, score_to_tt(best_score, ply), depth, bound)
    return best_score


cdef inline void _update_hist(int* entry, int delta) noexcept nogil:
    cdef int clamped = delta
    if clamped > 400:
        clamped = 400
    elif clamped < -400:
        clamped = -400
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

    cdef int start_d = 1 + (st.thread_id & 1)
    if start_d > max_depth:
        start_d = max_depth

    for d in range(1, max_depth + 1):
        if st.thread_id > 0 and d > 1 and ((d + st.thread_id) & 1) == 0 and d < max_depth:
            continue
        st.seldepth = 0
        if d < 4 or st.best_score >= MATE_BOUND or st.best_score <= -MATE_BOUND:
            alpha = -INF_SCORE
            beta = INF_SCORE
            sc = _negamax(st, d, alpha, beta, 0, True)
        else:
            delta = 25
            alpha = st.best_score - delta
            beta = st.best_score + delta
            while True:
                sc = _negamax(st, d, alpha, beta, 0, True)
                if st.timed_out:
                    break
                if sc <= alpha:
                    alpha = sc - delta
                    if alpha < -INF_SCORE:
                        alpha = -INF_SCORE
                    delta *= 2
                elif sc >= beta:
                    beta = sc + delta
                    if beta > INF_SCORE:
                        beta = INF_SCORE
                    delta *= 2
                else:
                    break
                if delta > 2000:
                    alpha = -INF_SCORE
                    beta = INF_SCORE

        if st.timed_out:
            break
        if st.pv_len[0] > 0 and st.pv_table[0][0] != MOVE_NONE:
            st.best_move = st.pv_table[0][0]
            st.best_score = sc


cdef void _prep_worker_state(
    SearchState* st, Position* src_pos, const EvalParams* params, TranspositionTable* tt,
    volatile int* stop_flag, volatile int* ponder_flag, uint64_t node_limit, int64_t hard_deadline_ms, int thread_id,
    bint clear_tables
) noexcept nogil:
    memcpy(&st.pos, src_pos, sizeof(Position))
    st.pos.search_ply = 0
    st.eval_params = params[0]
    if st.pawn_table.entries == NULL:
        pawn_table_init(&st.pawn_table)
    elif clear_tables:
        memset(st.pawn_table.entries, 0, PAWN_HASH_SIZE * sizeof(PawnEntry))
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
    st.thread_id = thread_id
    st.timed_out = False
    memset(st.killers, 0, sizeof(st.killers))
    memset(st.pv_len, 0, sizeof(st.pv_len))
    memset(st.pv_table, 0, sizeof(st.pv_table))
    memset(st.prev_move, 0, sizeof(st.prev_move))
    memset(st.prev_piece, 0, sizeof(st.prev_piece))
    if clear_tables:
        memset(st.history, 0, sizeof(st.history))
        memset(st.countermoves, 0, sizeof(st.countermoves))
        memset(st.conthist, 0, sizeof(st.conthist))


cdef class Engine:
    cdef TranspositionTable tt
    cdef EvalParams eval_params
    cdef Position pos
    cdef int threads
    cdef int hash_mb
    cdef int move_overhead_ms
    cdef str profile_name
    cdef volatile int stop_flag
    cdef volatile int ponder_mode
    cdef int64_t _ponder_soft_ms
    cdef int64_t _ponder_hard_ms
    cdef int64_t _ponder_hit_ms
    cdef object _ponder_event
    cdef object _search_lock
    cdef SearchState* _states
    cdef int _allocated_threads
    cdef bint _clear_tables_next
    cdef bint _prepared

    def __init__(self, int hash_mb=32, int threads=1, str profile="default", int move_overhead_ms=50, int contempt=0):
        self.hash_mb = max(1, min(4096, hash_mb))
        self.threads = max(1, min(64, threads))
        self.move_overhead_ms = max(0, min(5000, move_overhead_ms))
        self.profile_name = profile
        self.stop_flag = 0
        self.ponder_mode = 0
        self._ponder_soft_ms = 0
        self._ponder_hard_ms = 0
        self._ponder_hit_ms = 0
        self._ponder_event = threading.Event()
        self._search_lock = threading.Lock()
        self._states = NULL
        self._allocated_threads = 0
        self._clear_tables_next = True
        self._prepared = False
        tt_init(&self.tt, self.hash_mb)
        pos_init_start(&self.pos)
        init_eval_params(&self.eval_params, profile)
        if contempt != 0:
            self.eval_params.contempt = contempt
        self._ensure_workers(self.threads)

    def _free_workers(self) -> None:
        cdef int t
        if self._states != NULL:
            for t in range(self._allocated_threads):
                pawn_table_free(&self._states[t].pawn_table)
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
            pawn_table_init(&self._states[t].pawn_table)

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

    def set_profile(self, str profile) -> None:
        self.profile_name = profile
        init_eval_params(&self.eval_params, profile)

    def set_contempt(self, int contempt) -> None:
        self.eval_params.contempt = max(-200, min(200, contempt))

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

    def legal_moves_uci(self) -> list[str]:
        cdef uint32_t legal[256]
        cdef int n = generate_legal_moves(&self.pos, legal)
        return [move_to_uci(legal[i]) for i in range(n)]

    def prepare_search(self, bint ponder=False) -> None:
        """Synchronously latch search/ponder flags before spawning a background search thread."""
        with self._search_lock:
            self.stop_flag = 0
            self.ponder_mode = 1 if ponder else 0
            self._ponder_soft_ms = 0
            self._ponder_hard_ms = 0
            self._ponder_hit_ms = 0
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
            if self._states != NULL and self._ponder_hard_ms > 0:
                for t in range(self._allocated_threads):
                    self._states[t].hard_deadline_ms = hit_t + self._ponder_hard_ms
            self.ponder_mode = 0
            self._ponder_event.set()

    def _compute_time_limits(self, int movetime_ms, int wtime_ms, int btime_ms, int winc_ms, int binc_ms, int movestogo) -> tuple[int, int]:
        cdef int rem, inc, usable, mtg, soft, hard
        if movetime_ms > 0:
            hard = max(10, movetime_ms - min(self.move_overhead_ms, movetime_ms // 4))
            return hard, hard

        rem = wtime_ms if self.pos.side == WHITE else btime_ms
        inc = winc_ms if self.pos.side == WHITE else binc_ms
        if rem <= 0:
            return 0, 0

        usable = max(10, rem - self.move_overhead_ms)
        mtg = movestogo if movestogo > 0 else 28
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

        # Instant return on forced single legal move in timed games (unless pondering)
        if n_legal == 1 and is_timed_clock and not ponder:
            mv_uci = move_to_uci(legal[0])
            sc1 = evaluate(&self.pos, &self.eval_params, NULL)
            if info_cb is not None:
                info_cb({"depth": 1, "seldepth": 1, "score_cp": sc1, "mate_in": None, "nodes": 1, "nps": 1, "time_ms": 1, "pv": [mv_uci]})
            return {
                "bestmove": mv_uci,
                "ponder": None,
                "score_cp": sc1,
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
                    &states[t], &self.pos, &self.eval_params, &self.tt,
                    &self.stop_flag, &self.ponder_mode, nodes, hard_deadline, t, do_clear
                )

        # Launch helper SMP threads (1..n_threads-1)
        helper_threads = []
        for t in range(1, n_threads):
            th = threading.Thread(target=self._run_helper, args=(<uint64_t>(&states[t]), max_d), daemon=True)
            th.start()
            helper_threads.append(th)

        # Main worker iterative deepening so we can emit info lines & manage soft time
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
        cdef int64_t elapsed, soft_adj
        cdef uint64_t total_nodes

        try:
            for d in range(1, max_d + 1):
                if stop_event is not None and stop_event.is_set():
                    self.stop_flag = 1
                    break
                if self.ponder_mode == 0 and soft_ms > 0 and d > 1:
                    eff_start = self._ponder_hit_ms if self._ponder_hit_ms > 0 else start_t
                    soft_adj = soft_ms
                    if is_timed_clock:
                        if stable_iters >= 4:
                            soft_adj = (soft_ms * 65) // 100
                        if d > 2 and sc < prev_best_sc - 35:
                            soft_adj = (soft_ms * 150) // 100
                        if hard_ms > 0 and soft_adj > hard_ms:
                            soft_adj = hard_ms
                    if now_ms() >= eff_start + soft_adj:
                        break

                main_st.seldepth = 0
                with nogil:
                    if d < 4 or main_st.best_score >= MATE_BOUND or main_st.best_score <= -MATE_BOUND:
                        sc = _negamax(main_st, d, -INF_SCORE, INF_SCORE, 0, True)
                    else:
                        delta = 25
                        alpha = main_st.best_score - delta
                        beta = main_st.best_score + delta
                        while True:
                            sc = _negamax(main_st, d, alpha, beta, 0, True)
                            if main_st.timed_out:
                                break
                            if sc <= alpha:
                                alpha = sc - delta
                                if alpha < -INF_SCORE:
                                    alpha = -INF_SCORE
                                delta *= 2
                            elif sc >= beta:
                                beta = sc + delta
                                if beta > INF_SCORE:
                                    beta = INF_SCORE
                                delta *= 2
                            else:
                                break
                            if delta > 2000:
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

                # Stop early if forced mate found and not still pondering
                mate_val = _score_to_mate(final_score)
                if self.ponder_mode == 0 and mate_val is not None and d >= abs(mate_val) * 2 + 2 and is_timed_clock:
                    break

            # If search finished max_d while still in ponder mode, hold until stop or ponderhit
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
