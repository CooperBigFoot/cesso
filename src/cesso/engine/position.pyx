# cython: language_level=3, boundscheck=False, wraparound=False, cdivision=True
from libc.stdint cimport uint8_t, uint16_t, uint32_t, uint64_t
from libc.string cimport memset

from cesso.engine.attacks cimport (
    WHITE, BLACK, PAWN, KNIGHT, BISHOP, ROOK, QUEEN, KING, NO_PIECE,
    DARK_SQUARES, LIGHT_SQUARES,
    PAWN_ATTACKS, KNIGHT_ATTACKS, KING_ATTACKS,
    ZOBRIST_PIECE, ZOBRIST_CASTLING, ZOBRIST_EP, ZOBRIST_SIDE,
    ensure_initialized, popcount64, lsb64, pop_lsb64,
    rook_attacks, bishop_attacks, queen_attacks,
)

cdef uint8_t CASTLING_MASK[64]


cdef void _init_castling_mask() noexcept nogil:
    cdef int i
    for i in range(64):
        CASTLING_MASK[i] = 15
    CASTLING_MASK[0] = 15 & ~CASTLE_WQ   # a1
    CASTLING_MASK[4] = 15 & ~(CASTLE_WK | CASTLE_WQ)  # e1
    CASTLING_MASK[7] = 15 & ~CASTLE_WK   # h1
    CASTLING_MASK[56] = 15 & ~CASTLE_BQ  # a8
    CASTLING_MASK[60] = 15 & ~(CASTLE_BK | CASTLE_BQ) # e8
    CASTLING_MASK[63] = 15 & ~CASTLE_BK  # h8


ensure_initialized()
_init_castling_mask()


cdef inline uint8_t _mb_pack(int side, int piece) noexcept nogil:
    return <uint8_t>((side << 3) | piece)


cdef inline int _mb_side(uint8_t v) noexcept nogil:
    return <int>((v >> 3) & 1)


cdef inline int _mb_piece(uint8_t v) noexcept nogil:
    return <int>(v & 7)


cdef uint64_t compute_hash(Position* pos) noexcept nogil:
    cdef uint64_t h = 0
    cdef int c, p, sq
    cdef uint64_t bb
    for c in range(2):
        for p in range(6):
            bb = pos.pieces[c][p]
            while bb:
                sq = pop_lsb64(&bb)
                h ^= ZOBRIST_PIECE[c][p][sq]
    h ^= ZOBRIST_CASTLING[pos.castling & 15]
    if pos.ep_sq >= 0:
        h ^= ZOBRIST_EP[pos.ep_sq & 7]
    if pos.side == BLACK:
        h ^= ZOBRIST_SIDE
    return h


cdef uint64_t compute_pawn_hash(Position* pos) noexcept nogil:
    cdef uint64_t h = 0
    cdef int c, sq
    cdef uint64_t bb
    for c in range(2):
        bb = pos.pieces[c][PAWN]
        while bb:
            sq = pop_lsb64(&bb)
            h ^= ZOBRIST_PIECE[c][PAWN][sq]
    return h


cdef void _clear_pos(Position* pos) noexcept nogil:
    memset(pos, 0, sizeof(Position))
    memset(pos.mailbox, NO_PIECE_MB, 64)
    pos.ep_sq = -1
    pos.fullmove = 1


cdef void pos_init_start(Position* pos) noexcept nogil:
    _clear_pos(pos)
    cdef int f
    for f in range(8):
        pos.pieces[WHITE][PAWN] |= 1ULL << (8 + f)
        pos.mailbox[8 + f] = _mb_pack(WHITE, PAWN)
        pos.pieces[BLACK][PAWN] |= 1ULL << (48 + f)
        pos.mailbox[48 + f] = _mb_pack(BLACK, PAWN)

    cdef int back[8]
    back[:] = [ROOK, KNIGHT, BISHOP, QUEEN, KING, BISHOP, KNIGHT, ROOK]
    for f in range(8):
        pos.pieces[WHITE][back[f]] |= 1ULL << f
        pos.mailbox[f] = _mb_pack(WHITE, back[f])
        pos.pieces[BLACK][back[f]] |= 1ULL << (56 + f)
        pos.mailbox[56 + f] = _mb_pack(BLACK, back[f])

    pos.occ[WHITE] = 0x000000000000FFFFULL
    pos.occ[BLACK] = 0xFFFF000000000000ULL
    pos.all_occ = pos.occ[WHITE] | pos.occ[BLACK]
    pos.side = WHITE
    pos.castling = 15
    pos.ep_sq = -1
    pos.halfmove = 0
    pos.fullmove = 1
    pos.hash = compute_hash(pos)
    pos.pawn_hash = compute_pawn_hash(pos)
    pos.hist_ply = 0
    pos.search_ply = 0
    pos.hash_history[0] = pos.hash


cdef void pos_set_fen(Position* pos, bytes fen_bytes) except *:
    _clear_pos(pos)
    fen = fen_bytes.decode("ascii").strip()
    parts = fen.split()
    if len(parts) < 4:
        raise ValueError(f"Invalid FEN: {fen}")

    board_str, side_str, castle_str, ep_str = parts[0], parts[1], parts[2], parts[3]
    half_str = parts[4] if len(parts) > 4 else "0"
    full_str = parts[5] if len(parts) > 5 else "1"

    piece_map = {
        "P": (WHITE, PAWN), "N": (WHITE, KNIGHT), "B": (WHITE, BISHOP),
        "R": (WHITE, ROOK), "Q": (WHITE, QUEEN), "K": (WHITE, KING),
        "p": (BLACK, PAWN), "n": (BLACK, KNIGHT), "b": (BLACK, BISHOP),
        "r": (BLACK, ROOK), "q": (BLACK, QUEEN), "k": (BLACK, KING),
    }

    ranks = board_str.split("/")
    if len(ranks) != 8:
        raise ValueError(f"Invalid FEN board: {board_str}")

    cdef int r, f, sq, c, p
    cdef uint64_t bit
    for r_idx, rank_str in enumerate(ranks):
        r = 7 - r_idx
        f = 0
        for ch in rank_str:
            if "1" <= ch <= "8":
                f += int(ch)
            elif ch in piece_map:
                c, p = piece_map[ch]
                sq = (r << 3) | f
                bit = 1ULL << sq
                pos.pieces[c][p] |= bit
                pos.occ[c] |= bit
                pos.mailbox[sq] = _mb_pack(c, p)
                f += 1
            else:
                raise ValueError(f"Invalid FEN char: {ch}")
        if f != 8:
            raise ValueError(f"Invalid FEN rank width: {rank_str}")

    pos.all_occ = pos.occ[WHITE] | pos.occ[BLACK]
    if side_str == "w":
        pos.side = WHITE
    elif side_str == "b":
        pos.side = BLACK
    else:
        raise ValueError(f"Invalid FEN side: {side_str}")

    pos.castling = 0
    if castle_str != "-":
        if "K" in castle_str:
            pos.castling |= CASTLE_WK
        if "Q" in castle_str:
            pos.castling |= CASTLE_WQ
        if "k" in castle_str:
            pos.castling |= CASTLE_BK
        if "q" in castle_str:
            pos.castling |= CASTLE_BQ

    if ep_str == "-":
        pos.ep_sq = -1
    else:
        ep_f = ord(ep_str[0]) - ord("a")
        ep_r = int(ep_str[1]) - 1
        ep_cand = (ep_r << 3) | ep_f
        # Only activate EP in Zobrist hash if a legal or pseudo-legal EP capture exists?
        # Wait: standard Polyglot hashes EP only if an opposing pawn can capture;
        # internal search hash can just hash pos.ep_sq consistently as long as make_move
        # sets pos.ep_sq iff a double push occurred (or matches FEN).
        pos.ep_sq = ep_cand

    pos.halfmove = int(half_str)
    pos.fullmove = int(full_str)
    pos.hash = compute_hash(pos)
    pos.pawn_hash = compute_pawn_hash(pos)
    pos.hist_ply = 0
    pos.search_ply = 0
    pos.hash_history[0] = pos.hash


cdef inline void _put_piece(Position* pos, int c, int p, int sq) noexcept nogil:
    cdef uint64_t bit = 1ULL << sq
    pos.pieces[c][p] |= bit
    pos.occ[c] |= bit
    pos.all_occ |= bit
    pos.mailbox[sq] = _mb_pack(c, p)
    pos.hash ^= ZOBRIST_PIECE[c][p][sq]
    if p == PAWN:
        pos.pawn_hash ^= ZOBRIST_PIECE[c][PAWN][sq]


cdef inline void _remove_piece(Position* pos, int c, int p, int sq) noexcept nogil:
    cdef uint64_t bit = 1ULL << sq
    pos.pieces[c][p] &= ~bit
    pos.occ[c] &= ~bit
    pos.all_occ &= ~bit
    pos.mailbox[sq] = NO_PIECE_MB
    pos.hash ^= ZOBRIST_PIECE[c][p][sq]
    if p == PAWN:
        pos.pawn_hash ^= ZOBRIST_PIECE[c][PAWN][sq]


cdef inline void _move_piece(Position* pos, int c, int p, int from_sq, int to_sq) noexcept nogil:
    cdef uint64_t ft = (1ULL << from_sq) | (1ULL << to_sq)
    pos.pieces[c][p] ^= ft
    pos.occ[c] ^= ft
    pos.all_occ ^= ft
    pos.mailbox[from_sq] = NO_PIECE_MB
    pos.mailbox[to_sq] = _mb_pack(c, p)
    pos.hash ^= ZOBRIST_PIECE[c][p][from_sq] ^ ZOBRIST_PIECE[c][p][to_sq]
    if p == PAWN:
        pos.pawn_hash ^= ZOBRIST_PIECE[c][PAWN][from_sq] ^ ZOBRIST_PIECE[c][PAWN][to_sq]


cdef bint make_move(Position* pos, uint32_t m) noexcept nogil:
    cdef int us = pos.side
    cdef int them = us ^ 1
    cdef int from_sq = move_from(m)
    cdef int to_sq = move_to(m)
    cdef int promo = move_promo(m)
    cdef int flag = move_flag(m)
    cdef int piece = move_piece(m)
    cdef int captured = move_captured(m)
    cdef int idx = pos.hist_ply

    # Save undo info
    pos.undo_stack[idx].hash = pos.hash
    pos.undo_stack[idx].pawn_hash = pos.pawn_hash
    pos.undo_stack[idx].castling = <uint8_t>pos.castling
    pos.undo_stack[idx].ep_sq = <int8_t>pos.ep_sq
    pos.undo_stack[idx].halfmove = <uint16_t>pos.halfmove
    pos.undo_stack[idx].fullmove = <uint16_t>pos.fullmove
    pos.undo_stack[idx].captured = <uint8_t>captured

    # Clear old EP hash
    if pos.ep_sq >= 0:
        pos.hash ^= ZOBRIST_EP[pos.ep_sq & 7]
        pos.ep_sq = -1

    # Remove captured piece (non-EP)
    if captured != NO_PIECE and flag != FLAG_EP:
        _remove_piece(pos, them, captured, to_sq)

    # Move piece
    _move_piece(pos, us, piece, from_sq, to_sq)

    # Handle special flags
    cdef int ep_cap_sq, rook_from, rook_to
    if flag == FLAG_EP:
        ep_cap_sq = to_sq - 8 if us == WHITE else to_sq + 8
        _remove_piece(pos, them, PAWN, ep_cap_sq)
    elif flag == FLAG_CASTLE:
        if to_sq == 6:    # e1g1
            rook_from = 7; rook_to = 5
        elif to_sq == 2:  # e1c1
            rook_from = 0; rook_to = 3
        elif to_sq == 62: # e8g8
            rook_from = 63; rook_to = 61
        else:             # e8c8 (58)
            rook_from = 56; rook_to = 59
        _move_piece(pos, us, ROOK, rook_from, rook_to)
    elif flag == FLAG_DOUBLE:
        pos.ep_sq = (from_sq + to_sq) >> 1
        pos.hash ^= ZOBRIST_EP[pos.ep_sq & 7]

    # Promotion
    if promo != NO_PIECE:
        _remove_piece(pos, us, PAWN, to_sq)
        _put_piece(pos, us, promo, to_sq)

    # Update castling rights
    cdef int new_castling = pos.castling & CASTLING_MASK[from_sq] & CASTLING_MASK[to_sq]
    if new_castling != pos.castling:
        pos.hash ^= ZOBRIST_CASTLING[pos.castling & 15] ^ ZOBRIST_CASTLING[new_castling & 15]
        pos.castling = new_castling

    # Halfmove & fullmove
    if piece == PAWN or captured != NO_PIECE or flag == FLAG_EP:
        pos.halfmove = 0
    else:
        pos.halfmove += 1
    if us == BLACK:
        pos.fullmove += 1

    # Switch side
    pos.side = them
    pos.hash ^= ZOBRIST_SIDE

    pos.hist_ply = idx + 1
    pos.search_ply += 1
    pos.hash_history[pos.hist_ply] = pos.hash

    # Verify king is not left in check
    cdef uint64_t kbb = pos.pieces[us][KING]
    if kbb == 0 or is_square_attacked(pos, lsb64(kbb), them):
        unmake_move(pos, m)
        return False
    return True


cdef void unmake_move(Position* pos, uint32_t m) noexcept nogil:
    cdef int them = pos.side
    cdef int us = them ^ 1
    cdef int from_sq = move_from(m)
    cdef int to_sq = move_to(m)
    cdef int promo = move_promo(m)
    cdef int flag = move_flag(m)
    cdef int piece = move_piece(m)
    cdef int captured = move_captured(m)
    cdef int idx = pos.hist_ply - 1

    pos.hist_ply = idx
    pos.search_ply -= 1
    pos.side = us

    # Undo promotion or move piece back
    if promo != NO_PIECE:
        _remove_piece(pos, us, promo, to_sq)
        _put_piece(pos, us, PAWN, from_sq)
    else:
        _move_piece(pos, us, piece, to_sq, from_sq)

    cdef int ep_cap_sq, rook_from, rook_to
    if flag == FLAG_EP:
        ep_cap_sq = to_sq - 8 if us == WHITE else to_sq + 8
        _put_piece(pos, them, PAWN, ep_cap_sq)
    elif flag == FLAG_CASTLE:
        if to_sq == 6:
            rook_from = 7; rook_to = 5
        elif to_sq == 2:
            rook_from = 0; rook_to = 3
        elif to_sq == 62:
            rook_from = 63; rook_to = 61
        else:
            rook_from = 56; rook_to = 59
        _move_piece(pos, us, ROOK, rook_to, rook_from)
    elif captured != NO_PIECE:
        _put_piece(pos, them, captured, to_sq)

    # Restore exact saved fields
    pos.hash = pos.undo_stack[idx].hash
    pos.pawn_hash = pos.undo_stack[idx].pawn_hash
    pos.castling = <int>pos.undo_stack[idx].castling
    pos.ep_sq = <int>pos.undo_stack[idx].ep_sq
    pos.halfmove = <int>pos.undo_stack[idx].halfmove
    pos.fullmove = <int>pos.undo_stack[idx].fullmove


cdef void make_null_move(Position* pos) noexcept nogil:
    cdef int idx = pos.hist_ply
    pos.undo_stack[idx].hash = pos.hash
    pos.undo_stack[idx].pawn_hash = pos.pawn_hash
    pos.undo_stack[idx].castling = <uint8_t>pos.castling
    pos.undo_stack[idx].ep_sq = <int8_t>pos.ep_sq
    pos.undo_stack[idx].halfmove = <uint16_t>pos.halfmove
    pos.undo_stack[idx].fullmove = <uint16_t>pos.fullmove
    pos.undo_stack[idx].captured = <uint8_t>NO_PIECE

    if pos.ep_sq >= 0:
        pos.hash ^= ZOBRIST_EP[pos.ep_sq & 7]
        pos.ep_sq = -1

    pos.side ^= 1
    pos.hash ^= ZOBRIST_SIDE
    pos.halfmove += 1
    pos.hist_ply = idx + 1
    pos.search_ply += 1
    pos.hash_history[pos.hist_ply] = pos.hash


cdef void unmake_null_move(Position* pos) noexcept nogil:
    cdef int idx = pos.hist_ply - 1
    pos.hist_ply = idx
    pos.search_ply -= 1
    pos.side ^= 1
    pos.hash = pos.undo_stack[idx].hash
    pos.ep_sq = <int>pos.undo_stack[idx].ep_sq
    pos.halfmove = <int>pos.undo_stack[idx].halfmove


cdef inline int _cap_piece(Position* pos, int sq) noexcept nogil:
    cdef uint8_t mb = pos.mailbox[sq]
    if mb == NO_PIECE_MB:
        return NO_PIECE
    return _mb_piece(mb)


cdef int _generate_moves_impl(Position* pos, uint32_t* moves, bint tactical_only) noexcept nogil:
    cdef int count = 0
    cdef int us = pos.side
    cdef int them = us ^ 1
    cdef uint64_t our_occ = pos.occ[us]
    cdef uint64_t their_occ = pos.occ[them]
    cdef uint64_t all_occ = pos.all_occ
    cdef uint64_t empty = ~all_occ
    cdef uint64_t target_mask = their_occ if tactical_only else ~our_occ
    cdef uint64_t bb, atk, promo_rank, start_rank
    cdef int from_sq, to_sq, cap, push_dir, ptype

    # Pawns
    cdef uint64_t pawns = pos.pieces[us][PAWN]
    if us == WHITE:
        push_dir = 8
        promo_rank = 0xFF00000000000000ULL
        start_rank = 0x000000000000FF00ULL
    else:
        push_dir = -8
        promo_rank = 0x00000000000000FFULL
        start_rank = 0x00FF000000000000ULL

    # Single pawn pushes
    cdef uint64_t single_pushes = ((pawns << 8) if us == WHITE else (pawns >> 8)) & empty
    cdef uint64_t push_promos = single_pushes & promo_rank
    cdef uint64_t quiet_pushes = single_pushes & ~promo_rank
    cdef uint64_t double_src = 0
    cdef uint64_t double_pushes = 0

    bb = push_promos
    while bb:
        to_sq = pop_lsb64(&bb)
        from_sq = to_sq - push_dir
        moves[count] = encode_move(from_sq, to_sq, QUEEN, FLAG_NORMAL, PAWN, NO_PIECE); count += 1
        moves[count] = encode_move(from_sq, to_sq, ROOK, FLAG_NORMAL, PAWN, NO_PIECE); count += 1
        moves[count] = encode_move(from_sq, to_sq, BISHOP, FLAG_NORMAL, PAWN, NO_PIECE); count += 1
        moves[count] = encode_move(from_sq, to_sq, KNIGHT, FLAG_NORMAL, PAWN, NO_PIECE); count += 1

    if not tactical_only:
        bb = quiet_pushes
        while bb:
            to_sq = pop_lsb64(&bb)
            from_sq = to_sq - push_dir
            moves[count] = encode_move(from_sq, to_sq, NO_PIECE, FLAG_NORMAL, PAWN, NO_PIECE)
            count += 1

        # Double pawn pushes
        double_src = (((pawns & start_rank) << 8) if us == WHITE else ((pawns & start_rank) >> 8)) & empty
        double_pushes = ((double_src << 8) if us == WHITE else (double_src >> 8)) & empty
        bb = double_pushes
        while bb:
            to_sq = pop_lsb64(&bb)
            from_sq = to_sq - 2 * push_dir
            moves[count] = encode_move(from_sq, to_sq, NO_PIECE, FLAG_DOUBLE, PAWN, NO_PIECE)
            count += 1

    # Pawn captures
    bb = pawns
    while bb:
        from_sq = pop_lsb64(&bb)
        atk = PAWN_ATTACKS[us][from_sq] & their_occ
        while atk:
            to_sq = pop_lsb64(&atk)
            cap = _cap_piece(pos, to_sq)
            if (1ULL << to_sq) & promo_rank:
                moves[count] = encode_move(from_sq, to_sq, QUEEN, FLAG_NORMAL, PAWN, cap); count += 1
                moves[count] = encode_move(from_sq, to_sq, ROOK, FLAG_NORMAL, PAWN, cap); count += 1
                moves[count] = encode_move(from_sq, to_sq, BISHOP, FLAG_NORMAL, PAWN, cap); count += 1
                moves[count] = encode_move(from_sq, to_sq, KNIGHT, FLAG_NORMAL, PAWN, cap); count += 1
            else:
                moves[count] = encode_move(from_sq, to_sq, NO_PIECE, FLAG_NORMAL, PAWN, cap)
                count += 1

    # En passant
    if pos.ep_sq >= 0:
        bb = PAWN_ATTACKS[them][pos.ep_sq] & pawns
        while bb:
            from_sq = pop_lsb64(&bb)
            moves[count] = encode_move(from_sq, pos.ep_sq, NO_PIECE, FLAG_EP, PAWN, PAWN)
            count += 1

    # Knights
    bb = pos.pieces[us][KNIGHT]
    while bb:
        from_sq = pop_lsb64(&bb)
        atk = KNIGHT_ATTACKS[from_sq] & target_mask
        while atk:
            to_sq = pop_lsb64(&atk)
            moves[count] = encode_move(from_sq, to_sq, NO_PIECE, FLAG_NORMAL, KNIGHT, _cap_piece(pos, to_sq))
            count += 1

    # Bishops
    bb = pos.pieces[us][BISHOP]
    while bb:
        from_sq = pop_lsb64(&bb)
        atk = bishop_attacks(from_sq, all_occ) & target_mask
        while atk:
            to_sq = pop_lsb64(&atk)
            moves[count] = encode_move(from_sq, to_sq, NO_PIECE, FLAG_NORMAL, BISHOP, _cap_piece(pos, to_sq))
            count += 1

    # Rooks
    bb = pos.pieces[us][ROOK]
    while bb:
        from_sq = pop_lsb64(&bb)
        atk = rook_attacks(from_sq, all_occ) & target_mask
        while atk:
            to_sq = pop_lsb64(&atk)
            moves[count] = encode_move(from_sq, to_sq, NO_PIECE, FLAG_NORMAL, ROOK, _cap_piece(pos, to_sq))
            count += 1

    # Queens
    bb = pos.pieces[us][QUEEN]
    while bb:
        from_sq = pop_lsb64(&bb)
        atk = queen_attacks(from_sq, all_occ) & target_mask
        while atk:
            to_sq = pop_lsb64(&atk)
            moves[count] = encode_move(from_sq, to_sq, NO_PIECE, FLAG_NORMAL, QUEEN, _cap_piece(pos, to_sq))
            count += 1

    # King
    bb = pos.pieces[us][KING]
    if bb:
        from_sq = lsb64(bb)
        atk = KING_ATTACKS[from_sq] & target_mask
        while atk:
            to_sq = pop_lsb64(&atk)
            moves[count] = encode_move(from_sq, to_sq, NO_PIECE, FLAG_NORMAL, KING, _cap_piece(pos, to_sq))
            count += 1

        # Castling (quiet only)
        if not tactical_only and pos.castling != 0:
            if us == WHITE and from_sq == 4:
                if (pos.castling & CASTLE_WK) and (all_occ & ((1ULL << 5) | (1ULL << 6))) == 0:
                    if not is_square_attacked(pos, 4, BLACK) and not is_square_attacked(pos, 5, BLACK) and not is_square_attacked(pos, 6, BLACK):
                        moves[count] = encode_move(4, 6, NO_PIECE, FLAG_CASTLE, KING, NO_PIECE)
                        count += 1
                if (pos.castling & CASTLE_WQ) and (all_occ & ((1ULL << 1) | (1ULL << 2) | (1ULL << 3))) == 0:
                    if not is_square_attacked(pos, 4, BLACK) and not is_square_attacked(pos, 3, BLACK) and not is_square_attacked(pos, 2, BLACK):
                        moves[count] = encode_move(4, 2, NO_PIECE, FLAG_CASTLE, KING, NO_PIECE)
                        count += 1
            elif us == BLACK and from_sq == 60:
                if (pos.castling & CASTLE_BK) and (all_occ & ((1ULL << 61) | (1ULL << 62))) == 0:
                    if not is_square_attacked(pos, 60, WHITE) and not is_square_attacked(pos, 61, WHITE) and not is_square_attacked(pos, 62, WHITE):
                        moves[count] = encode_move(60, 62, NO_PIECE, FLAG_CASTLE, KING, NO_PIECE)
                        count += 1
                if (pos.castling & CASTLE_BQ) and (all_occ & ((1ULL << 57) | (1ULL << 58) | (1ULL << 59))) == 0:
                    if not is_square_attacked(pos, 60, WHITE) and not is_square_attacked(pos, 59, WHITE) and not is_square_attacked(pos, 58, WHITE):
                        moves[count] = encode_move(60, 58, NO_PIECE, FLAG_CASTLE, KING, NO_PIECE)
                        count += 1

    return count


cdef int generate_pseudo_moves(Position* pos, uint32_t* moves) noexcept nogil:
    return _generate_moves_impl(pos, moves, False)


cdef int generate_pseudo_tactical(Position* pos, uint32_t* moves) noexcept nogil:
    return _generate_moves_impl(pos, moves, True)


cdef int generate_legal_moves(Position* pos, uint32_t* moves) noexcept nogil:
    cdef uint32_t pseudo[256]
    cdef int n = generate_pseudo_moves(pos, pseudo)
    cdef int legal_n = 0
    cdef int i
    for i in range(n):
        if make_move(pos, pseudo[i]):
            unmake_move(pos, pseudo[i])
            moves[legal_n] = pseudo[i]
            legal_n += 1
    return legal_n


cdef bint is_repetition(Position* pos, int min_count) noexcept nogil:
    cdef int end = pos.hist_ply
    cdef int start = end - pos.halfmove
    if start < 0:
        start = 0
    cdef int count = 1
    cdef int i = end - 2
    cdef uint64_t h = pos.hash
    while i >= start:
        if pos.hash_history[i] == h:
            count += 1
            if count >= min_count:
                return True
        i -= 2
    return False


cdef bint is_insufficient_material(Position* pos) noexcept nogil:
    if (pos.pieces[WHITE][PAWN] | pos.pieces[BLACK][PAWN] |
        pos.pieces[WHITE][ROOK] | pos.pieces[BLACK][ROOK] |
        pos.pieces[WHITE][QUEEN] | pos.pieces[BLACK][QUEEN]) != 0:
        return False

    cdef int wn = popcount64(pos.pieces[WHITE][KNIGHT])
    cdef int bn = popcount64(pos.pieces[BLACK][KNIGHT])
    cdef int wb = popcount64(pos.pieces[WHITE][BISHOP])
    cdef int bb_cnt = popcount64(pos.pieces[BLACK][BISHOP])
    cdef int total_minors = wn + bn + wb + bb_cnt

    if total_minors <= 1:
        return True
    if wn == 0 and bn == 0 and wb == 1 and bb_cnt == 1:
        # Insufficient only if both bishops are on the same square color
        if ((pos.pieces[WHITE][BISHOP] & DARK_SQUARES) != 0) == ((pos.pieces[BLACK][BISHOP] & DARK_SQUARES) != 0):
            return True
    return False


cdef bint is_draw(Position* pos) noexcept nogil:
    if pos.halfmove >= 100:
        # Caller/search checks checkmate precedence when no legal moves exist
        return True
    if is_repetition(pos, 3):
        return True
    return is_insufficient_material(pos)


cdef bint has_non_pawn_material(Position* pos, int side) noexcept nogil:
    return (pos.pieces[side][KNIGHT] | pos.pieces[side][BISHOP] | pos.pieces[side][ROOK] | pos.pieces[side][QUEEN]) != 0


cdef uint64_t perft(Position* pos, int depth) noexcept nogil:
    if depth == 0:
        return 1
    cdef uint32_t moves[256]
    cdef int n = generate_pseudo_moves(pos, moves)
    cdef uint64_t nodes = 0
    cdef int i
    if depth == 1:
        for i in range(n):
            if make_move(pos, moves[i]):
                unmake_move(pos, moves[i])
                nodes += 1
        return nodes
    for i in range(n):
        if make_move(pos, moves[i]):
            nodes += perft(pos, depth - 1)
            unmake_move(pos, moves[i])
    return nodes


cdef bint _verify_zobrist_perft(Position* pos, int depth) noexcept nogil:
    if pos.hash != compute_hash(pos) or pos.pawn_hash != compute_pawn_hash(pos):
        return False
    if depth == 0:
        return True
    cdef uint32_t moves[256]
    cdef int n = generate_pseudo_moves(pos, moves)
    cdef int i
    cdef uint64_t prev_h = pos.hash
    cdef uint64_t prev_ph = pos.pawn_hash
    for i in range(n):
        if make_move(pos, moves[i]):
            if not _verify_zobrist_perft(pos, depth - 1):
                unmake_move(pos, moves[i])
                return False
            unmake_move(pos, moves[i])
            if pos.hash != prev_h or pos.pawn_hash != prev_ph:
                return False
    return True


def move_to_uci(uint32_t m) -> str:
    if m == MOVE_NONE:
        return "0000"
    cdef int f = move_from(m)
    cdef int t = move_to(m)
    cdef int p = move_promo(m)
    s = chr(ord("a") + (f & 7)) + str((f >> 3) + 1) + chr(ord("a") + (t & 7)) + str((t >> 3) + 1)
    if p == KNIGHT:
        s += "n"
    elif p == BISHOP:
        s += "b"
    elif p == ROOK:
        s += "r"
    elif p == QUEEN:
        s += "q"
    return s


cdef class PyPosition:
    cdef Position pos
    cdef list move_history

    def __init__(self, str fen=None):
        self.move_history = []
        if fen is None:
            pos_init_start(&self.pos)
        else:
            pos_set_fen(&self.pos, fen.encode("ascii"))

    def set_fen(self, str fen) -> None:
        self.move_history.clear()
        pos_set_fen(&self.pos, fen.encode("ascii"))

    def set_startpos(self) -> None:
        self.move_history.clear()
        pos_init_start(&self.pos)

    def perft(self, int depth) -> int:
        cdef uint64_t res
        with nogil:
            res = perft(&self.pos, depth)
        return <int>res

    def verify_zobrist_perft(self, int depth) -> bool:
        cdef bint ok
        with nogil:
            ok = _verify_zobrist_perft(&self.pos, depth)
        return bool(ok)

    def legal_moves_uci(self) -> list[str]:
        cdef uint32_t moves[256]
        cdef int n = generate_legal_moves(&self.pos, moves)
        return [move_to_uci(moves[i]) for i in range(n)]

    def push_uci(self, str uci) -> None:
        cdef uint32_t moves[256]
        cdef int n = generate_legal_moves(&self.pos, moves)
        cdef int i
        for i in range(n):
            if move_to_uci(moves[i]) == uci:
                make_move(&self.pos, moves[i])
                self.move_history.append(moves[i])
                return
        raise ValueError(f"Illegal UCI move '{uci}'")

    def pop(self) -> None:
        if not self.move_history:
            raise IndexError("No moves to pop")
        cdef uint32_t m = <uint32_t>self.move_history.pop()
        unmake_move(&self.pos, m)

    def castling_rights_str(self) -> str:
        s = ""
        if self.pos.castling & CASTLE_WK:
            s += "K"
        if self.pos.castling & CASTLE_WQ:
            s += "Q"
        if self.pos.castling & CASTLE_BK:
            s += "k"
        if self.pos.castling & CASTLE_BQ:
            s += "q"
        return s or "-"

    def is_in_check(self) -> bool:
        return bool(in_check(&self.pos))

    def is_checkmate(self) -> bool:
        if not in_check(&self.pos):
            return False
        cdef uint32_t moves[256]
        return generate_legal_moves(&self.pos, moves) == 0

    def is_stalemate(self) -> bool:
        if in_check(&self.pos):
            return False
        cdef uint32_t moves[256]
        return generate_legal_moves(&self.pos, moves) == 0

    def is_insufficient_material(self) -> bool:
        return bool(is_insufficient_material(&self.pos))

    def is_draw(self) -> bool:
        cdef uint32_t moves[256]
        if in_check(&self.pos) and generate_legal_moves(&self.pos, moves) == 0:
            return False
        return bool(is_draw(&self.pos))

    @property
    def side(self) -> int:
        return self.pos.side

    @property
    def halfmove(self) -> int:
        return self.pos.halfmove

    @property
    def fullmove(self) -> int:
        return self.pos.fullmove

    @property
    def hash(self) -> int:
        return self.pos.hash

    @property
    def pawn_hash(self) -> int:
        return self.pos.pawn_hash

    def fen(self) -> str:
        piece_chars = [
            ["P", "N", "B", "R", "Q", "K"],
            ["p", "n", "b", "r", "q", "k"],
        ]
        rows = []
        cdef int r, f, sq, empty
        cdef uint8_t mb
        for r in range(7, -1, -1):
            row = []
            empty = 0
            for f in range(8):
                sq = (r << 3) | f
                mb = self.pos.mailbox[sq]
                if mb == NO_PIECE_MB:
                    empty += 1
                else:
                    if empty > 0:
                        row.append(str(empty))
                        empty = 0
                    row.append(piece_chars[_mb_side(mb)][_mb_piece(mb)])
            if empty > 0:
                row.append(str(empty))
            rows.append("".join(row))
        side_s = "w" if self.pos.side == WHITE else "b"
        castle_s = self.castling_rights_str()
        if self.pos.ep_sq < 0:
            ep_s = "-"
        else:
            ep_s = chr(ord("a") + (self.pos.ep_sq & 7)) + str((self.pos.ep_sq >> 3) + 1)
        return f"{'/'.join(rows)} {side_s} {castle_s} {ep_s} {self.pos.halfmove} {self.pos.fullmove}"
