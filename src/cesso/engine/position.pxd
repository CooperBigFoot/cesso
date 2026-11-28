from libc.stdint cimport int8_t, uint8_t, uint16_t, uint32_t, uint64_t
from cesso.engine.attacks cimport (
    WHITE, BLACK, PAWN, KNIGHT, BISHOP, ROOK, QUEEN, KING, NO_PIECE,
    PAWN_ATTACKS, KNIGHT_ATTACKS, KING_ATTACKS,
    rook_attacks, bishop_attacks, queen_attacks, lsb64,
)

cdef enum:
    MAX_PLY = 256
    MAX_GAME_HIST = 2048
    MAX_MOVES = 256
    NO_PIECE_MB = 15

    FLAG_NORMAL = 0
    FLAG_EP = 1
    FLAG_CASTLE = 2
    FLAG_DOUBLE = 3

    CASTLE_WK = 1
    CASTLE_WQ = 2
    CASTLE_BK = 4
    CASTLE_BQ = 8

    MOVE_NONE = 0

cdef inline uint32_t encode_move(
    int from_sq, int to_sq, int promo, int flag, int piece, int captured
) noexcept nogil:
    return (
        (<uint32_t>from_sq)
        | ((<uint32_t>to_sq) << 6)
        | ((<uint32_t>promo) << 12)
        | ((<uint32_t>flag) << 15)
        | ((<uint32_t>piece) << 17)
        | ((<uint32_t>captured) << 20)
    )

cdef inline int move_from(uint32_t m) noexcept nogil:
    return <int>(m & 0x3F)

cdef inline int move_to(uint32_t m) noexcept nogil:
    return <int>((m >> 6) & 0x3F)

cdef inline int move_promo(uint32_t m) noexcept nogil:
    return <int>((m >> 12) & 0x7)

cdef inline int move_flag(uint32_t m) noexcept nogil:
    return <int>((m >> 15) & 0x3)

cdef inline int move_piece(uint32_t m) noexcept nogil:
    return <int>((m >> 17) & 0x7)

cdef inline int move_captured(uint32_t m) noexcept nogil:
    return <int>((m >> 20) & 0x7)

cdef inline bint move_is_tactical(uint32_t m) noexcept nogil:
    return move_captured(m) != NO_PIECE or move_promo(m) != NO_PIECE or move_flag(m) == FLAG_EP


cdef struct UndoInfo:
    uint64_t hash
    uint64_t pawn_hash
    uint8_t castling
    int8_t ep_sq
    uint16_t halfmove
    uint16_t fullmove
    uint8_t captured


cdef struct Position:
    uint64_t pieces[2][6]
    uint64_t occ[2]
    uint64_t all_occ
    uint8_t mailbox[64]
    int side
    int castling
    int ep_sq
    int halfmove
    int fullmove
    uint64_t hash
    uint64_t pawn_hash
    int hist_ply
    int search_ply
    uint64_t hash_history[2048]
    UndoInfo undo_stack[2048]


cdef inline bint is_square_attacked(Position* pos, int sq, int by_side) noexcept nogil:
    cdef uint64_t occ = pos.all_occ
    if PAWN_ATTACKS[by_side ^ 1][sq] & pos.pieces[by_side][PAWN]:
        return True
    if KNIGHT_ATTACKS[sq] & pos.pieces[by_side][KNIGHT]:
        return True
    if KING_ATTACKS[sq] & pos.pieces[by_side][KING]:
        return True
    if bishop_attacks(sq, occ) & (pos.pieces[by_side][BISHOP] | pos.pieces[by_side][QUEEN]):
        return True
    if rook_attacks(sq, occ) & (pos.pieces[by_side][ROOK] | pos.pieces[by_side][QUEEN]):
        return True
    return False


cdef inline bint in_check(Position* pos) noexcept nogil:
    cdef uint64_t kbb = pos.pieces[pos.side][KING]
    if kbb == 0:
        return False
    return is_square_attacked(pos, lsb64(kbb), pos.side ^ 1)


cdef void pos_init_start(Position* pos) noexcept nogil
cdef void pos_set_fen(Position* pos, bytes fen_bytes) except *
cdef uint64_t compute_hash(Position* pos) noexcept nogil
cdef uint64_t compute_pawn_hash(Position* pos) noexcept nogil
cdef bint make_move(Position* pos, uint32_t m) noexcept nogil
cdef void unmake_move(Position* pos, uint32_t m) noexcept nogil
cdef void make_null_move(Position* pos) noexcept nogil
cdef void unmake_null_move(Position* pos) noexcept nogil
cdef int generate_pseudo_moves(Position* pos, uint32_t* moves) noexcept nogil
cdef int generate_pseudo_tactical(Position* pos, uint32_t* moves) noexcept nogil
cdef int generate_legal_moves(Position* pos, uint32_t* moves) noexcept nogil
cdef bint is_repetition(Position* pos, int min_count) noexcept nogil
cdef bint is_insufficient_material(Position* pos) noexcept nogil
cdef bint is_draw(Position* pos) noexcept nogil
cdef bint has_non_pawn_material(Position* pos, int side) noexcept nogil
cdef uint64_t perft(Position* pos, int depth) noexcept nogil
