from libc.stdint cimport uint8_t, uint16_t, uint32_t, uint64_t

cdef enum:
    WHITE = 0
    BLACK = 1

cdef enum:
    PAWN = 0
    KNIGHT = 1
    BISHOP = 2
    ROOK = 3
    QUEEN = 4
    KING = 5
    NO_PIECE = 6

cdef uint64_t FILE_A
cdef uint64_t FILE_B
cdef uint64_t FILE_G
cdef uint64_t FILE_H
cdef uint64_t RANK_1
cdef uint64_t RANK_2
cdef uint64_t RANK_3
cdef uint64_t RANK_4
cdef uint64_t RANK_5
cdef uint64_t RANK_6
cdef uint64_t RANK_7
cdef uint64_t RANK_8
cdef uint64_t DARK_SQUARES
cdef uint64_t LIGHT_SQUARES

cdef uint64_t PAWN_ATTACKS[2][64]
cdef uint64_t KNIGHT_ATTACKS[64]
cdef uint64_t KING_ATTACKS[64]
cdef uint64_t BETWEEN_BB[64][64]
cdef uint64_t LINE_BB[64][64]
cdef uint64_t FILE_MASKS[8]
cdef uint64_t RANK_MASKS[8]
cdef uint64_t ADJACENT_FILES[8]
cdef uint64_t PASSED_MASK[2][64]

cdef uint64_t ROOK_MASKS[64]
cdef uint64_t ROOK_MAGICS[64]
cdef uint8_t ROOK_SHIFTS[64]
cdef uint32_t ROOK_OFFSETS[64]
cdef uint64_t ROOK_TABLE[102400]

cdef uint64_t BISHOP_MASKS[64]
cdef uint64_t BISHOP_MAGICS[64]
cdef uint8_t BISHOP_SHIFTS[64]
cdef uint32_t BISHOP_OFFSETS[64]
cdef uint64_t BISHOP_TABLE[5248]

cdef uint64_t ZOBRIST_PIECE[2][6][64]
cdef uint64_t ZOBRIST_CASTLING[16]
cdef uint64_t ZOBRIST_EP[8]
cdef uint64_t ZOBRIST_SIDE
cdef int DEBRUIJN_64[64]

cdef inline int popcount64(uint64_t b) noexcept nogil:
    b = b - ((b >> 1) & 0x5555555555555555ULL)
    b = (b & 0x3333333333333333ULL) + ((b >> 2) & 0x3333333333333333ULL)
    return <int>((((b + (b >> 4)) & 0x0F0F0F0F0F0F0F0FULL) * 0x0101010101010101ULL) >> 56)

cdef inline int lsb64(uint64_t b) noexcept nogil:
    cdef uint64_t isolated = b & (~b + 1ULL)
    return DEBRUIJN_64[(isolated * 0x03F79D71B4CB0A89ULL) >> 58]

cdef inline int pop_lsb64(uint64_t* b) noexcept nogil:
    cdef uint64_t v = b[0]
    cdef uint64_t isolated = v & (~v + 1ULL)
    b[0] = v & (v - 1ULL)
    return DEBRUIJN_64[(isolated * 0x03F79D71B4CB0A89ULL) >> 58]

cdef inline uint64_t rook_attacks(int sq, uint64_t occ) noexcept nogil:
    cdef uint64_t masked = occ & ROOK_MASKS[sq]
    cdef uint32_t idx = <uint32_t>((masked * ROOK_MAGICS[sq]) >> ROOK_SHIFTS[sq])
    return ROOK_TABLE[ROOK_OFFSETS[sq] + idx]

cdef inline uint64_t bishop_attacks(int sq, uint64_t occ) noexcept nogil:
    cdef uint64_t masked = occ & BISHOP_MASKS[sq]
    cdef uint32_t idx = <uint32_t>((masked * BISHOP_MAGICS[sq]) >> BISHOP_SHIFTS[sq])
    return BISHOP_TABLE[BISHOP_OFFSETS[sq] + idx]

cdef inline uint64_t queen_attacks(int sq, uint64_t occ) noexcept nogil:
    return rook_attacks(sq, occ) | bishop_attacks(sq, occ)

cdef void ensure_initialized() noexcept nogil
