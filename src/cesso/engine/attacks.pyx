# cython: language_level=3, boundscheck=False, wraparound=False, cdivision=True
from libc.stdint cimport uint8_t, uint16_t, uint32_t, uint64_t
from libc.string cimport memset

cdef uint64_t FILE_A = 0x0101010101010101ULL
cdef uint64_t FILE_B = 0x0202020202020202ULL
cdef uint64_t FILE_G = 0x4040404040404040ULL
cdef uint64_t FILE_H = 0x8080808080808080ULL
cdef uint64_t RANK_1 = 0x00000000000000FFULL
cdef uint64_t RANK_2 = 0x000000000000FF00ULL
cdef uint64_t RANK_3 = 0x0000000000FF0000ULL
cdef uint64_t RANK_4 = 0x00000000FF000000ULL
cdef uint64_t RANK_5 = 0x000000FF00000000ULL
cdef uint64_t RANK_6 = 0x0000FF0000000000ULL
cdef uint64_t RANK_7 = 0x00FF000000000000ULL
cdef uint64_t RANK_8 = 0xFF00000000000000ULL
cdef uint64_t DARK_SQUARES = 0xAA55AA55AA55AA55ULL
cdef uint64_t LIGHT_SQUARES = 0x55AA55AA55AA55AAULL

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

cdef bint _INITIALIZED = False


cdef inline uint64_t _splitmix64(uint64_t* state) noexcept nogil:
    state[0] += 0x9E3779B97F4A7C15ULL
    cdef uint64_t z = state[0]
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL
    return z ^ (z >> 31)


cdef inline uint64_t _random_sparse64(uint64_t* state) noexcept nogil:
    return _splitmix64(state) & _splitmix64(state) & _splitmix64(state)


cdef uint64_t _rook_mask(int sq) noexcept nogil:
    cdef int r = sq >> 3
    cdef int f = sq & 7
    cdef int i
    cdef uint64_t mask = 0
    for i in range(r + 1, 7):
        mask |= (1ULL << ((i << 3) | f))
    for i in range(r - 1, 0, -1):
        mask |= (1ULL << ((i << 3) | f))
    for i in range(f + 1, 7):
        mask |= (1ULL << ((r << 3) | i))
    for i in range(f - 1, 0, -1):
        mask |= (1ULL << ((r << 3) | i))
    return mask


cdef uint64_t _bishop_mask(int sq) noexcept nogil:
    cdef int r = sq >> 3
    cdef int f = sq & 7
    cdef int nr, nf
    cdef uint64_t mask = 0
    nr = r + 1; nf = f + 1
    while nr <= 6 and nf <= 6:
        mask |= (1ULL << ((nr << 3) | nf))
        nr += 1; nf += 1
    nr = r + 1; nf = f - 1
    while nr <= 6 and nf >= 1:
        mask |= (1ULL << ((nr << 3) | nf))
        nr += 1; nf -= 1
    nr = r - 1; nf = f + 1
    while nr >= 1 and nf <= 6:
        mask |= (1ULL << ((nr << 3) | nf))
        nr -= 1; nf += 1
    nr = r - 1; nf = f - 1
    while nr >= 1 and nf >= 1:
        mask |= (1ULL << ((nr << 3) | nf))
        nr -= 1; nf -= 1
    return mask


cdef uint64_t _slow_rook_attacks(int sq, uint64_t occ) noexcept nogil:
    cdef int r = sq >> 3
    cdef int f = sq & 7
    cdef int i
    cdef uint64_t bit
    cdef uint64_t atk = 0
    for i in range(r + 1, 8):
        bit = 1ULL << ((i << 3) | f)
        atk |= bit
        if occ & bit:
            break
    for i in range(r - 1, -1, -1):
        bit = 1ULL << ((i << 3) | f)
        atk |= bit
        if occ & bit:
            break
    for i in range(f + 1, 8):
        bit = 1ULL << ((r << 3) | i)
        atk |= bit
        if occ & bit:
            break
    for i in range(f - 1, -1, -1):
        bit = 1ULL << ((r << 3) | i)
        atk |= bit
        if occ & bit:
            break
    return atk


cdef uint64_t _slow_bishop_attacks(int sq, uint64_t occ) noexcept nogil:
    cdef int r = sq >> 3
    cdef int f = sq & 7
    cdef int nr, nf
    cdef uint64_t bit
    cdef uint64_t atk = 0
    nr = r + 1; nf = f + 1
    while nr < 8 and nf < 8:
        bit = 1ULL << ((nr << 3) | nf)
        atk |= bit
        if occ & bit:
            break
        nr += 1; nf += 1
    nr = r + 1; nf = f - 1
    while nr < 8 and nf >= 0:
        bit = 1ULL << ((nr << 3) | nf)
        atk |= bit
        if occ & bit:
            break
        nr += 1; nf -= 1
    nr = r - 1; nf = f + 1
    while nr >= 0 and nf < 8:
        bit = 1ULL << ((nr << 3) | nf)
        atk |= bit
        if occ & bit:
            break
        nr -= 1; nf += 1
    nr = r - 1; nf = f - 1
    while nr >= 0 and nf >= 0:
        bit = 1ULL << ((nr << 3) | nf)
        atk |= bit
        if occ & bit:
            break
        nr -= 1; nf -= 1
    return atk


cdef void _init_slider_magics(bint is_rook, uint64_t* rng_state) noexcept nogil:
    cdef uint64_t occupancies[4096]
    cdef uint64_t references[4096]
    cdef uint64_t used[4096]
    cdef uint32_t epoch[4096]
    cdef uint32_t cur_epoch = 0
    cdef uint32_t offset = 0
    cdef int sq, bits, n_occ, i, j, fail
    cdef uint64_t mask, sub, magic, idx
    cdef uint8_t shift

    memset(epoch, 0, sizeof(epoch))

    for sq in range(64):
        mask = _rook_mask(sq) if is_rook else _bishop_mask(sq)
        bits = popcount64(mask)
        shift = <uint8_t>(64 - bits)
        n_occ = 1 << bits

        # Enumerate subsets via Carry-Rippler trick
        sub = 0
        for i in range(n_occ):
            occupancies[i] = sub
            references[i] = _slow_rook_attacks(sq, sub) if is_rook else _slow_bishop_attacks(sq, sub)
            sub = (sub - mask) & mask

        while True:
            magic = _random_sparse64(rng_state)
            if popcount64((mask * magic) & 0xFF00000000000000ULL) < 6:
                continue
            cur_epoch += 1
            if cur_epoch == 0:
                memset(epoch, 0, sizeof(epoch))
                cur_epoch = 1
            fail = 0
            for i in range(n_occ):
                idx = (occupancies[i] * magic) >> shift
                if epoch[idx] != cur_epoch:
                    epoch[idx] = cur_epoch
                    used[idx] = references[i]
                elif used[idx] != references[i]:
                    fail = 1
                    break
            if fail == 0:
                break

        if is_rook:
            ROOK_MASKS[sq] = mask
            ROOK_MAGICS[sq] = magic
            ROOK_SHIFTS[sq] = shift
            ROOK_OFFSETS[sq] = offset
            for i in range(n_occ):
                idx = (occupancies[i] * magic) >> shift
                ROOK_TABLE[offset + <uint32_t>idx] = references[i]
        else:
            BISHOP_MASKS[sq] = mask
            BISHOP_MAGICS[sq] = magic
            BISHOP_SHIFTS[sq] = shift
            BISHOP_OFFSETS[sq] = offset
            for i in range(n_occ):
                idx = (occupancies[i] * magic) >> shift
                BISHOP_TABLE[offset + <uint32_t>idx] = references[i]

        offset += <uint32_t>n_occ


cdef void ensure_initialized() noexcept nogil:
    global _INITIALIZED, ZOBRIST_SIDE
    if _INITIALIZED:
        return

    cdef int i, sq, sq2, r, f, r2, f2, dr, df, nr, nf, c, p
    cdef uint64_t bb, m
    cdef int kdr[8]
    cdef int kdf[8]
    kdr[:] = [-2, -2, -1, -1, 1, 1, 2, 2]
    kdf[:] = [-1, 1, -2, 2, -2, 2, -1, 1]

    # De Bruijn lookup
    for i in range(64):
        DEBRUIJN_64[((1ULL << i) * 0x03F79D71B4CB0A89ULL) >> 58] = i

    # File / Rank / Adjacent masks
    for i in range(8):
        FILE_MASKS[i] = FILE_A << i
        RANK_MASKS[i] = RANK_1 << (i * 8)
    for i in range(8):
        m = 0
        if i > 0:
            m |= FILE_MASKS[i - 1]
        if i < 7:
            m |= FILE_MASKS[i + 1]
        ADJACENT_FILES[i] = m

    # Leaper & pawn attack tables + passed pawn masks
    for sq in range(64):
        r = sq >> 3
        f = sq & 7

        # White pawn attacks (moving up: r+1)
        m = 0
        if r < 7:
            if f > 0:
                m |= 1ULL << (((r + 1) << 3) | (f - 1))
            if f < 7:
                m |= 1ULL << (((r + 1) << 3) | (f + 1))
        PAWN_ATTACKS[WHITE][sq] = m

        # Black pawn attacks (moving down: r-1)
        m = 0
        if r > 0:
            if f > 0:
                m |= 1ULL << (((r - 1) << 3) | (f - 1))
            if f < 7:
                m |= 1ULL << (((r - 1) << 3) | (f + 1))
        PAWN_ATTACKS[BLACK][sq] = m

        # Knight attacks
        m = 0
        for i in range(8):
            nr = r + kdr[i]
            nf = f + kdf[i]
            if 0 <= nr < 8 and 0 <= nf < 8:
                m |= 1ULL << ((nr << 3) | nf)
        KNIGHT_ATTACKS[sq] = m

        # King attacks
        m = 0
        for dr in range(-1, 2):
            for df in range(-1, 2):
                if dr == 0 and df == 0:
                    continue
                nr = r + dr
                nf = f + df
                if 0 <= nr < 8 and 0 <= nf < 8:
                    m |= 1ULL << ((nr << 3) | nf)
        KING_ATTACKS[sq] = m

        # Passed pawn masks
        m = 0
        for nr in range(r + 1, 8):
            m |= RANK_MASKS[nr]
        PASSED_MASK[WHITE][sq] = m & (FILE_MASKS[f] | ADJACENT_FILES[f])

        m = 0
        for nr in range(0, r):
            m |= RANK_MASKS[nr]
        PASSED_MASK[BLACK][sq] = m & (FILE_MASKS[f] | ADJACENT_FILES[f])

    # Between and Line bitboards
    for sq in range(64):
        r = sq >> 3
        f = sq & 7
        for sq2 in range(64):
            BETWEEN_BB[sq][sq2] = 0
            LINE_BB[sq][sq2] = 0
            if sq == sq2:
                continue
            r2 = sq2 >> 3
            f2 = sq2 & 7
            dr = (1 if r2 > r else (-1 if r2 < r else 0))
            df = (1 if f2 > f else (-1 if f2 < f else 0))
            if r == r2 or f == f2 or (r2 - r == f2 - f) or (r2 - r == f - f2):
                nr = r + dr
                nf = f + df
                m = 0
                while nr != r2 or nf != f2:
                    m |= 1ULL << ((nr << 3) | nf)
                    nr += dr
                    nf += df
                BETWEEN_BB[sq][sq2] = m

                bb = (1ULL << sq) | (1ULL << sq2) | m
                nr = r - dr
                nf = f - df
                while 0 <= nr < 8 and 0 <= nf < 8:
                    bb |= 1ULL << ((nr << 3) | nf)
                    nr -= dr
                    nf -= df
                nr = r2 + dr
                nf = f2 + df
                while 0 <= nr < 8 and 0 <= nf < 8:
                    bb |= 1ULL << ((nr << 3) | nf)
                    nr += dr
                    nf += df
                LINE_BB[sq][sq2] = bb

    # Magic bitboards (deterministic seed)
    cdef uint64_t magic_rng = 0x123456789ABCDEF0ULL
    _init_slider_magics(True, &magic_rng)
    _init_slider_magics(False, &magic_rng)

    # Zobrist keys (deterministic seed)
    cdef uint64_t zob_rng = 0x9E3779B97F4A7C15ULL
    for c in range(2):
        for p in range(6):
            for sq in range(64):
                ZOBRIST_PIECE[c][p][sq] = _splitmix64(&zob_rng)
    for i in range(16):
        ZOBRIST_CASTLING[i] = _splitmix64(&zob_rng)
    for i in range(8):
        ZOBRIST_EP[i] = _splitmix64(&zob_rng)
    ZOBRIST_SIDE = _splitmix64(&zob_rng)

    _INITIALIZED = True


ensure_initialized()


def py_rook_attacks(int sq, uint64_t occ):
    return rook_attacks(sq, occ)


def py_bishop_attacks(int sq, uint64_t occ):
    return bishop_attacks(sq, occ)


def py_slow_rook_attacks(int sq, uint64_t occ):
    return _slow_rook_attacks(sq, occ)


def py_slow_bishop_attacks(int sq, uint64_t occ):
    return _slow_bishop_attacks(sq, occ)
