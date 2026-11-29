from libc.stdint cimport int32_t, uint32_t, uint64_t
from cesso.engine.position cimport Position

cdef enum:
    PAWN_HASH_SIZE = 65536
    PAWN_HASH_MASK = 65535

cdef struct EvalParams:
    int king_hunt
    int imbalance_chaos
    int complexity
    int space_squeeze
    int castling_disruption
    int contempt
    int modern_search
    int correction_history
    int adaptive_time
    int trap_margin
    int anti_simplify

cdef struct PawnEntry:
    uint64_t key
    int32_t mg
    int32_t eg
    uint64_t passed_bb[2]

cdef struct PawnTable:
    PawnEntry* entries

cdef int PIECE_VALUES[7]

cdef void init_eval_params(EvalParams* params, object profile=*)
cdef void pawn_table_init(PawnTable* pt) noexcept nogil
cdef void pawn_table_free(PawnTable* pt) noexcept nogil
cdef int evaluate(Position* pos, const EvalParams* params, PawnTable* pt) noexcept nogil
