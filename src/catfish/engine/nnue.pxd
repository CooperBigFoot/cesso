from libc.stdint cimport int8_t, int16_t, int32_t, int64_t, uint32_t, uint64_t
from cesso.engine.position cimport Position, MAX_PLY

cdef enum:
    SMALL_INPUTS = 768
    SMALL_HL = 64
    BIG_K_BUCKETS = 8
    BIG_INPUTS = 6144
    BIG_HL = 256
    BIG_L1 = 32
    OUT_BUCKETS = 8
    QA = 255
    Q_L1 = 64
    Q_SKIP = 512
    Q_HEAD = 512
    Q_POL = 64
    EVAL_SCALE = 400


cdef struct NnueWeights:
    int16_t* small_ft_w      # [768 * 64]
    int16_t* small_ft_b      # [64]
    int16_t* small_out_w     # [8 * 128]
    int32_t* small_out_b     # [8]

    int16_t* big_ft_w        # [6144 * 256]
    int16_t* big_ft_b        # [256]
    int8_t* l1_w             # [512 * 32] (input-outer!)
    int32_t* l1_b            # [32]
    int16_t* wdl_skip_w      # [8 * 3 * 512]
    int16_t* head_w          # [8 * 5 * 32]
    int32_t* head_b          # [8 * 5]
    int16_t* pol_from_w      # [32 * 64]
    int32_t* pol_from_b      # [64]
    int16_t* pol_to_w        # [32 * 64]
    int32_t* pol_to_b        # [64]
    bint loaded


cdef struct DirtyPiece:
    bint is_null
    int n_rem
    int n_add
    int rem_c[4]
    int rem_p[4]
    int rem_sq[4]
    int add_c[4]
    int add_p[4]
    int add_sq[4]


cdef struct AccStackEntry:
    int16_t small[2][64]
    int16_t big[2][256]
    bint small_valid
    bint big_valid[2]
    int big_bucket[2]
    int big_mirror[2]
    DirtyPiece dirty


cdef struct FinnyEntry:
    uint64_t pieces[2][6]
    int16_t acc[256]
    bint initialized


cdef struct FinnyTable:
    FinnyEntry entries[2][8][2]


cdef struct NnueState:
    AccStackEntry* stack
    FinnyTable finny


cdef struct BigEvalResult:
    int v_true
    int sigma_cliff
    int delta_mirage
    double p_win
    double p_draw
    double p_loss
    int16_t h1[32]
    int16_t from_scores[64]
    int16_t to_scores[64]
    int stm_mirror


cdef class NnueNetwork:
    cdef NnueWeights weights


cdef void nnue_weights_init(NnueWeights* w) noexcept nogil
cdef void nnue_weights_free(NnueWeights* w) noexcept nogil
cdef void nnue_state_init(NnueState* st) noexcept nogil
cdef void nnue_state_reset(NnueState* st) noexcept nogil
cdef void nnue_state_free(NnueState* st) noexcept nogil

cdef void nnue_refresh_root(NnueState* st, const NnueWeights* w, Position* pos) noexcept nogil
cdef void nnue_record_move(NnueState* st, int us, uint32_t m, int ply) noexcept nogil
cdef void nnue_record_null(NnueState* st, int ply) noexcept nogil

cdef int nnue_eval_small(NnueState* st, const NnueWeights* w, Position* pos, int ply) noexcept nogil
cdef void nnue_eval_big(
    NnueState* st, const NnueWeights* w, Position* pos, int ply,
    bint compute_aux, bint compute_policy, BigEvalResult* out
) noexcept nogil
cdef void nnue_eval_policy(
    const NnueWeights* w, const int16_t* h1, int16_t* from_scores, int16_t* to_scores
) noexcept nogil
