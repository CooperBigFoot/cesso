from libc.stdint cimport int16_t, int64_t, uint8_t, uint32_t, uint64_t
from cesso.engine.position cimport Position, MAX_PLY
from catfish.engine.nnue cimport NnueWeights, NnueState, BigEvalResult

cdef enum:
    BOUND_NONE = 0
    BOUND_UPPER = 1
    BOUND_LOWER = 2
    BOUND_EXACT = 3

    MATE_SCORE = 30000
    MATE_BOUND = 29000
    INF_SCORE = 32000


cdef struct CatfishConfig:
    int risk_level
    int contempt
    int small_lazy_margin
    bint use_small_net
    bint use_volatility_search
    bint use_risk_inversion
    bint use_quiet_intuition
    bint use_two_mind


cdef struct TTEntry:
    uint64_t key_xor_data
    uint64_t data


cdef struct TranspositionTable:
    TTEntry* entries
    uint64_t mask
    uint64_t size
    uint8_t age


cdef struct SearchState:
    Position pos
    NnueState nnue
    const NnueWeights* weights
    CatfishConfig cfg
    TranspositionTable* tt
    volatile int* stop_flag
    volatile int* ponder_flag
    uint64_t nodes
    uint64_t node_limit
    volatile int64_t hard_deadline_ms
    int64_t start_ms
    int root_side
    int seldepth
    uint32_t best_move
    int best_score
    uint32_t pv_table[256][256]
    int pv_len[256]
    uint32_t killers[256][2]
    int history[2][64][64]
    uint32_t countermoves[6][64]
    int conthist[6][64][6][64]
    int conthist2[6][64][6][64]
    int16_t pawn_corr[2][16384]
    int16_t np_corr[2][2][16384]
    int static_eval[256]
    int node_cliff[256]
    uint32_t prev_move[256]
    int prev_piece[256]
    uint32_t excluded_move[256]
    int caphist[6][64][6]
    uint32_t second_best_move
    int second_best_score
    uint64_t root_best_nodes
    int root_cliff
    double root_p_draw
    int mind_mode
    int vol_ext_used
    int thread_id
    bint timed_out
