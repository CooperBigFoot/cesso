"""Hardcoded evaluation and search personality profiles for cesso."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class EvalProfile:
    """Weights (0..200, 100 = nominal) and flags for rule-based evaluation and search."""

    name: str
    description: str
    king_hunt: int = 0
    imbalance_chaos: int = 0
    complexity: int = 0
    space_squeeze: int = 0
    castling_disruption: int = 0
    contempt: int = 0
    modern_search: int = 0
    correction_history: int = 0
    adaptive_time: int = 0
    trap_margin: int = 0
    anti_simplify: int = 0


PROFILES: dict[str, EvalProfile] = {
    "classic": EvalProfile(
        name="classic",
        description="Clean tapered HCE baseline with zero unorthodox modifiers or contempt",
        king_hunt=0,
        imbalance_chaos=0,
        complexity=0,
        space_squeeze=0,
        castling_disruption=0,
        contempt=0,
    ),
    "sharp": EvalProfile(
        name="sharp",
        description="Balanced anti-NNUE profile favoring king attacks, tension, and uncastled-king pressure",
        king_hunt=100,
        imbalance_chaos=90,
        complexity=100,
        space_squeeze=85,
        castling_disruption=110,
        contempt=20,
    ),
    "asymmetric": EvalProfile(
        name="asymmetric",
        description="Maximizes structural imbalances, opposite-colored bishops, outposts, and space squeeze",
        king_hunt=80,
        imbalance_chaos=140,
        complexity=120,
        space_squeeze=130,
        castling_disruption=95,
        contempt=25,
    ),
    "storm": EvalProfile(
        name="storm",
        description="Aggressive opposite-side castling pawn-storm and king-hunt profile",
        king_hunt=150,
        imbalance_chaos=80,
        complexity=110,
        space_squeeze=95,
        castling_disruption=140,
        contempt=30,
    ),
    "vanguard": EvalProfile(
        name="vanguard",
        description="Original tuned storm-derived anti-NNUE profile retained as comparison baseline",
        king_hunt=160,
        imbalance_chaos=35,
        complexity=100,
        space_squeeze=100,
        castling_disruption=150,
        contempt=25,
    ),
    "vanguard-v2": EvalProfile(
        name="vanguard-v2",
        description=(
            "Vanguard v2 combining modern classical search, multi-table correction history, "
            "adaptive time management, and verified middlegame trap/anti-simplification root selection"
        ),
        king_hunt=160,
        imbalance_chaos=35,
        complexity=100,
        space_squeeze=100,
        castling_disruption=150,
        contempt=25,
        modern_search=1,
        correction_history=1,
        adaptive_time=1,
        trap_margin=18,
        anti_simplify=10,
    ),
}

# Set default to vanguard-v2 profile.
PROFILES["default"] = PROFILES["vanguard-v2"]


def get_profile(name: str) -> EvalProfile:
    """Return an EvalProfile by case-insensitive name, raising KeyError if unknown."""
    key = name.strip().lower()
    if key not in PROFILES:
        valid = ", ".join(sorted(PROFILES))
        raise KeyError(f"Unknown EvalProfile '{name}'. Valid profiles: {valid}")
    return PROFILES[key]
