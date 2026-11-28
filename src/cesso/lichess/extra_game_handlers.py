"""Official lichess-bot hooks for cesso's incoming challenge policy."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from lib.model import Challenge, Game


def is_supported_extra(challenge: Challenge) -> bool:
    """Accept only the configured rating range and the exact 3+2 / 5+3 clocks.

    lichess-bot checks variant, mode, and human/bot permissions before this hook.
    Rating bounds use the same runtime environment as outgoing matchmaking.
    """
    min_rating = int(os.environ.get("CESSO_MIN_RATING", "2200"))
    max_rating = int(os.environ.get("CESSO_MAX_RATING", "2600"))
    exempt_users = {
        name.strip().casefold()
        for name in os.environ.get("CESSO_RATING_EXEMPT_USERS", "").split(",")
        if name.strip()
    }
    rating_allowed = (
        challenge.challenger.name.casefold() in exempt_users
        or (challenge.challenger.rating is not None
            and min_rating <= challenge.challenger.rating <= max_rating)
    )
    return rating_allowed and (challenge.base, challenge.increment) in ((180, 2), (300, 3))


def game_specific_options(game: Game) -> dict:
    """Keep the engine options from the rendered configuration unchanged."""
    return {}
