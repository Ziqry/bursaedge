"""Static price limits (UNVERIFIED source: see config/bursa/limits.yaml)."""

from __future__ import annotations

from decimal import Decimal

from bursaedge.market.config import LimitsConfig, bursa_config
from bursaedge.market.ticks import round_to_tick


def static_limits(reference: Decimal, cfg: LimitsConfig | None = None) -> tuple[Decimal, Decimal]:
    """(lower, upper) price band for a non-listing day, rounded inward to valid ticks."""
    s = (cfg or bursa_config().limits).static
    if reference < 1:
        lo, hi = reference - s.below_one_ringgit_abs, reference + s.below_one_ringgit_abs
    else:
        band = reference * s.from_one_ringgit_pct
        lo, hi = reference - band, reference + band
    lo = max(lo, Decimal("0.005"))
    return round_to_tick(lo, "up"), round_to_tick(hi, "down")
