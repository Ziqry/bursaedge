"""Tick sizes and board lots."""

from __future__ import annotations

from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal

from bursaedge.market.config import TickBand, TicksConfig, bursa_config


def _bands(cfg: TicksConfig | None, etf: bool) -> list[TickBand]:
    c = cfg or bursa_config().ticks
    return c.equity_etf if etf else c.securities


def tick_size(price: Decimal, *, etf: bool = False, cfg: TicksConfig | None = None) -> Decimal:
    """Tick size for a price. Prices exactly on a boundary use the higher band."""
    if price < 0:
        raise ValueError("price must be non-negative")
    tick = Decimal(0)
    for band in _bands(cfg, etf):
        if price >= band.from_:
            tick = band.tick
    return tick


def is_valid_price(price: Decimal, *, etf: bool = False, cfg: TicksConfig | None = None) -> bool:
    if price <= 0:
        return False
    return price % tick_size(price, etf=etf, cfg=cfg) == 0


def round_to_tick(
    price: Decimal, direction: str, *, etf: bool = False, cfg: TicksConfig | None = None
) -> Decimal:
    """Round to a valid price. direction='down' for buy limits/stops below, 'up' for targets."""
    if direction not in ("up", "down"):
        raise ValueError("direction must be 'up' or 'down'")
    tick = tick_size(price, etf=etf, cfg=cfg)
    mode = ROUND_FLOOR if direction == "down" else ROUND_CEILING
    q = (price / tick).to_integral_value(rounding=mode) * tick
    # Rounding up can cross into a coarser band (e.g. 9.995 -> 10.00); re-check validity there.
    if not is_valid_price(q, etf=etf, cfg=cfg):
        return round_to_tick(q, direction, etf=etf, cfg=cfg)
    return q


def ticks_between(
    low: Decimal, high: Decimal, *, etf: bool = False, cfg: TicksConfig | None = None
) -> int:
    """Number of tick steps from low to high (both valid prices), across band boundaries."""
    if high < low:
        return -ticks_between(high, low, etf=etf, cfg=cfg)
    n, p = 0, low
    while p < high:
        p += tick_size(p, etf=etf, cfg=cfg)
        n += 1
    return n


def floor_to_lots(shares: int, *, cfg: TicksConfig | None = None) -> int:
    """Round a share count down to whole board lots (never up)."""
    lot = (cfg or bursa_config().ticks).board_lot
    if shares <= 0:
        return 0
    return (shares // lot) * lot
