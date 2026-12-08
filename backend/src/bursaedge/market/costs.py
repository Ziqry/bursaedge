"""Bursa transaction cost model: brokerage (with minimum), SST on brokerage, clearing, stamp duty.

Spread and slippage are modelled by the fill model (backtester), not here, but
``round_trip_cost`` accepts a spread estimate so EV calculations include it.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_CEILING, ROUND_HALF_UP, Decimal

from bursaedge.market.config import CostsConfig, bursa_config

SEN = Decimal("0.01")


def _rm(x: Decimal) -> Decimal:
    return x.quantize(SEN, rounding=ROUND_HALF_UP)


@dataclass(frozen=True)
class SideCost:
    value: Decimal
    brokerage: Decimal
    sst: Decimal
    clearing: Decimal
    stamp: Decimal

    @property
    def total(self) -> Decimal:
        return self.brokerage + self.sst + self.clearing + self.stamp


def side_cost(
    value: Decimal, *, profile: str | None = None, cfg: CostsConfig | None = None
) -> SideCost:
    """Fees for one side (buy or sell) of a single contract with traded value ``value`` RM."""
    if value < 0:
        raise ValueError("value must be non-negative")
    c = cfg or bursa_config().costs
    if value == 0:
        z = Decimal("0.00")
        return SideCost(value, z, z, z, z)
    prof = c.brokerage_profiles[profile or c.default_brokerage_profile]
    brokerage = _rm(max(value * prof.rate, prof.min_fee))
    sst = _rm(brokerage * c.sst_on_brokerage.rate)
    cf = c.clearing_fee
    clearing = _rm(min(max(value * cf.rate, cf.min_per_contract), cf.max_per_contract))
    sd = c.stamp_duty
    thousands = (value / Decimal(1000)).to_integral_value(rounding=ROUND_CEILING)
    stamp = _rm(min(thousands * sd.per_thousand, sd.max_per_contract))
    return SideCost(value, brokerage, sst, clearing, stamp)


@dataclass(frozen=True)
class RoundTripCost:
    buy: SideCost
    sell: SideCost
    spread: Decimal

    @property
    def fees(self) -> Decimal:
        return self.buy.total + self.sell.total

    @property
    def total(self) -> Decimal:
        return self.fees + self.spread


def round_trip_cost(
    shares: int,
    entry: Decimal,
    exit_: Decimal,
    *,
    spread_per_share: Decimal = Decimal(0),
    profile: str | None = None,
    cfg: CostsConfig | None = None,
) -> RoundTripCost:
    """Fees for buying ``shares`` at ``entry`` and selling at ``exit_``, plus spread crossing cost.

    ``spread_per_share`` is the total RM per share lost to crossing the spread on entry and exit.
    """
    buy = side_cost(Decimal(shares) * entry, profile=profile, cfg=cfg)
    sell = side_cost(Decimal(shares) * exit_, profile=profile, cfg=cfg)
    return RoundTripCost(buy, sell, _rm(Decimal(shares) * spread_per_share))
