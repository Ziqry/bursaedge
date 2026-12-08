"""Risk engine. Every candidate trade goes through ``evaluate``; it returns TRADE only if every
check passes, otherwise NO_TRADE with the failing checks. All money maths in Decimal RM.

Sizing (brief §6): shares = floor(budget / (entry - stop + round-trip fees per share) / 100) * 100,
never more than available cash, never more than the per-stock exposure cap. A size below one board
lot is REJECTED, never rounded up.

EV gate: EV = p * (net gain at target) - (1 - p) * (net loss at stop), where both legs include
brokerage, SST, clearing and stamp for the actual size. TRADE only if EV > ev_margin_rm.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from decimal import Decimal

from bursaedge.market.calendar import KL, flat_by, is_continuous
from bursaedge.market.costs import round_trip_cost
from bursaedge.market.ticks import is_valid_price
from bursaedge.risk.config import RiskConfig

LOT = 100


@dataclass(frozen=True)
class Candidate:
    symbol: str
    entry: Decimal  # limit price the user should pay at most
    stop: Decimal
    target: Decimal
    p_win: Decimal | None  # estimated P(target before stop); None = unknown -> EV gate fails
    sector: str = "UNKNOWN"
    strategy: str = ""
    reason: str = ""


@dataclass(frozen=True)
class OpenPosition:
    symbol: str
    shares: int
    entry: Decimal
    stop: Decimal
    sector: str = "UNKNOWN"


@dataclass
class RiskState:
    """What the engine knows about today. Updated from fills/exits (journal in Phase 6)."""

    day: date
    cash: Decimal
    realized_pnl_today: Decimal = Decimal(0)
    consecutive_losses: int = 0
    positions: dict[str, OpenPosition] = field(default_factory=dict)

    def open_risk(self) -> Decimal:
        return sum(((p.entry - p.stop) * p.shares for p in self.positions.values()), Decimal(0))

    def record_exit(self, symbol: str, net_pnl: Decimal, entry_fees: Decimal = Decimal(0)) -> None:
        """``net_pnl`` is after all fees; ``entry_fees`` = buy fees already taken at entry."""
        pos = self.positions.pop(symbol)
        self.cash += pos.shares * pos.entry + net_pnl + entry_fees
        self.realized_pnl_today += net_pnl
        self.consecutive_losses = self.consecutive_losses + 1 if net_pnl < 0 else 0

    def record_entry(self, pos: OpenPosition, fees: Decimal) -> None:
        self.positions[pos.symbol] = pos
        self.cash -= pos.shares * pos.entry + fees


@dataclass(frozen=True)
class Check:
    name: str
    passed: bool
    detail: str


@dataclass(frozen=True)
class Decision:
    candidate: Candidate
    verdict: str  # TRADE | NO_TRADE
    shares: int
    rm_at_risk: Decimal  # price risk + round-trip fees if stopped
    ev_rm: Decimal | None
    checks: tuple[Check, ...]

    @property
    def trade(self) -> bool:
        return self.verdict == "TRADE"

    @property
    def reasons(self) -> list[str]:
        return [f"{c.name}: {c.detail}" for c in self.checks if not c.passed]


def size_position(
    entry: Decimal,
    stop: Decimal,
    budget: Decimal,
    cash: Decimal,
    max_value: Decimal,
    profile: str | None = None,
) -> int:
    """Largest whole-lot size whose stop-out loss (price risk + round-trip fees) fits ``budget``,
    affordable from ``cash`` incl. buy fees and within ``max_value``. 0 if not even one lot."""
    risk = entry - stop
    if risk <= 0 or entry <= 0:
        return 0
    shares = int(budget / risk) // LOT * LOT
    shares = min(shares, int(max_value / entry) // LOT * LOT)
    while shares > 0:
        rt = round_trip_cost(shares, entry, stop, profile=profile)
        if shares * risk + rt.fees <= budget and shares * entry + rt.buy.total <= cash:
            return shares
        shares -= LOT
    return 0


def expected_value(
    c: Candidate, shares: int, profile: str | None = None
) -> tuple[Decimal, Decimal, Decimal]:
    """(EV, net gain at target, net loss at stop) in RM for ``shares``."""
    win_fees = round_trip_cost(shares, c.entry, c.target, profile=profile).fees
    loss_fees = round_trip_cost(shares, c.entry, c.stop, profile=profile).fees
    gain = (c.target - c.entry) * shares - win_fees
    loss = (c.entry - c.stop) * shares + loss_fees
    p = c.p_win if c.p_win is not None else Decimal(0)
    return p * gain - (1 - p) * loss, gain, loss


def evaluate(c: Candidate, state: RiskState, cfg: RiskConfig, now: datetime) -> Decision:
    now = now.astimezone(KL)
    checks: list[Check] = []

    def add(name: str, ok: bool, detail: str) -> None:
        checks.append(Check(name, ok, detail))

    add("kill_switch", not cfg.kill_switch, "kill switch is ON" if cfg.kill_switch else "off")
    lost = -min(state.realized_pnl_today, Decimal(0))
    add(
        "daily_loss_limit",
        lost < cfg.daily_loss_limit_rm,
        f"lost RM{lost:.2f} today of RM{cfg.daily_loss_limit_rm:.2f} limit",
    )
    add(
        "consecutive_losses",
        state.consecutive_losses < cfg.max_consecutive_losses,
        f"{state.consecutive_losses} in a row (max {cfg.max_consecutive_losses - 1})",
    )
    add("day", now.date() == state.day, f"state is for {state.day}")
    cutoff = flat_by(now.date()) - timedelta(minutes=cfg.min_minutes_before_flat)
    in_session = is_continuous(now) and now < cutoff
    add(
        "session",
        in_session,
        f"now {now:%H:%M}; entries allowed in continuous trading until {cutoff:%H:%M}",
    )
    prices_ok = all(is_valid_price(x) for x in (c.entry, c.stop, c.target))
    add(
        "valid_ticks",
        prices_ok,
        "entry/stop/target on valid ticks" if prices_ok else "a price is not on a valid tick",
    )
    geometry = c.stop < c.entry < c.target
    add(
        "stop_below_entry_below_target",
        geometry,
        f"stop {c.stop} < entry {c.entry} < target {c.target}",
    )
    add("not_already_held", c.symbol not in state.positions, "one position per stock")
    add(
        "max_concurrent_positions",
        len(state.positions) < cfg.max_concurrent_positions,
        f"{len(state.positions)} open of {cfg.max_concurrent_positions}",
    )
    sector_value = sum(
        (p.shares * p.entry for p in state.positions.values() if p.sector == c.sector), Decimal(0)
    )
    stock_cap = cfg.capital_rm * cfg.max_exposure_per_stock_pct
    sector_room = cfg.capital_rm * cfg.max_exposure_per_sector_pct - sector_value
    max_value = max(min(stock_cap, sector_room), Decimal(0))
    budget = min(cfg.risk_budget_rm, cfg.capital_rm * cfg.risk_per_trade_hard_cap_pct)
    shares = (
        size_position(c.entry, c.stop, budget, state.cash, max_value, cfg.brokerage_profile)
        if geometry
        else 0
    )
    add(
        "size_at_least_one_lot",
        shares >= LOT,
        f"{shares} shares within RM{budget:.2f} risk budget, RM{state.cash:.2f} cash, "
        f"RM{max_value:.2f} stock/sector room",
    )
    ev: Decimal | None = None
    loss = Decimal(0)
    if shares >= LOT:
        ev, gain, loss = expected_value(c, shares, cfg.brokerage_profile)
        add(
            "hard_cap",
            loss <= cfg.capital_rm * cfg.risk_per_trade_hard_cap_pct,
            f"stop-out loss RM{loss:.2f}",
        )
        if c.p_win is None:
            add("ev_gate", False, "no validated win probability for this setup")
        else:
            add(
                "ev_gate",
                ev > cfg.ev_margin_rm,
                f"EV RM{ev:.2f} = {c.p_win:.2f} x RM{gain:.2f} - {1 - c.p_win:.2f} x "
                f"RM{loss:.2f}; needs > RM{cfg.ev_margin_rm:.2f}",
            )
    else:
        add("ev_gate", False, "no size, no trade")
    verdict = "TRADE" if all(ch.passed for ch in checks) else "NO_TRADE"
    return Decision(
        c,
        verdict,
        shares if verdict == "TRADE" else 0,
        loss.quantize(Decimal("0.01")),
        ev.quantize(Decimal("0.01")) if ev is not None else None,
        tuple(checks),
    )
