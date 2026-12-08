"""Scanner: on each new bar, ask the strategy for signals and pass each through the risk engine.

A plan is produced only when the risk engine says TRADE. Every plan has entry (max price to pay),
a mandatory stop, a target, a time exit before the flat-by time, a size in board lots, RM at risk
and EV after costs. Otherwise the scan result is NO TRADE with the reasons.

Point-in-time: the scanner only sees bars whose ``available_ts`` <= the decision time, so the
provider's delay (Yahoo ~15 min) is part of every decision, exactly as it would be live.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from decimal import Decimal

import pandas as pd

from bursaedge.backtest.engine import Strategy
from bursaedge.data.schema import INTERVALS
from bursaedge.market.calendar import KL, flat_by
from bursaedge.market.costs import round_trip_cost
from bursaedge.market.ticks import round_to_tick, tick_size
from bursaedge.risk.config import RiskConfig
from bursaedge.risk.engine import Candidate, Decision, OpenPosition, RiskState, evaluate

TIME_EXIT_BEFORE_FLAT = timedelta(minutes=5)  # 16:40 reminder; flat by 16:45


@dataclass(frozen=True)
class TradePlan:
    symbol: str
    created: datetime
    valid_until: datetime
    entry_max: Decimal
    stop: Decimal
    target: Decimal
    time_exit: datetime
    shares: int
    rm_at_risk: Decimal
    ev_rm: Decimal
    p_win: Decimal
    data_age_min: float
    why: str
    label: str = "PAPER"

    def text(self) -> str:
        delay = f" · data {self.data_age_min:.0f} min old" if self.data_age_min >= 1 else ""
        return (
            f"[{self.label}] BUY {self.symbol} {self.shares} shares at most RM{self.entry_max} "
            f"(valid until {self.valid_until:%H:%M}) · STOP RM{self.stop} · TARGET RM{self.target}"
            f" · exit by {self.time_exit:%H:%M} · risk RM{self.rm_at_risk} · EV RM{self.ev_rm}"
            f" (p={self.p_win:.2f}){delay}\n  why: {self.why}"
        )


@dataclass
class ScanResult:
    at: datetime
    plans: list[TradePlan] = field(default_factory=list)
    rejected: list[Decision] = field(default_factory=list)

    @property
    def no_trade(self) -> bool:
        return not self.plans


def _dec(x: float) -> Decimal:
    return Decimal(str(round(x, 6)))


def to_candidate(
    symbol: str,
    last_close: float,
    stop: float,
    target: float,
    p_win: Decimal | None,
    strategy: str,
    reason: str,
) -> Candidate:
    """Plan prices on valid ticks: entry = last close + 1 tick (don't chase higher), stop rounded
    up (never wider than the signal's), target rounded down (never more optimistic)."""
    last = _dec(last_close)
    entry = round_to_tick(last + tick_size(last), "up")
    return Candidate(
        symbol=symbol,
        entry=entry,
        stop=round_to_tick(_dec(stop), "up"),
        target=round_to_tick(_dec(target), "down"),
        p_win=p_win,
        strategy=strategy,
        reason=reason,
    )


def scan(
    bars: pd.DataFrame,
    now: datetime,
    strategy: Strategy,
    state: RiskState,
    cfg: RiskConfig,
    p_win: Decimal | None,
    valid_for: timedelta = timedelta(minutes=10),
) -> ScanResult:
    """One scan at decision time ``now`` using only bars available by then."""
    now = now.astimezone(KL)
    res = ScanResult(now)
    visible = bars[bars["available_ts"] <= now]
    if visible.empty:
        return res
    visible = visible.copy()
    visible["ts"] = visible["ts"].dt.tz_convert(KL)
    last_ts = visible["ts"].max()
    step = INTERVALS[str(visible["interval"].iloc[0])]
    data_age = (now - (last_ts + step)).total_seconds() / 60
    orders = list(strategy.on_bar(last_ts, visible))
    last_close = visible[visible["ts"] == last_ts].set_index("symbol")["close"]
    ranked: list[tuple[Decimal, TradePlan, Decision]] = []
    for o in orders:
        c = to_candidate(
            o.symbol,
            float(last_close[o.symbol]),
            o.stop,
            o.target,
            p_win,
            strategy.name,
            o.reason,
        )
        d = evaluate(c, state, cfg, now)
        if not d.trade or d.ev_rm is None:
            res.rejected.append(d)
            continue
        plan = TradePlan(
            symbol=c.symbol,
            created=now,
            valid_until=now + valid_for,
            entry_max=c.entry,
            stop=c.stop,
            target=c.target,
            time_exit=flat_by(now.date()) - TIME_EXIT_BEFORE_FLAT,
            shares=d.shares,
            rm_at_risk=d.rm_at_risk,
            ev_rm=d.ev_rm,
            p_win=p_win or Decimal(0),
            data_age_min=data_age,
            why=c.reason,
        )
        ranked.append((d.ev_rm / d.rm_at_risk if d.rm_at_risk > 0 else Decimal(0), plan, d))
    # best EV per RM risked first; then take plans while the risk state still allows them
    for _, plan, d in sorted(ranked, key=lambda r: r[0], reverse=True):
        if evaluate(d.candidate, state, cfg, now).trade:
            res.plans.append(plan)
            fees = round_trip_cost(plan.shares, plan.entry_max, plan.entry_max).buy.total
            state.record_entry(
                OpenPosition(plan.symbol, plan.shares, plan.entry_max, plan.stop), fees
            )
        else:
            res.rejected.append(evaluate(d.candidate, state, cfg, now))
    return res


@dataclass
class ReplayEvent:
    at: datetime
    kind: str  # PLAN | EXIT
    text: str


def replay_day(
    bars: pd.DataFrame,
    day: str,
    strategy: Strategy,
    cfg: RiskConfig,
    p_win: Decimal | None,
) -> tuple[list[ReplayEvent], RiskState, list[ScanResult]]:
    """Replay one day bar by bar as if live. Plans are assumed filled at their entry price; exits
    follow the stop/target/time rules on later bars (stop first if a bar touches both)."""
    d = pd.Timestamp(day).date()
    df = bars.copy()
    df["ts"] = df["ts"].dt.tz_convert(KL)
    today = df[df["ts"].dt.date == d]
    state = RiskState(day=d, cash=cfg.capital_rm)
    events: list[ReplayEvent] = []
    scans: list[ScanResult] = []
    open_plans: dict[str, TradePlan] = {}
    times = sorted(set(today["available_ts"].dt.tz_convert(KL)))
    for now in times:
        nowd = now.to_pydatetime()
        # exits on bars that became visible by now and started after the plan was made
        for sym, plan in list(open_plans.items()):
            seen = today[
                (today["symbol"] == sym)
                & (today["available_ts"] <= now)
                & (today["ts"] >= plan.created)
            ]
            hit = None
            for _, b in seen.iterrows():
                if Decimal(str(b["low"])) <= plan.stop:
                    hit = ("STOP", plan.stop)
                elif Decimal(str(b["high"])) >= plan.target:
                    hit = ("TARGET", plan.target)
                elif b["ts"] + INTERVALS[str(b["interval"])] >= plan.time_exit:
                    hit = ("TIME", round_to_tick(Decimal(str(b["close"])), "down"))
                if hit:
                    break
            if hit:
                why, px = hit
                rt = round_trip_cost(plan.shares, plan.entry_max, px)
                net = (px - plan.entry_max) * plan.shares - rt.fees
                state.record_exit(sym, net, entry_fees=rt.buy.total)
                del open_plans[sym]
                events.append(
                    ReplayEvent(nowd, "EXIT", f"SELL {sym} ({why}) at RM{px}: net RM{net:.2f}")
                )
        r = scan(today, nowd, strategy, state, cfg, p_win)
        scans.append(r)
        for p in r.plans:
            open_plans[p.symbol] = p
            events.append(ReplayEvent(nowd, "PLAN", p.text()))
    return events, state, scans
