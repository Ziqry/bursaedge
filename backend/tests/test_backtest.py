from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import pytest

from bursaedge.backtest.baselines import buy_and_hold, capital_sweep, compare, verdict
from bursaedge.backtest.engine import BacktestConfig, EntryOrder, risk_size, run_backtest
from bursaedge.backtest.metrics import max_drawdown, summarize
from bursaedge.backtest.strategies import DoNothing, FixedTimeEntry, RandomEntry
from bursaedge.market.calendar import KL


def make_bars(
    path: list[float], day: str = "2026-12-08", symbol: str = "1155", vol: float = 1e6
) -> pd.DataFrame:
    """5m bars from a list of closes; open = previous close, high/low = +/- 1 tick around."""
    am = pd.date_range(f"{day} 09:00", f"{day} 12:25", freq="5min", tz=KL)
    pm = pd.date_range(f"{day} 14:30", f"{day} 16:40", freq="5min", tz=KL)
    idx = am.append(pm)[: len(path)]
    close = np.array(path, dtype=float)
    open_ = np.r_[close[0], close[:-1]]
    return pd.DataFrame(
        {
            "symbol": symbol,
            "ts": idx,
            "interval": "5m",
            "open": open_,
            "high": np.maximum(open_, close),
            "low": np.minimum(open_, close),
            "close": close,
            "volume": vol,
            "provider": "test",
            "available_ts": idx + pd.Timedelta(minutes=5),
        }
    )


@dataclass
class BuyOnceAt:
    at: str
    stop: float
    target: float
    name: str = "buy_once"
    seen_max_ts: list[pd.Timestamp] = field(default_factory=list)

    def on_bar(self, ts: pd.Timestamp, history: pd.DataFrame) -> Iterable[EntryOrder]:
        self.seen_max_ts.append(history["ts"].max())
        if ts.strftime("%H:%M") == self.at:
            return [EntryOrder("1155", self.stop, self.target, "test")]
        return []


FLAT = [10.00] * 69
# Mechanics tests use RM50k: at RM8k a 2% stop on a RM10 stock cannot fit even one lot
# inside the RM40 risk budget once minimum fees are included (see test_rm8000_reality).
BIG = BacktestConfig(capital=50000)


def test_entry_next_open_plus_spread_and_time_exit() -> None:
    bars = make_bars(FLAT)
    res = run_backtest(bars, BuyOnceAt("10:00", 9.80, 10.50), BIG)
    (t,) = res.trades
    assert t.entry_ts == pd.Timestamp("2026-12-08 10:05", tz=KL)  # next bar, not the signal bar
    assert t.entry_px == 10.02  # open 10.00 + one 2-sen tick
    assert t.exit_reason == "time"
    assert t.exit_ts == pd.Timestamp("2026-12-08 16:40", tz=KL)  # flat before 16:45
    assert t.exit_px == 9.98
    assert t.shares % 100 == 0
    assert t.net_pnl < 0  # flat market + spread + fees = loss: honest


def test_stop_and_gap_through_stop() -> None:
    path = FLAT[:20] + [9.70] + [9.70] * 48  # bar 20 gaps down below the stop
    res = run_backtest(make_bars(path), BuyOnceAt("10:00", 9.80, 10.50), BIG)
    (t,) = res.trades
    assert t.exit_reason == "stop"
    assert t.exit_px == pytest.approx(9.79)  # stop 9.80 minus one 1-sen tick (open was above stop)
    path2 = FLAT[:20] + [9.70] * 49
    bars2 = make_bars(path2)
    bars2.loc[20, "open"] = 9.70  # true gap: opens below the stop
    bars2.loc[20, "high"] = 9.70
    (t2,) = run_backtest(bars2, BuyOnceAt("10:00", 9.80, 10.50), BIG).trades
    assert t2.exit_px == pytest.approx(9.69)  # filled at the gap open minus a tick, not at the stop


def test_target_and_both_hit_assumes_stop() -> None:
    path = FLAT[:20] + [10.60] + [10.60] * 48
    (t,) = run_backtest(make_bars(path), BuyOnceAt("10:00", 9.80, 10.50), BIG).trades
    assert t.exit_reason == "target"
    bars = make_bars(FLAT)
    bars.loc[20, "high"] = 10.60
    bars.loc[20, "low"] = 9.70
    (t2,) = run_backtest(bars, BuyOnceAt("10:00", 9.80, 10.50), BIG).trades
    assert t2.exit_reason == "stop"


def test_strategy_never_sees_future_bars_and_canary() -> None:
    bars = make_bars(FLAT)
    s = BuyOnceAt("10:00", 9.80, 10.50)
    run_backtest(bars, s, BIG)
    times = sorted(bars["ts"])
    assert all(seen <= t for seen, t in zip(s.seen_max_ts, times, strict=False))
    # poison everything after 10:00: the entry decision and fill must not change
    poisoned = bars.copy()
    poisoned.loc[
        poisoned["ts"] > pd.Timestamp("2026-12-08 10:05", tz=KL), ["open", "high", "low", "close"]
    ] = 10.0
    a = run_backtest(bars, BuyOnceAt("10:00", 9.80, 10.50), BIG).trades[0]
    b = run_backtest(poisoned, BuyOnceAt("10:00", 9.80, 10.50), BIG).trades[0]
    assert (a.entry_ts, a.entry_px, a.shares) == (b.entry_ts, b.entry_px, b.shares)


def test_risk_size_respects_budget_lots_and_cash() -> None:
    cfg = BacktestConfig(capital=8000, risk_pct=0.005)
    n = risk_size(8000, 10.0, 9.8, cfg, cash=8000)
    assert n % 100 == 0 and n * 10.0 <= 8000
    assert n * 0.2 <= 40  # RM40 risk budget incl. fees
    assert risk_size(8000, 10.0, 10.0, cfg, 8000) == 0
    assert risk_size(100, 1.0, 0.99, BacktestConfig(capital=100), 100) == 0  # RM100 can't trade


def test_rejections_and_limits() -> None:
    bars = make_bars(FLAT)
    r = run_backtest(bars, BuyOnceAt("10:00", 10.50, 11.0), BacktestConfig())
    assert r.rejected == {"stop_above_entry": 1}
    r = run_backtest(bars, BuyOnceAt("16:35", 9.8, 10.5), BIG)
    assert r.trades == [] and r.rejected.get("too_late_in_day") == 1
    r = run_backtest(bars, BuyOnceAt("10:00", 9.8, 10.5), BacktestConfig(capital=100))
    assert r.rejected == {"size_below_one_lot": 1}
    thin = make_bars(FLAT, vol=150)
    r = run_backtest(thin, BuyOnceAt("10:00", 9.8, 10.5), BacktestConfig(max_volume_pct=0.5))
    assert r.rejected == {"size_below_one_lot": 1}  # partial-fill cap below one lot


def test_one_trade_per_symbol_per_day_and_max_positions() -> None:
    bars = make_bars(FLAT)
    r = run_backtest(bars, FixedTimeEntry(at="10:00"), BIG)
    assert len(r.trades) == 1
    multi = pd.concat([make_bars(FLAT, symbol=s) for s in ("1155", "1023", "5347")])
    r = run_backtest(
        multi, FixedTimeEntry(at="10:00"), BacktestConfig(capital=50000, max_positions=2)
    )
    assert len(r.trades) == 2 and r.rejected.get("position_limit") == 1


def test_metrics_and_baselines() -> None:
    rng = np.random.default_rng(1)
    path = list(np.round(10 + np.cumsum(rng.normal(0, 0.02, 69)), 2))
    days = [make_bars(path, day=d) for d in ("2026-12-07", "2026-12-08", "2026-12-09")]
    bars = pd.concat(days, ignore_index=True)
    res = run_backtest(bars, FixedTimeEntry(at="10:00"), BIG)
    s = summarize(res)
    for k in (
        "net_pnl",
        "max_drawdown",
        "win_rate",
        "profit_factor",
        "expectancy",
        "sharpe",
        "sortino",
        "exposure_time",
        "turnover_rm",
        "cost_pct_of_gross",
    ):
        assert k in s
    assert s["trades"] == 3
    assert s["costs"] > 0
    assert summarize(run_backtest(bars, DoNothing(), BacktestConfig()))["net_pnl"] == 0
    rep = compare(bars, FixedTimeEntry(at="10:00"), BIG, runs=20)
    assert 0 < rep["random_entry"]["p_value"] <= 1
    assert rep["verdict"].startswith(("NO EDGE", "POSSIBLE EDGE"))
    assert max_drawdown(pd.Series([100.0, 120.0, 90.0, 130.0])) == pytest.approx(0.25)
    assert max_drawdown(pd.Series(dtype=float)) == 0.0


def test_buy_and_hold_and_verdicts() -> None:
    idx = pd.DataFrame(
        {
            "ts": pd.date_range("2026-12-01", periods=3, tz=KL),
            "open": [1500.0, 1510, 1520],
            "close": [1505.0, 1515, 1530],
        }
    )
    bh = buy_and_hold(idx, 8000)
    assert bh["return_pct"] == pytest.approx(30 / 1500)
    assert buy_and_hold(pd.DataFrame(), 8000)["return_pct"] is None
    assert verdict({"trades": 0, "net_pnl": 0}, 1.0).startswith("NO TRADES")
    assert verdict({"trades": 5, "net_pnl": -1}, 0.01).startswith("NO EDGE")
    assert verdict({"trades": 5, "net_pnl": 10}, 0.3).startswith("NO EDGE")
    assert verdict({"trades": 5, "net_pnl": 10}, 0.01).startswith("POSSIBLE EDGE")


def test_capital_sweep_shows_minimum_fee_effect() -> None:
    path = FLAT[:20] + [10.60] * 49  # every trade hits target
    bars = make_bars(path)
    rows = capital_sweep(
        bars, lambda: BuyOnceAt("10:00", 9.80, 10.50), BacktestConfig(), [100, 20000, 50000]
    )
    assert rows[0]["trades"] == 0  # RM100: below one lot after costs
    assert rows[1]["trades"] == 1 and rows[2]["trades"] == 1
    assert rows[1]["costs"] / rows[1]["gross_pnl"] > rows[2]["costs"] / rows[2]["gross_pnl"]


def test_random_entry_is_seeded() -> None:
    bars = make_bars(FLAT)
    a = run_backtest(bars, RandomEntry(prob=0.2, seed=3), BIG)
    b = run_backtest(bars, RandomEntry(prob=0.2, seed=3), BIG)
    assert [t.entry_ts for t in a.trades] == [t.entry_ts for t in b.trades]


def test_empty_bars() -> None:
    from bursaedge.data.schema import empty_bars

    r = run_backtest(empty_bars(), DoNothing(), BacktestConfig())
    assert r.trades == [] and summarize(r)["trades"] == 0


def test_rm8000_reality() -> None:
    """At RM8,000 / 0.5% risk (RM40), a 2% stop on a RM10 stock: 100 shares risk RM22 in price
    plus ~RM20 in round-trip fees = over budget, so the trade is refused. Honest, by design."""
    r = run_backtest(make_bars(FLAT), BuyOnceAt("10:00", 9.80, 10.50), BacktestConfig(capital=8000))
    assert r.trades == [] and r.rejected == {"size_below_one_lot": 1}
    # a tighter 1% stop fits
    r = run_backtest(make_bars(FLAT), BuyOnceAt("10:00", 9.92, 10.30), BacktestConfig(capital=8000))
    assert len(r.trades) == 1


def test_markdown_report_renders() -> None:
    from bursaedge.backtest.cli import render_markdown

    rng = np.random.default_rng(2)
    path = list(np.round(10 + np.cumsum(rng.normal(0, 0.02, 69)), 2))
    bars = pd.concat([make_bars(path, day=d) for d in ("2026-12-07", "2026-12-08")])
    idx = pd.DataFrame(
        {
            "ts": pd.date_range("2026-12-07", periods=2, tz=KL),
            "open": [1500.0, 1510],
            "close": [1505.0, 1520],
        }
    )
    rep = compare(bars, FixedTimeEntry(at="10:00"), BIG, idx, runs=10)
    sweep = capital_sweep(bars, lambda: FixedTimeEntry(at="10:00"), BIG, [8000, 50000])
    md = render_markdown(
        rep, sweep, {"start": "a", "end": "b", "symbols": 1, "bars": len(bars), "data": "test"}
    )
    assert "Verdict" in md and "Not financial advice" in md and "Capital sweep" in md
    assert "Buy & hold FBM KLCI" in md


def test_exposure_excludes_lunch_and_never_exceeds_one() -> None:
    bars = pd.concat([make_bars(FLAT, symbol="1155"), make_bars(FLAT, symbol="5347")])

    @dataclass
    class BuyBoth:
        name: str = "both"

        def on_bar(self, ts: pd.Timestamp, history: pd.DataFrame) -> Iterable[EntryOrder]:
            if ts.strftime("%H:%M") == "09:00":
                return [EntryOrder(s, 9.0, 11.0) for s in ("1155", "5347")]
            return []

    s = summarize(run_backtest(bars, BuyBoth(), BIG))
    assert s["trades"] == 2
    # held 09:05 -> 16:40 = 455 min, minus 120 lunch = 335 of 345 session minutes
    assert s["exposure_time"] == pytest.approx(335 / 345)
