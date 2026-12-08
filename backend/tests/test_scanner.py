from __future__ import annotations

from datetime import date, datetime
from decimal import Decimal as D

import numpy as np
import pandas as pd

from bursaedge.backtest.engine import run_backtest
from bursaedge.backtest.strategies import OpeningRangeBreakout
from bursaedge.market.calendar import KL
from bursaedge.risk.config import RiskConfig
from bursaedge.risk.engine import RiskState
from bursaedge.scanner.scanner import replay_day, scan, to_candidate
from tests.test_backtest import BIG, make_bars


def breakout_bars(after: list[float], symbol: str = "1155", delay_min: int = 0) -> pd.DataFrame:
    """OR 09:00-09:30 oscillates 10.00-10.20; 10:00 bar breaks out to 10.30 on big volume."""
    path = [10.0, 10.2, 10.0, 10.2, 10.0, 10.1, 10.1, 10.1, 10.1, 10.1, 10.1, 10.1, 10.3, *after]
    path = (path + [path[-1]] * 69)[:69]
    b = make_bars(path, symbol=symbol, vol=1e5)
    b.loc[12, "volume"] = 1e6  # the breakout bar (10:00)
    b["high"] = np.maximum(b["high"], b["close"])
    if delay_min:
        b["available_ts"] = b["available_ts"] + pd.Timedelta(minutes=delay_min)
    return b


def cfg(capital: str = "50000") -> RiskConfig:
    return RiskConfig.model_validate(
        dict(
            capital_rm=capital,
            risk_per_trade_pct="0.005",
            daily_loss_limit_pct="0.02",
            max_concurrent_positions=2,
            max_exposure_per_stock_pct="1",
            max_exposure_per_sector_pct="1",
            max_consecutive_losses=3,
            ev_margin_rm="5",
        )
    )


def test_orb_signals_once_on_breakout_only() -> None:
    bars = breakout_bars([10.3] * 5)
    s = OpeningRangeBreakout()
    fired = []
    for ts in bars["ts"]:
        out = list(s.on_bar(ts, bars[bars["ts"] <= ts]))
        if out:
            fired.append((ts, out))
    assert len(fired) == 1
    ts, (o,) = fired[0]
    assert ts.strftime("%H:%M") == "10:00"
    assert o.stop == 10.1  # OR midpoint
    assert abs(o.target - (10.3 + 2 * 0.2)) < 1e-9


def test_orb_ignores_narrow_range_and_weak_volume() -> None:
    flat = make_bars([10.0] * 12 + [10.02] * 57, vol=1e5)
    assert not any(OpeningRangeBreakout().on_bar(t, flat[flat["ts"] <= t]) for t in flat["ts"])
    weak = breakout_bars([10.3] * 5)
    weak["volume"] = 1e5
    assert not any(OpeningRangeBreakout().on_bar(t, weak[weak["ts"] <= t]) for t in weak["ts"])


def test_orb_runs_in_backtester_without_lookahead() -> None:
    bars = breakout_bars([10.4, 10.5, 10.6, 10.7, 10.8])
    res = run_backtest(bars, OpeningRangeBreakout(), BIG)
    (t,) = res.trades
    assert t.entry_ts.strftime("%H:%M") == "10:05"
    assert t.exit_reason == "target"
    assert t.stop == 10.1


def test_to_candidate_rounds_conservatively() -> None:
    c = to_candidate("1155", 10.30, 10.105, 10.719, D("0.5"), "orb", "x")
    assert c.entry == D("10.32")  # last + 1 tick, don't chase higher
    assert c.stop == D("10.12")  # rounded up: never a wider stop
    assert c.target == D("10.70")  # rounded down: never a rosier target


def test_scan_produces_full_plan_or_no_trade() -> None:
    bars = breakout_bars([10.3] * 5)
    c = cfg()
    now = datetime(2026, 12, 8, 10, 5, tzinfo=KL)  # 10:00 bar has just closed
    r = scan(
        bars, now, OpeningRangeBreakout(), RiskState(date(2026, 12, 8), c.capital_rm), c, D("0.55")
    )
    (p,) = r.plans
    assert p.stop < p.entry_max < p.target and p.shares % 100 == 0
    assert p.time_exit.strftime("%H:%M") == "16:40"
    assert p.valid_until > p.created
    assert "BUY 1155" in p.text() and "STOP" in p.text() and "[PAPER]" in p.text()
    # no validated probability -> NO TRADE with a reason
    r2 = scan(
        bars, now, OpeningRangeBreakout(), RiskState(date(2026, 12, 8), c.capital_rm), c, None
    )
    assert r2.no_trade and any("win probability" in x for d in r2.rejected for x in d.reasons)


def test_scan_respects_data_delay() -> None:
    bars = breakout_bars([10.3] * 5, delay_min=15)
    c = cfg()
    st = RiskState(date(2026, 12, 8), c.capital_rm)
    early = scan(
        bars, datetime(2026, 12, 8, 10, 5, tzinfo=KL), OpeningRangeBreakout(), st, c, D("0.55")
    )
    assert early.no_trade and not early.rejected  # breakout bar not visible yet
    late = scan(
        bars, datetime(2026, 12, 8, 10, 20, tzinfo=KL), OpeningRangeBreakout(), st, c, D("0.55")
    )
    (p,) = late.plans
    assert p.data_age_min == 15
    assert "data 15 min old" in p.text()


def test_scan_ranks_and_respects_position_limit() -> None:
    syms = ["1155", "5347", "1023"]
    bars = pd.concat([breakout_bars([10.3] * 5, symbol=s) for s in syms], ignore_index=True)
    c = cfg()
    st = RiskState(date(2026, 12, 8), c.capital_rm)
    r = scan(
        bars, datetime(2026, 12, 8, 10, 5, tzinfo=KL), OpeningRangeBreakout(), st, c, D("0.55")
    )
    assert len(r.plans) == 2  # max_concurrent_positions
    assert len(st.positions) == 2
    assert any("max_concurrent_positions" in x for d in r.rejected for x in d.reasons)


def test_scan_empty() -> None:
    bars = breakout_bars([10.3] * 5)
    c = cfg()
    r = scan(
        bars,
        datetime(2026, 12, 8, 8, 0, tzinfo=KL),
        OpeningRangeBreakout(),
        RiskState(date(2026, 12, 8), c.capital_rm),
        c,
        D("0.5"),
    )
    assert r.no_trade


def test_replay_day_target_and_stop() -> None:
    c = cfg()
    win = breakout_bars([10.4, 10.5, 10.6, 10.7, 10.8], symbol="1155")
    ev, st, _scans = replay_day(win, "2026-12-08", OpeningRangeBreakout(), c, D("0.55"))
    kinds = [e.kind for e in ev]
    assert kinds == ["PLAN", "EXIT"]
    assert "TARGET" in ev[1].text
    assert st.realized_pnl_today > 0 and not st.positions
    assert st.cash == c.capital_rm + st.realized_pnl_today

    lose = breakout_bars([10.2, 10.1, 10.0], symbol="1155")
    ev2, st2, _ = replay_day(lose, "2026-12-08", OpeningRangeBreakout(), c, D("0.55"))
    assert "STOP" in ev2[-1].text and st2.consecutive_losses == 1
    assert st2.cash == c.capital_rm + st2.realized_pnl_today


def test_replay_time_exit() -> None:
    c = cfg()
    flat = breakout_bars([10.3] * 56)
    ev, _st, _ = replay_day(flat, "2026-12-08", OpeningRangeBreakout(), c, D("0.55"))
    assert "TIME" in ev[-1].text


def test_replay_summary_and_p_win_from_reports(tmp_path) -> None:  # type: ignore[no-untyped-def]
    import json

    from bursaedge.scanner.cli import p_win_from_reports, summarise

    assert p_win_from_reports("orb_vwap", tmp_path) is None
    (tmp_path / "20261208-1200-orb_vwap.json").write_text(
        json.dumps({"report": {"target_hit": {"trades": 40, "wilson_low": 0.31234}}})
    )
    assert p_win_from_reports("orb_vwap", tmp_path) == D("0.3123")
    (tmp_path / "20261209-1200-orb_vwap.json").write_text(
        json.dumps({"report": {"target_hit": {"trades": 0, "wilson_low": 0}}})
    )
    assert p_win_from_reports("orb_vwap", tmp_path) is None

    c = cfg()
    bars = breakout_bars([10.4, 10.5, 10.6, 10.7, 10.8])
    ev, st, scans = replay_day(bars, "2026-12-08", OpeningRangeBreakout(), c, None)
    md = summarise("2026-12-08", "orb_vwap", None, ev, scans, st.realized_pnl_today)
    assert "NO TRADE all day" in md and "ev_gate: 1" in md
    ev, st, scans = replay_day(bars, "2026-12-08", OpeningRangeBreakout(), c, D("0.55"))
    md = summarise("2026-12-08", "orb_vwap", D("0.55"), ev, scans, st.realized_pnl_today)
    assert "PLAN" in md and "TARGET" in md and "- none" in md
