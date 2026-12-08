from __future__ import annotations

from decimal import Decimal

import numpy as np
import pandas as pd
import pytest

from bursaedge.backtest.engine import BacktestConfig, _px, risk_size, run_backtest
from bursaedge.backtest.fast import (
    entry_outcomes,
    sample_random_runs,
    shift_ticks,
    side_fees,
    size_array,
)
from bursaedge.market.costs import side_cost
from tests.test_backtest import BIG, FLAT, BuyOnceAt, make_bars


@pytest.mark.parametrize("profile", ["maybank_cash", "maybank_nonmargin"])
def test_side_fees_matches_side_cost(profile: str) -> None:
    values = np.array([0, 1, 500, 999.99, 1000, 1000.01, 7999, 8000, 25432.5, 1e6, 5e6])
    got = side_fees(values, profile)
    want = [float(side_cost(Decimal(str(v)), profile=profile).total) for v in values]
    assert got == pytest.approx(want, abs=1e-9)


def test_shift_ticks_matches_engine() -> None:
    px = np.array([0.495, 0.995, 1.0, 9.99, 10.0, 99.98, 100.0, 3.456])
    for n in (0, 1, 2):
        for up in (True, False):
            want = [_px(float(p), n, up) for p in px]
            assert shift_ticks(px, n, up) == pytest.approx(want), (n, up)


@pytest.mark.parametrize("capital", [8000.0, 20000.0, 50000.0])
def test_size_array_matches_risk_size(capital: float) -> None:
    cfg = BacktestConfig(capital=capital)
    entry = np.array([10.02, 1.23, 0.55, 4.5, 2.0, 105.0])
    stop = np.array([9.80, 1.20, 0.50, 4.4, 2.1, 100.0])
    want = [risk_size(capital, e, s, cfg, capital) for e, s in zip(entry, stop, strict=True)]
    assert size_array(entry, stop, cfg).tolist() == want


def _engine_net(path: list[float], at: str, stop: float, target: float) -> float:
    res = run_backtest(make_bars(path), BuyOnceAt(at, stop, target), BIG)
    return sum(t.net_pnl for t in res.trades)


@pytest.mark.parametrize(
    "path",
    [
        FLAT,
        FLAT[:20] + [9.70] * 49,  # gap through stop
        FLAT[:20] + [10.60] * 49,  # gap through target
        FLAT[:15] + [10.10, 10.20, 10.30, 10.40, 10.50, 10.60] + [10.60] * 48,
    ],
)
def test_entry_outcomes_match_engine(path: list[float]) -> None:
    bars = make_bars(path)
    out = entry_outcomes(bars, BIG, stop_pct=0.02, target_pct=0.05)
    row = out[out["signal_ts"] == pd.Timestamp("2026-12-08 10:00", tz="Asia/Kuala_Lumpur")]
    assert len(row) == 1
    ref = 10.00  # close of the 10:00 bar in every path above
    want = _engine_net(path, "10:00", ref * 0.98, ref * 1.05)
    assert float(row["net_pnl"].iloc[0]) == pytest.approx(want, abs=0.01)


def test_entry_outcomes_respect_flat_by_and_empty() -> None:
    out = entry_outcomes(make_bars(FLAT), BIG, 0.02, 0.05)
    last_sig = out["signal_ts"].max()
    assert last_sig.strftime("%H:%M") == "16:30"  # entry 16:35 is the last allowed
    assert entry_outcomes(make_bars(FLAT).iloc[0:0], BIG, 0.02, 0.05).empty


def test_rm8000_most_entries_unsizable() -> None:
    out = entry_outcomes(make_bars(FLAT), BacktestConfig(capital=8000), 0.02, 0.05)
    assert (out["shares"] == 0).all()
    assert (out["net_pnl"] == 0).all()


def test_sample_random_runs() -> None:
    bars = pd.concat(
        [
            make_bars(FLAT, symbol=s, day=d)
            for s in ("1155", "5347")
            for d in ("2026-12-08", "2026-12-09")
        ]
    )
    out = entry_outcomes(bars, BIG, 0.02, 0.05)
    r = sample_random_runs(out, n_trades=3, runs=50, seed=1)
    assert r.shape == (50,)
    assert (r < 0).all()  # flat market: every random trade loses spread + fees
    assert np.array_equal(r, sample_random_runs(out, 3, 50, seed=1))  # reproducible
    assert (sample_random_runs(out.iloc[0:0], 3, 5) == 0).all()
