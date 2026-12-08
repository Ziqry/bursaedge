"""Vectorised trade outcomes for the random-entry Monte Carlo.

Running the full event engine 1,000 times on ~100 stocks x 2 months takes hours. Instead we
precompute, for EVERY possible entry bar, the net P&L of a trade entered there with the same fill,
sizing, stop/target, flat-by and cost rules as the engine. A random-entry run is then a random
sample of those outcomes (one per symbol per day), which takes milliseconds.

Simplification versus the engine (documented in reports): the max-concurrent-positions and cash
interactions between overlapping random trades are ignored; each sampled trade is sized on the
full capital, and max_volume_pct is not applied.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from bursaedge.backtest.engine import BacktestConfig
from bursaedge.data.schema import INTERVALS
from bursaedge.market.calendar import KL
from bursaedge.market.config import bursa_config


def tick_array(px: np.ndarray) -> np.ndarray:
    bands = bursa_config().ticks.securities
    out = np.full(px.shape, float(bands[0].tick))
    for b in bands:
        out = np.where(px >= float(b.from_), float(b.tick), out)
    return out


def shift_ticks(px: np.ndarray, n: int, up: bool) -> np.ndarray:
    """Vectorised engine._px: move ``n`` ticks (tick re-read at each step), then round to tick."""
    p = np.asarray(px, dtype=float).copy()
    for _ in range(n):
        p = p + tick_array(p) if up else p - tick_array(p)
    t = tick_array(p)
    q = np.ceil(p / t - 1e-9) if up else np.floor(p / t + 1e-9)
    out: np.ndarray = np.round(q * t, 4)
    return out


def side_fees(value: np.ndarray, profile: str | None = None) -> np.ndarray:
    """Vectorised equivalent of market.costs.side_cost(...).total (tested against it)."""
    c = bursa_config().costs
    prof = c.brokerage_profiles[profile or c.default_brokerage_profile]

    def rm(x: np.ndarray) -> np.ndarray:
        return np.floor(x * 100 + 0.5 + 1e-9) / 100

    brokerage = rm(np.maximum(value * float(prof.rate), float(prof.min_fee)))
    sst = rm(brokerage * float(c.sst_on_brokerage.rate))
    cf = c.clearing_fee
    clearing = rm(
        np.minimum(
            np.maximum(value * float(cf.rate), float(cf.min_per_contract)),
            float(cf.max_per_contract),
        )
    )
    sd = c.stamp_duty
    stamp = rm(
        np.minimum(
            np.ceil(value / 1000 - 1e-9) * float(sd.per_thousand), float(sd.max_per_contract)
        )
    )
    fees = brokerage + sst + clearing + stamp
    return np.where(value > 0, fees, 0.0)


def size_array(entry: np.ndarray, stop: np.ndarray, cfg: BacktestConfig) -> np.ndarray:
    """Vectorised risk_size: largest lot count whose price risk + round-trip fees fit the budget."""
    budget = cfg.capital * cfg.risk_pct
    risk = entry - stop
    shares = np.where(risk > 0, np.floor(budget / np.where(risk > 0, risk, 1) / 100) * 100, 0)
    shares = np.minimum(shares, np.floor(cfg.capital / entry / 100) * 100)
    for _ in range(200):  # shrink lot by lot until it fits (vectorised)
        fees = side_fees(shares * entry, cfg.brokerage_profile) + side_fees(
            shares * stop, cfg.brokerage_profile
        )
        bad = (shares > 0) & (shares * risk + fees > budget)
        if not bad.any():
            break
        shares = np.where(bad, shares - 100, shares)
    sized: np.ndarray = np.maximum(shares, 0)
    return sized


def entry_outcomes(
    bars: pd.DataFrame, cfg: BacktestConfig, stop_pct: float, target_pct: float
) -> pd.DataFrame:
    """Net P&L of a trade signalled at each bar (entered at the next bar open), per the engine's
    rules. Returns columns: symbol, day, signal_ts, net_pnl, shares."""
    if bars.empty:
        return pd.DataFrame(columns=["symbol", "day", "signal_ts", "net_pnl", "shares"])
    step = INTERVALS[bars["interval"].iloc[0]]
    flat_t = bursa_config().sessions.policy_flat_by
    spread = cfg.spread_ticks + cfg.slippage_ticks
    df = bars.sort_values(["symbol", "ts"]).copy()
    df["ts"] = df["ts"].dt.tz_convert(KL)
    df["day"] = df["ts"].dt.date
    out = []
    for (sym, day), g in df.groupby(["symbol", "day"], sort=False):
        ts = g["ts"].to_numpy()
        o, h, lo, c = (g[k].to_numpy(dtype=float) for k in ("open", "high", "low", "close"))
        n = len(g)
        if n < 3:
            continue
        cutoff = pd.Timestamp.combine(pd.Timestamp(str(day)).date(), flat_t).tz_localize(KL)
        ends = pd.DatetimeIndex(ts) + step
        live = np.asarray(ends < cutoff)  # bars the strategy may signal on / enter on
        sig = np.arange(n - 1)
        sig = sig[live[sig] & live[sig + 1]]
        if len(sig) == 0:
            continue
        e = sig + 1
        ref = c[sig]
        stop = ref * (1 - stop_pct)
        target = ref * (1 + target_pct)
        entry = shift_ticks(o[e], spread, up=True)
        ok = stop < entry
        # time exit, as the engine: first bar whose end reaches the cutoff (16:40 bar for 5m);
        # if the day has no such bar, its last bar (the engine would carry it to data end).
        at_cut = np.nonzero(np.asarray(ends >= cutoff))[0]
        last = int(at_cut[0]) if len(at_cut) else n - 1
        exit_px = np.empty(len(e))
        for k, (ei, s_, t_) in enumerate(zip(e, stop, target, strict=True)):
            seg = slice(ei, last + 1)
            hit_s = np.nonzero(lo[seg] <= s_)[0]
            hit_t = np.nonzero(h[seg] >= t_)[0]
            js = hit_s[0] if len(hit_s) else np.inf
            jt = hit_t[0] if len(hit_t) else np.inf
            if js <= jt and js != np.inf:
                j = ei + int(js)
                base = s_ if j == ei else min(s_, o[j])
            elif jt != np.inf:
                j = ei + int(jt)
                base = t_ if j == ei else max(t_, o[j])
            else:
                base = c[last]
            exit_px[k] = base
        exit_px = shift_ticks(exit_px, spread, up=False)
        shares = size_array(entry, stop, cfg)
        shares = np.where(ok, shares, 0)
        fees = side_fees(shares * entry, cfg.brokerage_profile) + side_fees(
            shares * exit_px, cfg.brokerage_profile
        )
        pnl = (exit_px - entry) * shares - fees
        out.append(
            pd.DataFrame(
                {"symbol": sym, "day": day, "signal_ts": ts[sig], "net_pnl": pnl, "shares": shares}
            )
        )
    if not out:
        return pd.DataFrame(columns=["symbol", "day", "signal_ts", "net_pnl", "shares"])
    return pd.concat(out, ignore_index=True)


def sample_random_runs(
    outcomes: pd.DataFrame, n_trades: int, runs: int, seed: int = 0
) -> np.ndarray:
    """Net P&L of ``runs`` random strategies, each taking ``n_trades`` trades at random entry
    bars, at most one per symbol per day. Entries too small to size (0 shares) still count as a
    'signal that could not trade', like the real strategy."""
    if outcomes.empty or n_trades <= 0:
        return np.zeros(runs)
    rng = np.random.default_rng(seed)
    groups = outcomes.groupby(["symbol", "day"]).indices
    keys = list(groups)
    pnl = outcomes["net_pnl"].to_numpy()
    k = min(n_trades, len(keys))
    res = np.empty(runs)
    for r in range(runs):
        chosen = rng.choice(len(keys), size=k, replace=False)
        idx = [int(rng.choice(groups[keys[int(i)]])) for i in chosen]
        res[r] = pnl[idx].sum()
    return res
