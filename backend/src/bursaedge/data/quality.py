"""Data-quality checks: gaps, stale prices, outliers, session alignment, invariants."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from bursaedge.data.schema import INTERVALS
from bursaedge.market.calendar import KL, is_trading_day
from bursaedge.market.config import bursa_config


@dataclass(frozen=True)
class Issue:
    symbol: str
    ts: pd.Timestamp
    check: str
    severity: str  # info | warn | error
    detail: str

    def as_dict(self) -> dict[str, object]:
        d = asdict(self)
        d["ts"] = self.ts.isoformat()
        return d


def expected_bar_starts(day: pd.Timestamp, interval: str) -> pd.DatetimeIndex:
    """Bar start times within continuous phases on a trading day."""
    step = INTERVALS[interval]
    out: list[pd.Timestamp] = []
    if not is_trading_day(day.date()):
        return pd.DatetimeIndex(out)
    for ph in bursa_config().sessions.phases:
        if ph.kind != "continuous":
            continue
        t = pd.Timestamp.combine(day.date(), ph.start).tz_localize(KL)
        end = pd.Timestamp.combine(day.date(), ph.end).tz_localize(KL)
        while t + step <= end:
            out.append(t)
            t += step
    return pd.DatetimeIndex(out)


def check_invariants(df: pd.DataFrame) -> list[Issue]:
    issues = []
    bad = df[
        (df[["open", "high", "low", "close"]] <= 0).any(axis=1)
        | (df["high"] < df[["open", "close", "low"]].max(axis=1))
        | (df["low"] > df[["open", "close", "high"]].min(axis=1))
        | (df["volume"] < 0)
    ]
    for _, r in bad.iterrows():
        issues.append(Issue(r["symbol"], r["ts"], "invariant", "error", "OHLC/volume inconsistent"))
    return issues


def check_session_alignment(df: pd.DataFrame) -> list[Issue]:
    """Intraday bars must start inside a continuous phase on a trading day.

    Bars in the pre-closing / trading-at-last phases (16:45-17:00) are real closing-auction
    prints: recorded as ``info`` so they are visible but never treated as data errors.
    """
    issues = []
    intraday = df[df["interval"] != "1d"]
    for _, r in intraday.iterrows():
        ts: pd.Timestamp = r["ts"].tz_convert(KL)
        kind = None
        if is_trading_day(ts.date()):
            for ph in bursa_config().sessions.phases:
                if ph.start <= ts.time() < ph.end:
                    kind = ph.kind
        if kind == "continuous":
            continue
        if kind in ("trading_at_last", "auction_call"):
            issues.append(Issue(r["symbol"], ts, "auction_phase", "info", f"bar in {kind} phase"))
        else:
            issues.append(
                Issue(r["symbol"], ts, "off_session", "warn", "bar outside trading phases")
            )
    return issues


def check_gaps(
    df: pd.DataFrame,
    interval: str,
    window_start: pd.Timestamp | None = None,
    window_end: pd.Timestamp | None = None,
) -> list[Issue]:
    """Missing continuous-session bars, only within [window_start, window_end).

    Defaults: the earliest and latest bar in the whole frame (all symbols), so a request that
    starts mid-morning or a session still in progress is not reported as missing data.
    """
    issues: list[Issue] = []
    sub = df[df["interval"] == interval]
    if sub.empty:
        return issues
    step = INTERVALS[interval]
    lo = window_start if window_start is not None else sub["ts"].min()
    hi = window_end if window_end is not None else sub["ts"].max() + step
    for sym, g in sub.groupby("symbol"):
        days = g["ts"].dt.tz_convert(KL).dt.normalize().unique()
        have = set(g["ts"])
        for day in days:
            missing = [
                t
                for t in expected_bar_starts(pd.Timestamp(day), interval)
                if lo <= t and t + step <= hi and t not in have
            ]
            if missing:
                issues.append(
                    Issue(
                        str(sym),
                        missing[0],
                        "gap",
                        "warn" if len(missing) < 6 else "error",
                        f"{len(missing)} missing {interval} bars on {pd.Timestamp(day).date()}",
                    )
                )
    return issues


def check_stale(df: pd.DataFrame, run: int = 12) -> list[Issue]:
    """Flag runs of identical OHLC with zero volume (feed not updating)."""
    issues = []
    for sym, g in df.sort_values("ts").groupby("symbol"):
        flat = (g["open"] == g["close"]) & (g["high"] == g["low"]) & (g["volume"] == 0)
        same = flat & (g["close"] == g["close"].shift())
        streak = same.groupby((~same).cumsum()).cumsum()
        hits = g[streak >= run]
        if not hits.empty:
            issues.append(
                Issue(
                    str(sym),
                    hits["ts"].iloc[0],
                    "stale",
                    "warn",
                    f"{run}+ unchanged zero-volume bars",
                )
            )
    return issues


def check_outliers(df: pd.DataFrame, k: float = 10.0) -> list[Issue]:
    """Bar-to-bar log returns beyond k robust standard deviations (MAD-based)."""
    issues = []
    for sym, g in df.sort_values("ts").groupby("symbol"):
        r = np.log(g["close"]).diff().dropna()
        if len(r) < 20:
            continue
        mad = float((r - r.median()).abs().median()) * 1.4826
        if mad == 0:
            continue
        z = (r - r.median()).abs() / mad
        for idx in z[z > k].index:
            issues.append(
                Issue(
                    str(sym),
                    g.loc[idx, "ts"],
                    "outlier",
                    "warn",
                    f"return {r[idx]:+.2%}, z={z[idx]:.0f}",
                )
            )
    return issues


def run_all(df: pd.DataFrame, interval: str) -> list[Issue]:
    if df.empty:
        return []
    return (
        check_invariants(df)
        + check_session_alignment(df)
        + check_gaps(df, interval)
        + check_stale(df)
        + check_outliers(df)
    )
