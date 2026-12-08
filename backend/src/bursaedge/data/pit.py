"""Point-in-time access. The ONLY way feature and label code may read market data."""

from __future__ import annotations

from datetime import datetime

import pandas as pd

from bursaedge.data.schema import validate_bars


class PointInTimeBars:
    """Wraps a bar frame and only ever returns rows that were available at the query time."""

    def __init__(self, bars: pd.DataFrame) -> None:
        validate_bars(bars)
        self._bars = bars.sort_values(["symbol", "ts"]).reset_index(drop=True)

    def as_of(self, t: datetime | pd.Timestamp, symbol: str | None = None) -> pd.DataFrame:
        ts = pd.Timestamp(t)
        if ts.tzinfo is None:
            raise ValueError("as_of requires a timezone-aware timestamp")
        df = self._bars
        mask = df["available_ts"] <= ts
        if symbol is not None:
            mask &= df["symbol"] == symbol
        return df.loc[mask].copy()


def adjustment_factors(actions: pd.DataFrame, as_of: pd.Timestamp) -> pd.DataFrame:
    """Split adjustment factors using only actions known at ``as_of``.

    Returns columns ex_date, factor: multiply prices strictly before ex_date by factor.
    Dividends are not price-adjusted for intraday use (no overnight holds), only recorded.
    """
    known = actions[(actions["type"] == "split") & (actions["announced_ts"] <= as_of)]
    out = known[["ex_date"]].copy()
    out["factor"] = 1.0 / known["value"].astype(float)
    return out.reset_index(drop=True)


def adjust_prices(bars: pd.DataFrame, actions: pd.DataFrame, as_of: pd.Timestamp) -> pd.DataFrame:
    """Return a copy of ``bars`` with OHLC split-adjusted as seen at ``as_of``."""
    out = bars.copy()
    for _, a in adjustment_factors(actions, as_of).iterrows():
        before = out["ts"].dt.date < a["ex_date"]
        for col in ("open", "high", "low", "close"):
            out.loc[before, col] = out.loc[before, col] * a["factor"]
        out.loc[before, "volume"] = out.loc[before, "volume"] / a["factor"]
    return out
