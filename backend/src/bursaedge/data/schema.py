"""Canonical bar frame used everywhere in BursaEdge.

Every row carries two timestamps:
- ``ts``: start of the bar (event time, tz-aware, Asia/Kuala_Lumpur).
- ``available_ts``: the earliest moment BursaEdge could have known this bar
  (bar end + provider delay). All feature/label code must filter on this column.
"""

from __future__ import annotations

import pandas as pd

BAR_COLUMNS = [
    "symbol",
    "ts",
    "interval",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "provider",
    "available_ts",
]

INTERVALS: dict[str, pd.Timedelta] = {
    "1m": pd.Timedelta(minutes=1),
    "5m": pd.Timedelta(minutes=5),
    "15m": pd.Timedelta(minutes=15),
    "30m": pd.Timedelta(minutes=30),
    "60m": pd.Timedelta(minutes=60),
    "1d": pd.Timedelta(days=1),
}


def empty_bars() -> pd.DataFrame:
    return pd.DataFrame({c: pd.Series(dtype="object") for c in BAR_COLUMNS})


def validate_bars(df: pd.DataFrame) -> None:
    """Raise if a bar frame breaks the contract (missing columns, naive timestamps, leakage)."""
    missing = set(BAR_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"bar frame missing columns: {sorted(missing)}")
    if df.empty:
        return
    for col in ("ts", "available_ts"):
        if getattr(df[col].dt, "tz", None) is None:
            raise ValueError(f"{col} must be timezone-aware")
    durations = df["interval"].map(INTERVALS)
    if durations.isna().any():
        raise ValueError("unknown interval in bar frame")
    if (df["available_ts"] < df["ts"] + durations).any():
        raise ValueError("available_ts earlier than bar end: lookahead")
