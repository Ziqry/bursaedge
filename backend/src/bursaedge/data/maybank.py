"""Maybank live-quotes page reader (Phase 1b, optional).

A read-only browser extension (``extension/maybank-reader``) runs inside Ziqry's own logged-in
Maybank Live Quotes grid (jqGrid, inner iframe ``csmsq.aspx``), reads the visible quote cells by
field name and POSTs snapshots to this API on 127.0.0.1. BursaEdge never sees credentials, never
opens its own connection to Maybank and never touches order or account functions.

Quantities on the page (B-Q, S-Q, L-V, Vol) are in board lots of 100 shares.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, field_validator
from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Float,
    Integer,
    String,
    Table,
    insert,
    select,
)
from sqlalchemy.engine import Engine

from bursaedge.data.schema import BAR_COLUMNS, INTERVALS, empty_bars
from bursaedge.data.storage import metadata
from bursaedge.market.calendar import KL

LOT = 100

quote = Table(
    "quote",
    metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("symbol", String(16), nullable=False, index=True),
    Column("ts", DateTime(timezone=True), nullable=False, index=True),  # captured in browser
    Column("received_ts", DateTime(timezone=True), nullable=False),
    Column("provider", String(16), nullable=False),
    Column("bid", Float),
    Column("bid_qty", Float),  # shares
    Column("ask", Float),
    Column("ask_qty", Float),  # shares
    Column("last", Float),
    Column("last_qty", Float),  # shares
    Column("volume", Float),  # cumulative shares today
    Column("vwap", Float),
    Column("theoretical", Float),  # T-O auction price
    Column("prev_close", Float),
    Column("status", String(24)),
    Column("idss", Boolean),
    Column("shariah", Boolean),
    Column("mode", String(24)),  # e.g. "Real Time"
)


def _num(v: Any) -> float | None:
    """Parse a cell like '3.280', '-0.050', '1,234', '-' or '' into a float (None if absent)."""
    if v is None:
        return None
    s = str(v).strip().replace(",", "").rstrip("%")
    if s in ("", "-", "--"):
        return None
    try:
        return float(s)
    except ValueError:
        return None


class QuoteRow(BaseModel):
    """One grid row as read by the extension, keyed by jqGrid field names."""

    model_config = ConfigDict(extra="ignore")

    stock_code: str = Field(min_length=1, max_length=16)
    stock_name: str = ""
    prv_close: str | None = None
    buy: str | None = None
    bq: str | None = None
    sell: str | None = None
    sq: str | None = None
    ldp: str | None = None
    lv: str | None = None
    volt: str | None = None
    vwap: str | None = None
    to: str | None = None
    stat: str | None = None
    idss_ind: str | None = None
    sya_ind: str | None = None
    ftm: str | None = None

    @field_validator("stock_code")
    @classmethod
    def _code(cls, v: str) -> str:
        v = v.strip()
        if not v.replace("-", "").isalnum():
            raise ValueError("bad stock code")
        return v


class QuoteSnapshot(BaseModel):
    captured_ts: datetime
    rows: list[QuoteRow] = Field(max_length=2000)

    @field_validator("captured_ts")
    @classmethod
    def _aware(cls, v: datetime) -> datetime:
        if v.tzinfo is None:
            raise ValueError("captured_ts must include a timezone")
        return v


def _flag(v: str | None, marker_in_name: bool) -> bool | None:
    if v is not None and v.strip():
        return v.strip().lower() in ("yes", "y", "1", "true")
    return marker_in_name or None


def snapshot_rows(snap: QuoteSnapshot) -> list[dict[str, Any]]:
    received = datetime.now(UTC)
    out = []
    for r in snap.rows:
        lots = {k: _num(getattr(r, k)) for k in ("bq", "sq", "lv", "volt")}
        out.append(
            {
                "symbol": r.stock_code,
                "ts": snap.captured_ts,
                "received_ts": received,
                "provider": "maybank",
                "bid": _num(r.buy),
                "bid_qty": None if lots["bq"] is None else lots["bq"] * LOT,
                "ask": _num(r.sell),
                "ask_qty": None if lots["sq"] is None else lots["sq"] * LOT,
                "last": _num(r.ldp),
                "last_qty": None if lots["lv"] is None else lots["lv"] * LOT,
                "volume": None if lots["volt"] is None else lots["volt"] * LOT,
                "vwap": _num(r.vwap),
                "theoretical": _num(r.to),
                "prev_close": _num(r.prv_close),
                "status": (r.stat or "").strip()[:24] or None,
                "idss": _flag(r.idss_ind, "⌃" in r.stock_name or "^" in r.stock_name),
                "shariah": _flag(r.sya_ind, "°" in r.stock_name),
                "mode": (r.ftm or "").strip()[:24] or None,
            }
        )
    return out


def write_snapshot(engine: Engine, snap: QuoteSnapshot) -> int:
    rows = snapshot_rows(snap)
    if rows:
        with engine.begin() as conn:
            conn.execute(insert(quote), rows)
    return len(rows)


def read_quotes(engine: Engine, start: datetime, end: datetime) -> pd.DataFrame:
    with engine.connect() as conn:
        rows = conn.execute(
            select(quote).where(quote.c.ts >= start, quote.c.ts < end).order_by(quote.c.ts)
        ).mappings()
        df = pd.DataFrame([dict(r) for r in rows])
    if df.empty:
        return df
    for c in ("ts", "received_ts"):
        df[c] = pd.to_datetime(df[c], utc=True).dt.tz_convert(KL)
    return df


def quotes_to_bars(quotes: pd.DataFrame, interval: str = "5m") -> pd.DataFrame:
    """Build OHLCV bars from quote snapshots (last price; volume from cumulative-volume deltas).

    Snapshots only sample the last price, so true highs/lows between snapshots can be missed.
    ``available_ts`` = bar end (the page is real time, so no extra delay).
    """
    if quotes.empty:
        return empty_bars()
    step = INTERVALS[interval]
    q = quotes.dropna(subset=["last"]).sort_values("ts").copy()
    q["bar"] = q["ts"].dt.floor(step)
    frames = []
    for sym, g in q.groupby("symbol"):
        g = g.copy()
        vol = g["volume"].ffill()
        g["dv"] = vol.diff().clip(lower=0).fillna(0)
        agg = g.groupby("bar").agg(
            open=("last", "first"),
            high=("last", "max"),
            low=("last", "min"),
            close=("last", "last"),
            volume=("dv", "sum"),
        )
        agg = agg.reset_index().rename(columns={"bar": "ts"})
        agg["symbol"] = str(sym)
        agg["interval"] = interval
        agg["provider"] = "maybank"
        agg["available_ts"] = agg["ts"] + step
        frames.append(agg)
    return pd.concat(frames, ignore_index=True)[BAR_COLUMNS]


class MaybankScreenProvider:
    """DataProvider backed by snapshots the browser extension pushed into the database."""

    name = "maybank"
    has_quotes = True
    has_book = False

    def __init__(self, engine: Engine) -> None:
        self.engine = engine

    def bars(
        self, symbols: list[str], start: datetime, end: datetime, interval: str
    ) -> pd.DataFrame:
        q = read_quotes(self.engine, start, end)
        if q.empty:
            return empty_bars()
        return quotes_to_bars(q[q["symbol"].isin(symbols)], interval)

    def quotes(self, symbols: list[str], start: datetime, end: datetime) -> pd.DataFrame:
        q = read_quotes(self.engine, start, end)
        return q if q.empty else q[q["symbol"].isin(symbols)]

    def corporate_actions(self, symbol: str) -> pd.DataFrame:
        raise NotImplementedError("Maybank page reader provides quotes only; use Yahoo for actions")


def last_snapshot_ts(engine: Engine) -> datetime | None:
    with engine.connect() as conn:
        row = conn.execute(select(quote.c.received_ts).order_by(quote.c.id.desc()).limit(1)).first()
    if not row:
        return None
    ts: datetime = row[0]
    return ts if ts.tzinfo else ts.replace(tzinfo=UTC)
