"""Yahoo Finance provider for Bursa (.KL) symbols. Prototype quality only.

Known limits (also in README "Known limitations"):
- Intraday data is delayed; we assume ``delay`` (default 15 min) when stamping ``available_ts``.
- Short intraday history (roughly: 1m ~ last 30 days, 5m/15m ~ last 60 days).
- No bid/ask, no Level 2, no auction prints, no delisted symbols (survivorship bias).
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime
from typing import Any

import pandas as pd

from bursaedge.data.schema import BAR_COLUMNS, INTERVALS, empty_bars, validate_bars
from bursaedge.market.calendar import KL

Downloader = Callable[..., pd.DataFrame]
DEFAULT_DELAY = pd.Timedelta(minutes=15)


def bursa_to_yahoo(code: str) -> str:
    """'1155' -> '1155.KL'. Already-suffixed symbols pass through."""
    return code if code.endswith(".KL") else f"{code}.KL"


def _default_downloader(**kwargs: Any) -> pd.DataFrame:
    import yfinance as yf  # imported lazily so tests never touch the network

    return yf.download(**kwargs)  # type: ignore[no-any-return]


class YahooProvider:
    name = "yahoo"
    has_quotes = False
    has_book = False

    def __init__(
        self,
        delay: pd.Timedelta = DEFAULT_DELAY,
        downloader: Downloader | None = None,
        actions_fetcher: Callable[[str], pd.DataFrame] | None = None,
    ) -> None:
        self.delay = delay
        self._download = downloader or _default_downloader
        self._actions = actions_fetcher

    def bars(
        self, symbols: list[str], start: datetime, end: datetime, interval: str
    ) -> pd.DataFrame:
        if interval not in INTERVALS:
            raise ValueError(f"unsupported interval {interval}")
        tickers = [bursa_to_yahoo(s) for s in symbols]
        raw = self._download(
            tickers=tickers,
            start=start,
            end=end,
            interval=interval,
            auto_adjust=False,
            actions=False,
            group_by="ticker",
            progress=False,
            threads=False,
        )
        out = self.normalise(raw, tickers, interval)
        validate_bars(out)
        return out

    def normalise(self, raw: pd.DataFrame, tickers: list[str], interval: str) -> pd.DataFrame:
        if raw is None or raw.empty:
            return empty_bars()
        frames = []
        for t in tickers:
            sub: pd.DataFrame
            if isinstance(raw.columns, pd.MultiIndex):
                if t not in raw.columns.get_level_values(0):
                    continue
                sub = pd.DataFrame(raw[t]).copy()
            else:
                sub = raw.copy()
            sub = sub.dropna(subset=["Open", "High", "Low", "Close"], how="all")
            # Yahoo often appends a placeholder for the bar still forming: flat OHLC, zero volume.
            # It is not a completed bar, so it is dropped rather than stored.
            if not sub.empty:
                last = sub.iloc[-1]
                if (
                    last["Volume"] == 0
                    and last["Open"] == last["High"] == last["Low"] == last["Close"]
                ):
                    sub = sub.iloc[:-1]
            if sub.empty:
                continue
            idx = pd.DatetimeIndex(sub.index)
            idx = idx.tz_localize(KL) if idx.tz is None else idx.tz_convert(KL)
            frames.append(
                pd.DataFrame(
                    {
                        "symbol": t.removesuffix(".KL"),
                        "ts": idx,
                        "interval": interval,
                        "open": sub["Open"].to_numpy(dtype=float),
                        "high": sub["High"].to_numpy(dtype=float),
                        "low": sub["Low"].to_numpy(dtype=float),
                        "close": sub["Close"].to_numpy(dtype=float),
                        "volume": sub["Volume"].fillna(0).to_numpy(dtype=float),
                        "provider": self.name,
                        "available_ts": idx + INTERVALS[interval] + self.delay,
                    }
                )
            )
        if not frames:
            return empty_bars()
        return pd.concat(frames, ignore_index=True)[BAR_COLUMNS]

    def corporate_actions(self, symbol: str) -> pd.DataFrame:
        if self._actions is None:
            import yfinance as yf

            acts = yf.Ticker(bursa_to_yahoo(symbol)).actions
        else:
            acts = self._actions(symbol)
        rows = []
        for ts, row in acts.iterrows():
            ex = pd.Timestamp(str(ts))
            if row.get("Stock Splits", 0):
                rows.append((symbol, ex.date(), "split", float(row["Stock Splits"])))
            if row.get("Dividends", 0):
                rows.append((symbol, ex.date(), "dividend", float(row["Dividends"])))
        df = pd.DataFrame(rows, columns=["symbol", "ex_date", "type", "value"])
        # Yahoo gives no announcement time. Conservative choice: treat an action as known only
        # from its ex-date open, so adjustments can never use information earlier than that.
        df["announced_ts"] = pd.to_datetime(df["ex_date"]).dt.tz_localize(KL)
        return df
