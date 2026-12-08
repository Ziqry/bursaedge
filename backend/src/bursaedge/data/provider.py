"""Pluggable data provider interface."""

from __future__ import annotations

from datetime import datetime
from typing import Protocol, runtime_checkable

import pandas as pd


@runtime_checkable
class DataProvider(Protocol):
    """A source of Bursa market data. Implementations must fill ``available_ts`` honestly."""

    name: str
    has_quotes: bool
    has_book: bool

    def bars(
        self, symbols: list[str], start: datetime, end: datetime, interval: str
    ) -> pd.DataFrame:
        """Unadjusted OHLCV bars in the canonical schema (see data.schema)."""
        ...

    def corporate_actions(self, symbol: str) -> pd.DataFrame:
        """Columns: symbol, ex_date, type (split|dividend), value, announced_ts (may be NaT)."""
        ...


class LicensedFeedProvider:
    """Placeholder for a licensed Bursa/broker tick + Level 2 feed. Not implemented on purpose."""

    name = "licensed"
    has_quotes = True
    has_book = True

    _MSG = (
        "No licensed Bursa tick/Level 2 feed is configured. This stub exists so the rest of "
        "BursaEdge can be written against the interface; implement it once a feed is purchased."
    )

    def bars(
        self, symbols: list[str], start: datetime, end: datetime, interval: str
    ) -> pd.DataFrame:
        raise NotImplementedError(self._MSG)

    def corporate_actions(self, symbol: str) -> pd.DataFrame:
        raise NotImplementedError(self._MSG)

    def quotes(self, symbols: list[str]) -> pd.DataFrame:
        raise NotImplementedError(self._MSG)

    def book(self, symbol: str, levels: int = 5) -> pd.DataFrame:
        raise NotImplementedError(self._MSG)
