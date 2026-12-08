"""Simple strategies used as baselines and demos. Phase 3 adds the real rule-based baseline."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from bursaedge.backtest.engine import EntryOrder


@dataclass
class DoNothing:
    name: str = "do_nothing"

    def on_bar(self, ts: pd.Timestamp, history: pd.DataFrame) -> Iterable[EntryOrder]:
        return []


@dataclass
class FixedTimeEntry:
    """Buy every symbol at a fixed time of day with % stop/target. A deliberately dumb demo."""

    at: str = "10:00"
    stop_pct: float = 0.01
    target_pct: float = 0.02
    name: str = "fixed_time_entry"

    def on_bar(self, ts: pd.Timestamp, history: pd.DataFrame) -> Iterable[EntryOrder]:
        if ts.strftime("%H:%M") != self.at:
            return []
        now = history[history["ts"] == ts]
        return [
            EntryOrder(
                str(sym),
                stop=float(c) * (1 - self.stop_pct),
                target=float(c) * (1 + self.target_pct),
                reason=f"time {self.at}",
            )
            for sym, c in zip(now["symbol"], now["close"], strict=True)
        ]


@dataclass
class RandomEntry:
    """Random entries with the same stop/target geometry, for the Monte Carlo baseline.

    ``prob`` is the chance per symbol per bar of signalling; calibrate it so the random
    strategy trades about as often as the strategy being tested.
    """

    prob: float
    stop_pct: float = 0.01
    target_pct: float = 0.02
    seed: int = 0
    name: str = "random_entry"
    _rng: np.random.Generator = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._rng = np.random.default_rng(self.seed)

    def on_bar(self, ts: pd.Timestamp, history: pd.DataFrame) -> Iterable[EntryOrder]:
        now = history[history["ts"] == ts]
        picks = now[self._rng.random(len(now)) < self.prob]
        return [
            EntryOrder(
                str(sym),
                stop=float(c) * (1 - self.stop_pct),
                target=float(c) * (1 + self.target_pct),
                reason="random",
            )
            for sym, c in zip(picks["symbol"], picks["close"], strict=True)
        ]
