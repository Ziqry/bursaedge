from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import pandas as pd
import pytest
from sqlalchemy.engine import Engine

from bursaedge.data import storage
from bursaedge.market.calendar import KL


def yahoo_like_frame(
    day: str = "2026-12-08", symbol: str = "1155.KL", seed: int = 0
) -> pd.DataFrame:
    """A yfinance-shaped (MultiIndex columns) 5m frame covering both continuous sessions."""
    rng = np.random.default_rng(seed)
    am = pd.date_range(f"{day} 09:00", f"{day} 12:25", freq="5min", tz=KL)
    pm = pd.date_range(f"{day} 14:30", f"{day} 16:40", freq="5min", tz=KL)
    idx = am.append(pm)
    close = 9.50 + np.cumsum(rng.normal(0, 0.01, len(idx)))
    close = np.round(close / 0.01) * 0.01
    open_ = np.r_[close[0], close[:-1]]
    high = np.maximum(open_, close) + 0.01
    low = np.minimum(open_, close) - 0.01
    vol = rng.integers(1_000, 50_000, len(idx)).astype(float)
    cols = pd.MultiIndex.from_product(
        [[symbol], ["Open", "High", "Low", "Close", "Adj Close", "Volume"]]
    )
    data = np.column_stack([open_, high, low, close, close, vol])
    return pd.DataFrame(data, index=idx.tz_convert("UTC"), columns=cols)


@pytest.fixture
def engine(tmp_path: pytest.TempPathFactory) -> Iterator[Engine]:
    eng = storage.make_engine(f"sqlite:///{tmp_path}/t.db")  # type: ignore[operator]
    storage.init_db(eng)
    yield eng
    eng.dispose()
