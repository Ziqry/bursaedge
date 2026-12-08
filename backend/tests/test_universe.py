from __future__ import annotations

from datetime import date

import pandas as pd
import pytest

from bursaedge.data.universe import (
    build_universe,
    classify,
    excluded_codes,
    latest_listing,
    load_statuses,
    load_universe_config,
    statuses_as_of,
)
from bursaedge.market.calendar import KL


def test_listing_snapshot_loads() -> None:
    snap = latest_listing("MAIN")
    df = snap.df
    assert len(df) > 800
    assert snap.retrieved_on == date(2026, 12, 8)
    assert snap.source_url.startswith("https://www.bursamalaysia.com/")
    row = df.set_index("bursa_code").loc["1155"]
    assert row["name"] == "MALAYAN BANKING BERHAD"
    assert row["yahoo_symbol"] == "1155.KL"
    assert df["bursa_code"].str.len().min() >= 4  # leading zeros kept (e.g. 0166)


@pytest.mark.parametrize(
    ("name", "kind"),
    [
        ("KLCC PROP&REITS-STAPLED SEC", "STAPLED"),
        ("SUNWAY REAL ESTATE INVESTMENT TRUST", "REIT"),
        ("HEKTAR REITS", "REIT"),
        ("CAPITALAND MALAYSIA TRUST", "TRUST"),
        ("MALAYAN BANKING BERHAD", "ORDINARY_SHARE"),
    ],
)
def test_classify(name: str, kind: str) -> None:
    assert classify(name) == kind


def test_status_lists_point_in_time() -> None:
    st = load_statuses()
    assert statuses_as_of(st, date(2026, 10, 29)).empty  # list not yet published
    codes = excluded_codes(st, date(2026, 12, 8), ["PN17", "GN3", "SUSPENDED"])
    assert {"5169", "2283", "7145"} <= codes
    assert "1155" not in codes


def _daily(symbol: str, close: float, volume: float, n: int = 25) -> pd.DataFrame:
    ts = pd.bdate_range("2026-10-27", periods=n, tz=KL)
    return pd.DataFrame({"symbol": symbol, "ts": ts, "close": close, "volume": volume})


def test_build_universe_reasons() -> None:
    listing = latest_listing("MAIN").df
    daily = pd.concat(
        [
            _daily("1155", 10.0, 5_000_000),  # liquid bank: eligible
            _daily("5169", 0.60, 10_000_000),  # PN17
            _daily("0166", 0.40, 50_000_000),  # liquid but below RM0.50
            _daily("5250", 2.0, 10_000),  # illiquid
            _daily("5176", 1.8, 10_000_000),  # REIT
        ]
    )
    u = build_universe(listing, load_statuses(), daily, date(2026, 12, 8), load_universe_config())
    r = u.set_index("bursa_code")["reason"]
    assert r["1155"] == ""
    assert r["5169"] == "status"
    assert r["0166"] == "price"
    assert r["5250"] == "liquidity"
    assert r["5176"] == "instrument_type"
    assert r["1023"] == "no_data"
    assert u["eligible"].sum() == 1


def test_universe_ignores_same_day_data() -> None:
    listing = latest_listing("MAIN").df
    d = _daily("1155", 10.0, 5_000_000)
    d.loc[d.index[-1], "volume"] = 0  # last row is "today"
    as_of = d["ts"].iloc[-1].date()
    u = build_universe(listing, load_statuses(), d, as_of, load_universe_config())
    assert u.set_index("bursa_code").loc["1155", "adv_rm"] == pytest.approx(50_000_000)


def test_shariah_only_blocks_until_list_loaded() -> None:
    cfg = load_universe_config().model_copy(update={"shariah_only": True})
    u = build_universe(
        latest_listing("MAIN").df,
        load_statuses(),
        _daily("1155", 10.0, 5_000_000),
        date(2026, 12, 8),
        cfg,
    )
    assert not u["eligible"].any()
