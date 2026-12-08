from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError
from sqlalchemy.engine import Engine

from bursaedge.api.main import app, data_health, get_engine
from bursaedge.data import maybank
from bursaedge.market.calendar import KL

# Values taken from the structure of the saved Live Quotes page (8 Dec 2026), market data only.
ROW_99SMART = {
    "stock_code": "5326",
    "stock_name": "99SMART⌃*",
    "prv_close": "3.330",
    "buy": "3.280",
    "bq": "53",
    "sell": "3.290",
    "sq": "469",
    "ldp": "3.280",
    "lv": "1",
    "volt": "59008",
    "vwap": "3.2820",
    "to": "3.320",
    "stat": "Active",
    "idss_ind": "Yes",
    "ftm": "Real Time",
}
ROW_SUNMED = {
    "stock_code": "5555",
    "stock_name": "SUNMED°*",
    "buy": "1.980",
    "sell": "1.990",
    "ldp": "1.980",
    "volt": "68,945",
    "to": "-",
    "stat": "Active",
}


def snap(ts: datetime, *rows: dict[str, str]) -> maybank.QuoteSnapshot:
    return maybank.QuoteSnapshot(captured_ts=ts, rows=[maybank.QuoteRow(**r) for r in rows])


def test_parse_lots_to_shares_and_flags() -> None:
    rows = maybank.snapshot_rows(
        snap(datetime(2026, 12, 8, 10, 30, tzinfo=KL), ROW_99SMART, ROW_SUNMED)
    )
    a, b = rows
    assert a["bid"] == 3.28 and a["ask"] == 3.29
    assert a["bid_qty"] == 5_300 and a["ask_qty"] == 46_900
    assert a["volume"] == 5_900_800
    assert a["theoretical"] == 3.32
    assert a["idss"] is True and a["mode"] == "Real Time"
    assert b["volume"] == 6_894_500  # thousands separator handled
    assert b["theoretical"] is None  # "-" means no auction price
    assert b["shariah"] is True  # ° marker in name
    assert b["idss"] is None


def test_validation_rejects_bad_payloads() -> None:
    with pytest.raises(ValidationError):
        maybank.QuoteSnapshot(captured_ts=datetime(2026, 12, 8, 10, 30), rows=[])  # noqa: DTZ001
    with pytest.raises(ValidationError):
        maybank.QuoteRow(stock_code="1155; DROP TABLE")
    assert maybank._num("abc") is None


def test_store_read_and_bars(engine: Engine) -> None:
    t0 = datetime(2026, 12, 8, 10, 30, tzinfo=KL)
    r1 = dict(ROW_99SMART)
    r2 = dict(ROW_99SMART, ldp="3.300", volt="59108")
    r3 = dict(ROW_99SMART, ldp="3.270", volt="59208")
    for i, r in enumerate((r1, r2, r3)):
        assert maybank.write_snapshot(engine, snap(t0 + timedelta(seconds=60 * i), r)) == 1
    prov = maybank.MaybankScreenProvider(engine)
    bars = prov.bars(["5326"], t0 - timedelta(hours=1), t0 + timedelta(hours=1), "5m")
    assert len(bars) == 1
    b = bars.iloc[0]
    assert (b["open"], b["high"], b["low"], b["close"]) == (3.28, 3.30, 3.27, 3.27)
    assert b["volume"] == 20_000  # two deltas of 100 lots
    assert b["available_ts"] - b["ts"] == pd.Timedelta(minutes=5)  # real time: no extra delay
    q = prov.quotes(["5326"], t0 - timedelta(hours=1), t0 + timedelta(hours=1))
    assert len(q) == 3
    assert prov.bars(["9999"], t0, t0, "5m").empty
    with pytest.raises(NotImplementedError):
        prov.corporate_actions("5326")
    assert maybank.quotes_to_bars(pd.DataFrame()).empty


def test_endpoint_and_feed_status(engine: Engine) -> None:
    app.dependency_overrides[get_engine] = lambda: engine
    try:
        c = TestClient(app)
        assert data_health(engine)["maybank_feed"]["status"] == "not_connected"
        payload = {"captured_ts": datetime.now(UTC).isoformat(), "rows": [ROW_99SMART, ROW_SUNMED]}
        r = c.post("/api/maybank/quotes", json=payload)
        assert r.status_code == 200 and r.json() == {"stored": 2}
        assert data_health(engine)["maybank_feed"]["status"] == "ok"
        later = datetime.now(UTC) + timedelta(minutes=10)
        assert data_health(engine, later)["maybank_feed"]["status"] == "silent"
        assert c.post("/api/maybank/quotes", json={"rows": []}).status_code == 422
    finally:
        app.dependency_overrides.clear()


def test_endpoint_refuses_non_local(engine: Engine) -> None:
    app.dependency_overrides[get_engine] = lambda: engine
    try:
        c = TestClient(app, client=("192.168.1.50", 5000))
        payload = {"captured_ts": datetime.now(UTC).isoformat(), "rows": [ROW_99SMART]}
        assert c.post("/api/maybank/quotes", json=payload).status_code == 403
    finally:
        app.dependency_overrides.clear()
