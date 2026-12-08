from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from typing import Any

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sqlalchemy.engine import Engine

from bursaedge.api.main import app, data_health, get_engine
from bursaedge.data import quality, storage
from bursaedge.data.pit import PointInTimeBars, adjust_prices, adjustment_factors
from bursaedge.data.provider import DataProvider, LicensedFeedProvider
from bursaedge.data.recorder import record_once, should_run
from bursaedge.data.schema import empty_bars, validate_bars
from bursaedge.data.yahoo import YahooProvider, bursa_to_yahoo
from bursaedge.market.calendar import KL
from tests.conftest import yahoo_like_frame


def provider_with(frame: pd.DataFrame) -> YahooProvider:
    def dl(**kwargs: Any) -> pd.DataFrame:
        return frame

    return YahooProvider(downloader=dl)


def bars() -> pd.DataFrame:
    p = provider_with(yahoo_like_frame())
    return p.bars(
        ["1155"], datetime(2026, 12, 8, tzinfo=KL), datetime(2026, 12, 9, tzinfo=KL), "5m"
    )


# ---------- provider ----------


def test_symbol_mapping() -> None:
    assert bursa_to_yahoo("1155") == "1155.KL"
    assert bursa_to_yahoo("1155.KL") == "1155.KL"


def test_yahoo_normalise_schema_and_available_ts() -> None:
    df = bars()
    assert len(df) == 69  # 42 morning + 27 afternoon 5m bars
    assert (df["symbol"] == "1155").all()
    assert str(df["ts"].dt.tz) == "Asia/Kuala_Lumpur"
    # available = bar end (5m) + assumed 15m Yahoo delay
    assert (df["available_ts"] - df["ts"] == pd.Timedelta(minutes=20)).all()


def test_yahoo_empty_and_bad_interval() -> None:
    p = provider_with(pd.DataFrame())
    assert p.bars(
        ["1155"], datetime(2026, 12, 8, tzinfo=KL), datetime(2026, 12, 9, tzinfo=KL), "5m"
    ).empty
    with pytest.raises(ValueError):
        p.bars(["1155"], datetime(2026, 12, 8, tzinfo=KL), datetime(2026, 12, 9, tzinfo=KL), "7m")


def test_yahoo_single_level_columns() -> None:
    flat = yahoo_like_frame().droplevel(0, axis=1)
    df = provider_with(flat).normalise(flat, ["1155.KL"], "5m")
    assert len(df) == 69


def test_corporate_actions_conservative_announcement() -> None:
    acts = pd.DataFrame(
        {"Dividends": [0.0, 0.25], "Stock Splits": [2.0, 0.0]},
        index=pd.to_datetime(["2026-06-01", "2026-09-01"]).tz_localize(KL),
    )
    p = YahooProvider(actions_fetcher=lambda s: acts)
    out = p.corporate_actions("1155")
    assert list(out["type"]) == ["split", "dividend"]
    assert (out["announced_ts"].dt.date == out["ex_date"]).all()


def test_protocol_and_licensed_stub() -> None:
    assert isinstance(YahooProvider(), DataProvider)
    stub = LicensedFeedProvider()
    assert isinstance(stub, DataProvider)
    for call in (
        lambda: stub.bars([], datetime.now(UTC), datetime.now(UTC), "5m"),
        lambda: stub.corporate_actions("1155"),
        lambda: stub.quotes([]),
        lambda: stub.book("1155"),
    ):
        with pytest.raises(NotImplementedError, match="licensed"):
            call()


# ---------- schema / lookahead guards ----------


def test_validate_rejects_lookahead_and_naive() -> None:
    df = bars()
    bad = df.copy()
    bad.loc[0, "available_ts"] = bad.loc[0, "ts"]
    with pytest.raises(ValueError, match="lookahead"):
        validate_bars(bad)
    naive = df.copy()
    naive["ts"] = naive["ts"].dt.tz_localize(None)
    with pytest.raises(ValueError, match="timezone"):
        validate_bars(naive)
    with pytest.raises(ValueError, match="missing"):
        validate_bars(df.drop(columns=["available_ts"]))
    unk = df.copy()
    unk["interval"] = "7m"
    with pytest.raises(ValueError, match="interval"):
        validate_bars(unk)
    validate_bars(empty_bars())


# ---------- point-in-time ----------


def test_as_of_returns_only_available_rows() -> None:
    pit = PointInTimeBars(bars())
    t = datetime(2026, 12, 8, 10, 0, tzinfo=KL)
    got = pit.as_of(t, "1155")
    assert (got["available_ts"] <= t).all()
    # 10:00 minus 15m delay minus 5m bar => last usable bar started 09:40
    assert got["ts"].max() == pd.Timestamp("2026-12-08 09:40", tz=KL)
    with pytest.raises(ValueError):
        pit.as_of(datetime(2026, 12, 8, 10, 0))  # noqa: DTZ001


def test_future_data_canary() -> None:
    """Poisoning every bar not yet available must not change anything returned as_of t."""
    df = bars()
    t = pd.Timestamp("2026-12-08 11:00", tz=KL)
    poisoned = df.copy()
    future = poisoned["available_ts"] > t
    poisoned.loc[future, ["open", "high", "low", "close"]] = 1e9
    a = PointInTimeBars(df).as_of(t)
    b = PointInTimeBars(poisoned).as_of(t)
    pd.testing.assert_frame_equal(a.reset_index(drop=True), b.reset_index(drop=True))


def test_shift_truncation_equivalence() -> None:
    """Data truncated at t gives the same view as full data queried at t."""
    df = bars()
    t = pd.Timestamp("2026-12-08 15:00", tz=KL)
    truncated = df[df["available_ts"] <= t]
    pd.testing.assert_frame_equal(
        PointInTimeBars(truncated).as_of(t).reset_index(drop=True),
        PointInTimeBars(df).as_of(t).reset_index(drop=True),
    )


def test_corporate_action_as_of() -> None:
    df = bars()
    actions = pd.DataFrame(
        {
            "symbol": ["1155"],
            "ex_date": [date(2026, 12, 9)],
            "type": ["split"],
            "value": [2.0],
            "announced_ts": [pd.Timestamp("2026-12-09 08:30", tz=KL)],
        }
    )
    before = pd.Timestamp("2026-12-08 16:00", tz=KL)
    after = pd.Timestamp("2026-12-09 09:00", tz=KL)
    assert adjustment_factors(actions, before).empty
    pd.testing.assert_frame_equal(adjust_prices(df, actions, before), df)
    adj = adjust_prices(df, actions, after)
    assert adj["close"].iloc[0] == pytest.approx(df["close"].iloc[0] / 2)
    assert adj["volume"].iloc[0] == pytest.approx(df["volume"].iloc[0] * 2)


# ---------- quality ----------


def test_clean_data_has_no_issues() -> None:
    assert quality.run_all(bars(), "5m") == []
    assert quality.run_all(empty_bars(), "5m") == []


def test_detects_gap_offsession_invariant_outlier_stale() -> None:
    df = bars()
    gappy = df.drop(index=range(10, 20)).reset_index(drop=True)
    checks = {i.check for i in quality.run_all(gappy, "5m")}
    assert "gap" in checks

    bad = df.copy()
    bad.loc[3, "high"] = bad.loc[3, "low"] - 1
    bad.loc[5, "close"] = bad.loc[5, "close"] * 3
    bad.loc[5, "high"] = bad.loc[5, "close"]
    lunch = bad.iloc[[0]].copy()
    lunch["ts"] = pd.Timestamp("2026-12-08 13:00", tz=KL)
    lunch["available_ts"] = lunch["ts"] + pd.Timedelta(minutes=20)
    bad = pd.concat([bad, lunch], ignore_index=True)
    checks = {i.check for i in quality.run_all(bad, "5m")}
    assert {"invariant", "outlier", "off_session"} <= checks

    stale = df.copy()
    stale.loc[20:40, ["open", "high", "low", "close"]] = 9.5
    stale.loc[20:40, "volume"] = 0
    assert any(i.check == "stale" for i in quality.check_stale(stale))


def test_expected_bars_on_holiday_is_empty() -> None:
    assert len(quality.expected_bar_starts(pd.Timestamp("2026-12-25"), "5m")) == 0
    assert len(quality.expected_bar_starts(pd.Timestamp("2026-12-08"), "5m")) == 69


# ---------- storage, recorder, data health ----------


def test_storage_dedup_and_heartbeat(engine: Engine) -> None:
    df = bars()
    assert storage.write_bars(engine, df) == 69
    assert storage.write_bars(engine, df) == 0
    assert storage.write_bars(engine, empty_bars()) == 0
    assert storage.last_heartbeat(engine) is None
    storage.write_heartbeat(engine, "yahoo", True, 69)
    hb = storage.last_heartbeat(engine)
    assert hb is not None and hb["ok"]


class Boom:
    name = "boom"
    has_quotes = False
    has_book = False

    def bars(self, *a: Any) -> pd.DataFrame:
        raise ConnectionError("yahoo down")

    def corporate_actions(self, symbol: str) -> pd.DataFrame:
        raise NotImplementedError


def test_recorder_writes_and_survives_failure(engine: Engine) -> None:
    now = datetime(2026, 12, 8, 16, 50, tzinfo=KL)
    assert record_once(engine, provider_with(yahoo_like_frame()), ["1155"], "5m", now) == 69
    assert record_once(engine, Boom(), ["1155"], "5m", now) == 0
    hb = storage.last_heartbeat(engine)
    assert hb is not None and not hb["ok"] and "yahoo down" in str(hb["message"])


def test_should_run_window() -> None:
    assert should_run(datetime(2026, 12, 8, 9, 30, tzinfo=KL))
    assert not should_run(datetime(2026, 12, 8, 13, 0, tzinfo=KL))
    assert not should_run(datetime(2026, 12, 25, 10, 0, tzinfo=KL))


def test_data_health_states(engine: Engine) -> None:
    now = datetime(2026, 12, 8, 3, 0, tzinfo=UTC)
    d = data_health(engine, now)
    assert d["recorder"]["status"] == "never_run"
    assert d["overall"] == "amber"  # unverified config items
    storage.write_heartbeat(engine, "yahoo", False, 0, "fail")
    assert data_health(engine)["overall"] == "red"
    storage.write_heartbeat(engine, "yahoo", True, 5)
    assert (
        data_health(engine, datetime.now(UTC) + timedelta(hours=1))["recorder"]["status"]
        == "silent"
    )


def test_data_health_endpoints(engine: Engine) -> None:
    storage.write_issues(engine, quality.run_all(bars().drop(index=range(10, 20)), "5m"))
    app.dependency_overrides[get_engine] = lambda: engine
    try:
        c = TestClient(app)
        j = c.get("/api/data-health").json()
        assert j["issues"][0]["check"] == "gap"
        page = c.get("/data-health")
        assert page.status_code == 200
        assert "Not financial advice" in page.text
        assert "clearing_fee" in page.text
    finally:
        app.dependency_overrides.clear()


# ---------- fixes from first live run (8 Dec 2026) ----------


def test_closing_auction_bars_are_info_not_warnings() -> None:
    df = bars()
    tal = df.iloc[[0]].copy()
    tal["ts"] = pd.Timestamp("2026-12-08 16:50", tz=KL)
    tal["available_ts"] = tal["ts"] + pd.Timedelta(minutes=20)
    issues = quality.check_session_alignment(pd.concat([df, tal], ignore_index=True))
    assert [(i.check, i.severity) for i in issues] == [("auction_phase", "info")]


def test_gap_check_clipped_to_window_and_now() -> None:
    df = bars()
    late_start = df[df["ts"] >= pd.Timestamp("2026-12-08 10:50", tz=KL)]
    assert quality.check_gaps(late_start, "5m") == []  # request began mid-morning
    in_progress = df[df["ts"] <= pd.Timestamp("2026-12-08 10:35", tz=KL)]
    assert quality.check_gaps(in_progress, "5m") == []  # session still running
    holey = df.drop(index=[5]).reset_index(drop=True)
    assert len(quality.check_gaps(holey, "5m")) == 1  # a real hole is still caught


def test_yahoo_drops_placeholder_last_bar() -> None:
    frame = yahoo_like_frame()
    sym = "1155.KL"
    last = frame.index[-1]
    for col in ("Open", "High", "Low", "Close", "Adj Close"):
        frame.loc[last, (sym, col)] = 9.5
    frame.loc[last, (sym, "Volume")] = 0.0
    df = provider_with(frame).normalise(frame, [sym], "5m")
    assert len(df) == 68


def test_record_once_batches_and_empty(engine: Engine) -> None:
    calls: list[list[str]] = []

    class Spy(YahooProvider):
        def bars(self, symbols, start, end, interval):  # type: ignore[no-untyped-def]
            calls.append(symbols)
            return empty_bars()

    now = datetime(2026, 12, 8, 10, 0, tzinfo=KL)
    assert record_once(engine, Spy(), [str(i) for i in range(120)], "5m", now, batch=50) == 0
    assert [len(c) for c in calls] == [50, 50, 20]
    hb = storage.last_heartbeat(engine)
    assert hb is not None and hb["ok"] and hb["message"] == "no bars returned"


def test_select_universe_uses_daily_bars() -> None:
    from bursaedge.data.recorder import select_universe

    def daily_frame(**kwargs: Any) -> pd.DataFrame:
        tickers = kwargs["tickers"]
        idx = pd.bdate_range("2026-11-02", "2026-12-07")
        cols = pd.MultiIndex.from_product(
            [tickers, ["Open", "High", "Low", "Close", "Adj Close", "Volume"]]
        )
        data = []
        for _ in idx:
            row = []
            for t in tickers:
                liquid = t in ("1155.KL", "5169.KL")
                row += [10.0, 10.1, 9.9, 10.0, 10.0, 5e6 if liquid else 1e3]
            data.append(row)
        return pd.DataFrame(data, index=idx, columns=cols)

    u = select_universe(
        YahooProvider(downloader=daily_frame), datetime(2026, 12, 8, 8, 30, tzinfo=KL)
    )
    eligible = set(u.loc[u["eligible"], "bursa_code"])
    assert eligible == {"1155"}  # 5169 is liquid but PN17


def test_no_trade_intervals_are_info_when_market_has_bars() -> None:
    a = bars()
    b = a.copy()
    b["symbol"] = "1023"
    c = a.copy()
    c["symbol"] = "5347"
    thin = b.drop(index=range(10, 30))  # 1023 did not trade for 20 bars; others did
    issues = quality.check_gaps(pd.concat([a, thin, c], ignore_index=True), "5m")
    assert [(i.symbol, i.check, i.severity) for i in issues] == [("1023", "no_trade", "info")]
    outage = pd.concat([x.drop(index=range(10, 30)) for x in (a, b, c)], ignore_index=True)
    checks = {(i.check, i.severity) for i in quality.check_gaps(outage, "5m")}
    assert checks == {("gap", "error")}


def test_newest_bar_not_yet_published_is_not_a_gap() -> None:
    a = bars()
    syms = []
    for code in ("1155", "1023", "5347", "6888"):
        x = a.copy()
        x["symbol"] = code
        syms.append(x)
    # only one of four symbols has the latest bar so far
    syms = [syms[0]] + [x.iloc[:-1] for x in syms[1:]]
    issues = quality.check_gaps(pd.concat(syms, ignore_index=True), "5m")
    assert [i for i in issues if i.check == "gap"] == []


def test_rechecks_supersede_old_issues(engine: Engine) -> None:
    now = datetime(2026, 12, 8, 11, 0, tzinfo=KL)
    holey = bars().drop(index=range(10, 20)).reset_index(drop=True)
    record_once(engine, provider_with(yahoo_like_frame()), ["1155"], "5m", now)
    storage.write_issues(engine, quality.run_all(holey, "5m"))
    assert any(i["check"] == "gap" for i in storage.recent_issues(engine))
    record_once(engine, provider_with(yahoo_like_frame()), ["1155"], "5m", now)
    assert not any(i["check"] == "gap" for i in storage.recent_issues(engine))
