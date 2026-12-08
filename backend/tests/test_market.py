from datetime import date, datetime
from decimal import Decimal as D

import pytest
from hypothesis import given
from hypothesis import strategies as st

from bursaedge.market.calendar import (
    KL,
    flat_by,
    is_continuous,
    is_trading_day,
    next_trading_day,
    observed_holidays,
    phase_at,
)
from bursaedge.market.config import bursa_config
from bursaedge.market.costs import round_trip_cost, side_cost
from bursaedge.market.limits import static_limits
from bursaedge.market.ticks import (
    floor_to_lots,
    is_valid_price,
    round_to_tick,
    tick_size,
    ticks_between,
)

# ---------- ticks & lots ----------


@pytest.mark.parametrize(
    ("price", "tick"),
    [
        ("0.005", "0.005"),
        ("0.995", "0.005"),
        ("1.00", "0.01"),
        ("9.99", "0.01"),
        ("10.00", "0.02"),
        ("99.98", "0.02"),
        ("100.00", "0.10"),
    ],
)
def test_tick_table(price: str, tick: str) -> None:
    assert tick_size(D(price)) == D(tick)


def test_valid_prices() -> None:
    assert is_valid_price(D("0.345"))
    assert not is_valid_price(D("0.343"))
    assert not is_valid_price(D("1.005"))
    assert not is_valid_price(D("10.01"))
    assert is_valid_price(D("10.02"))
    assert not is_valid_price(D("0"))


def test_round_to_tick_crosses_band() -> None:
    assert round_to_tick(D("9.995"), "up") == D("10.00")
    assert round_to_tick(D("10.03"), "down") == D("10.02")
    assert round_to_tick(D("0.3449"), "down") == D("0.340")
    with pytest.raises(ValueError):
        round_to_tick(D("1"), "sideways")


def test_ticks_between_across_boundary() -> None:
    assert ticks_between(D("0.990"), D("1.01")) == 3  # 0.995, 1.00, 1.01
    assert ticks_between(D("1.01"), D("0.990")) == -3


@given(st.decimals(min_value=D("0.005"), max_value=D("500"), places=4))
def test_rounding_always_valid_and_directional(p: D) -> None:
    down, up = round_to_tick(p, "down"), round_to_tick(p, "up")
    assert down <= p <= up
    assert is_valid_price(up)
    if down > 0:
        assert is_valid_price(down)


@pytest.mark.parametrize(("shares", "lots"), [(0, 0), (-5, 0), (99, 0), (100, 100), (2399, 2300)])
def test_floor_to_lots_never_rounds_up(shares: int, lots: int) -> None:
    assert floor_to_lots(shares) == lots


# ---------- costs ----------


def test_side_cost_rm8000_maybank_cash() -> None:
    c = side_cost(D("8000"))
    assert (c.brokerage, c.sst, c.clearing, c.stamp) == (D("8.00"), D("0.64"), D("2.40"), D("8.00"))
    assert c.total == D("19.04")


def test_side_cost_minimum_fee_and_stamp_fraction() -> None:
    c = side_cost(D("1500.50"))
    assert c.brokerage == D("8.00")  # minimum applies
    assert c.stamp == D("2.00")  # RM1 per RM1,000 or part thereof
    assert c.clearing == D("0.45")


def test_side_cost_caps() -> None:
    c = side_cost(D("5000000"))
    assert c.clearing == D("1000.00")
    assert c.stamp == D("1000.00")


def test_nonmargin_profile_has_no_minimum() -> None:
    c = side_cost(D("1000"), profile="maybank_nonmargin")
    assert c.brokerage == D("4.20")


def test_zero_and_negative_value() -> None:
    assert side_cost(D(0)).total == D("0.00")
    with pytest.raises(ValueError):
        side_cost(D(-1))


def test_round_trip_includes_spread() -> None:
    rt = round_trip_cost(4000, D("2.00"), D("2.00"), spread_per_share=D("0.01"))
    assert rt.fees == D("38.08")
    assert rt.spread == D("40.00")
    assert rt.total == D("78.08")


def test_rm100_account_is_dominated_by_minimums() -> None:
    rt = round_trip_cost(100, D("0.995"), D("0.995"))
    # ~RM18 fees on a ~RM100 position: the honest reason RM100 can never trade.
    assert rt.fees > D("18")


@given(st.decimals(min_value=D("0.01"), max_value=D("10000000"), places=2))
def test_costs_monotonic_and_positive(v: D) -> None:
    a, b = side_cost(v), side_cost(v + D("1000"))
    assert a.total > 0
    assert b.total >= a.total


# ---------- calendar & sessions ----------


def test_holidays_and_sunday_rule() -> None:
    obs = observed_holidays()
    assert date(2026, 12, 25) in obs
    assert date(2026, 2, 2) in obs  # Thaipusam Sun 1 Feb -> Mon 2 Feb
    assert date(2026, 3, 23) in obs  # Raya Sun 22 Mar -> Mon 23 Mar
    assert date(2026, 6, 2) in obs  # Wesak Sun 31 May -> Mon 1 Jun is taken -> Tue 2 Jun
    assert date(2026, 11, 9) in obs  # Deepavali Sun 8 Nov -> Mon 9 Nov


def test_trading_days() -> None:
    assert is_trading_day(date(2026, 12, 8))
    assert not is_trading_day(date(2026, 12, 25))
    assert not is_trading_day(date(2026, 12, 26))  # Saturday
    assert next_trading_day(date(2026, 12, 24)) == date(2026, 12, 28)
    with pytest.raises(LookupError):
        is_trading_day(date(2030, 1, 2))


@pytest.mark.parametrize(
    ("hhmm", "phase"),
    [
        ("08:29", None),
        ("08:30", "pre_opening_1"),
        ("09:00", "continuous_1"),
        ("12:29", "continuous_1"),
        ("12:30", None),
        ("14:00", "pre_opening_2"),
        ("14:30", "continuous_2"),
        ("16:45", "pre_closing"),
        ("16:50", "trading_at_last"),
        ("17:00", None),
    ],
)
def test_phases(hhmm: str, phase: str | None) -> None:
    h, m = map(int, hhmm.split(":"))
    ph = phase_at(datetime(2026, 12, 8, h, m, tzinfo=KL))
    assert (ph.name if ph else None) == phase


def test_phase_requires_aware_ts_and_closed_on_holiday() -> None:
    with pytest.raises(ValueError):
        phase_at(datetime(2026, 12, 8, 10, 0))  # noqa: DTZ001
    assert phase_at(datetime(2026, 12, 25, 10, 0, tzinfo=KL)) is None
    assert is_continuous(datetime(2026, 12, 8, 10, 0, tzinfo=KL))
    assert flat_by(date(2026, 12, 8)).hour == 16


# ---------- limits ----------


def test_static_limits() -> None:
    assert static_limits(D("0.50")) == (D("0.200"), D("0.800"))
    assert static_limits(D("2.00")) == (D("1.40"), D("2.60"))
    lo, _ = static_limits(D("0.10"))
    assert lo == D("0.005")


# ---------- config provenance ----------


def test_every_config_item_has_source_and_unverified_flagged() -> None:
    report = bursa_config().freshness_report(date(2026, 12, 8))
    assert all(r["source_url"].startswith("https://") for r in report)
    status = {r["item"]: r["status"] for r in report}
    assert status["limits"] == "unverified"
    assert status["sst_on_brokerage"] == "unverified"
    assert status["clearing_fee"] == "ok"
    stale = bursa_config().freshness_report(date(2027, 6, 1))
    assert {r["item"]: r["status"] for r in stale}["clearing_fee"] == "stale"
