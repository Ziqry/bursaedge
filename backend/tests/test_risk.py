from __future__ import annotations

from datetime import date, datetime
from decimal import Decimal as D
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import ValidationError

from bursaedge.market.calendar import KL
from bursaedge.market.costs import round_trip_cost
from bursaedge.risk.config import RiskConfig, load_risk_config
from bursaedge.risk.engine import (
    Candidate,
    OpenPosition,
    RiskState,
    evaluate,
    expected_value,
    size_position,
)

DAY = date(2026, 12, 8)
NOON = datetime(2026, 12, 8, 10, 30, tzinfo=KL)


def cfg(**kw: object) -> RiskConfig:
    base: dict[str, object] = dict(
        capital_rm="50000",
        risk_per_trade_pct="0.005",
        daily_loss_limit_pct="0.02",
        max_concurrent_positions=2,
        max_exposure_per_stock_pct="1.00",
        max_exposure_per_sector_pct="1.00",
        max_consecutive_losses=3,
        ev_margin_rm="5.00",
    )
    base.update(kw)
    return RiskConfig.model_validate(base)


def good(**kw: object) -> Candidate:
    base: dict[str, object] = dict(
        symbol="1155", entry=D("10.00"), stop=D("9.80"), target=D("10.60"), p_win=D("0.45")
    )
    base.update(kw)
    return Candidate(**base)  # type: ignore[arg-type]


def state(c: RiskConfig, **kw: object) -> RiskState:
    s = RiskState(day=DAY, cash=c.capital_rm)
    for k, v in kw.items():
        setattr(s, k, v)
    return s


def failed(dec: object) -> set[str]:
    return {ch.name for ch in dec.checks if not ch.passed}  # type: ignore[attr-defined]


def test_good_trade_passes_with_full_plan() -> None:
    c = cfg()
    d = evaluate(good(), state(c), c, NOON)
    assert d.trade, d.reasons
    assert d.shares % 100 == 0 and d.shares > 0
    assert d.rm_at_risk <= c.risk_budget_rm
    assert d.ev_rm is not None and d.ev_rm > c.ev_margin_rm
    assert d.reasons == []


def test_repo_config_loads_and_is_rm8000() -> None:
    c = load_risk_config()
    assert c.capital_rm == D("8000.00")
    assert c.risk_budget_rm == D("40.00")
    assert c.daily_loss_limit_rm == D("160.00")


def test_hard_cap_cannot_be_raised(tmp_path: Path) -> None:
    with pytest.raises(ValidationError):
        cfg(risk_per_trade_hard_cap_pct="0.05")
    with pytest.raises(ValidationError):
        cfg(risk_per_trade_pct="0.03")
    p = tmp_path / "risk.yaml"
    p.write_text(
        "capital_rm: '1000'\nrisk_per_trade_pct: '0.025'\ndaily_loss_limit_pct: '0.02'\n"
        "max_concurrent_positions: 1\nmax_exposure_per_stock_pct: '1'\n"
        "max_exposure_per_sector_pct: '1'\nmax_consecutive_losses: 3\nev_margin_rm: '0'\n"
    )
    with pytest.raises(ValidationError):
        load_risk_config(p)


@pytest.mark.parametrize(
    ("change", "check"),
    [
        (dict(kill_switch=True), "kill_switch"),
    ],
)
def test_config_locks(change: dict[str, object], check: str) -> None:
    c = cfg(**change)
    assert check in failed(evaluate(good(), state(c), c, NOON))


def test_daily_loss_limit_locks() -> None:
    c = cfg()
    assert "daily_loss_limit" in failed(
        evaluate(good(), state(c, realized_pnl_today=D("-1000")), c, NOON)
    )
    assert evaluate(good(), state(c, realized_pnl_today=D("-999.99")), c, NOON).trade


def test_consecutive_losses_lock() -> None:
    c = cfg()
    assert "consecutive_losses" in failed(evaluate(good(), state(c, consecutive_losses=3), c, NOON))
    assert evaluate(good(), state(c, consecutive_losses=2), c, NOON).trade


def test_stale_state_day_rejected() -> None:
    c = cfg()
    s = state(c)
    s.day = date(2026, 12, 7)
    assert "day" in failed(evaluate(good(), s, c, NOON))


@pytest.mark.parametrize(
    "when",
    [
        datetime(2026, 12, 8, 8, 45, tzinfo=KL),  # pre-open
        datetime(2026, 12, 8, 13, 0, tzinfo=KL),  # lunch
        datetime(2026, 12, 8, 16, 30, tzinfo=KL),  # too close to flat-by
        datetime(2026, 12, 12, 10, 0, tzinfo=KL),  # Saturday
    ],
)
def test_session_rule(when: datetime) -> None:
    c = cfg()
    s = state(c)
    s.day = when.date()
    assert "session" in failed(evaluate(good(), s, c, when))


def test_invalid_ticks_and_geometry() -> None:
    c = cfg()
    assert "valid_ticks" in failed(evaluate(good(entry=D("10.01")), state(c), c, NOON))
    bad = evaluate(good(stop=D("10.20")), state(c), c, NOON)
    assert {"stop_below_entry_below_target", "size_at_least_one_lot"} <= failed(bad)
    assert bad.shares == 0 and bad.ev_rm is None


def test_position_limits() -> None:
    c = cfg()
    held = {"1155": OpenPosition("1155", 100, D("10"), D("9.8"))}
    assert "not_already_held" in failed(evaluate(good(), state(c, positions=held), c, NOON))
    two = {s: OpenPosition(s, 100, D("1"), D("0.9")) for s in ("5347", "1023")}
    assert "max_concurrent_positions" in failed(evaluate(good(), state(c, positions=two), c, NOON))


def test_sector_and_stock_exposure_caps() -> None:
    c = cfg(max_exposure_per_stock_pct="0.01")  # RM500 max per stock -> no lot of a RM10 stock
    assert "size_at_least_one_lot" in failed(evaluate(good(), state(c), c, NOON))
    c2 = cfg(max_exposure_per_sector_pct="0.30")
    held = {"5347": OpenPosition("5347", 1500, D("10"), D("9.8"), sector="BANK")}
    d = evaluate(good(sector="BANK"), state(c2, positions=held), c2, NOON)
    assert "size_at_least_one_lot" in failed(d)  # sector already at RM15,000 cap
    assert evaluate(good(sector="TECH"), state(c2, positions=held), c2, NOON).trade


def test_cash_limits_size() -> None:
    c = cfg()
    d = evaluate(good(), state(c, cash=D("950")), c, NOON)
    assert "size_at_least_one_lot" in failed(d)


def test_ev_gate() -> None:
    c = cfg()
    assert "ev_gate" in failed(evaluate(good(p_win=D("0.20")), state(c), c, NOON))
    unknown = evaluate(good(p_win=None), state(c), c, NOON)
    assert "ev_gate" in failed(unknown)
    assert any("no validated win probability" in r for r in unknown.reasons)


def test_rm8000_reality_fees_eat_the_edge() -> None:
    c = load_risk_config()
    d = evaluate(good(), RiskState(DAY, c.capital_rm), c, NOON)
    # RM40 budget fits exactly one lot (RM20 price risk + ~RM20 minimum fees), but a 3:1 setup
    # with a 45% hit rate still has negative EV after fees: refused by the EV gate.
    assert failed(d) == {"ev_gate"}
    assert d.ev_rm is not None and d.ev_rm < 0
    assert D("39") < d.rm_at_risk <= D("40")


def test_rm8000_needs_high_hit_rate() -> None:
    c = load_risk_config()
    d = evaluate(good(p_win=D("0.65")), RiskState(DAY, c.capital_rm), c, NOON)
    assert d.trade and d.shares == 100


def test_tiny_stop_wide_stock_refused_below_one_lot() -> None:
    c = load_risk_config()
    d = evaluate(good(stop=D("9.70"), target=D("11.00")), RiskState(DAY, c.capital_rm), c, NOON)
    assert "size_at_least_one_lot" in failed(d)


def test_expected_value_matches_hand_calc() -> None:
    cand = good()
    ev, gain, loss = expected_value(cand, 1000)
    wf = round_trip_cost(1000, D("10.00"), D("10.60")).fees
    lf = round_trip_cost(1000, D("10.00"), D("9.80")).fees
    assert gain == D("600") - wf
    assert loss == D("200") + lf
    assert ev == D("0.45") * gain - D("0.55") * loss


def test_state_entry_exit_accounting() -> None:
    s = RiskState(DAY, D("10000"))
    s.record_entry(OpenPosition("1155", 100, D("10"), D("9.8")), D("10"))
    assert s.cash == D("8990")
    assert s.open_risk() == D("20")
    s.record_exit("1155", D("-30"), entry_fees=D("10"))
    assert s.cash == D("9970")
    assert s.realized_pnl_today == D("-30")
    assert s.consecutive_losses == 1
    s.record_entry(OpenPosition("1155", 100, D("10"), D("9.8")), D("10"))
    s.record_exit("1155", D("5"), entry_fees=D("10"))
    assert s.consecutive_losses == 0


def test_size_position_edge_cases() -> None:
    assert size_position(D("10"), D("10"), D("100"), D("1e6"), D("1e6")) == 0
    assert size_position(D("0"), D("-1"), D("100"), D("1e6"), D("1e6")) == 0


@settings(max_examples=200, deadline=None)
@given(
    entry_sen=st.integers(min_value=50, max_value=2000),
    stop_ticks=st.integers(min_value=1, max_value=50),
    capital=st.sampled_from(["5000", "8000", "20000", "50000"]),
    cash_frac=st.floats(min_value=0.0, max_value=1.0),
)
def test_size_never_breaks_budget_or_cash(
    entry_sen: int, stop_ticks: int, capital: str, cash_frac: float
) -> None:
    entry = D(entry_sen) / 100
    stop = entry - D(stop_ticks) / 100
    if stop <= 0:
        return
    budget = D(capital) * D("0.005")
    cash = (D(capital) * D(str(round(cash_frac, 4)))).quantize(D("0.01"))
    n = size_position(entry, stop, budget, cash, D(capital))
    assert n % 100 == 0 and n >= 0
    if n:
        rt = round_trip_cost(n, entry, stop)
        assert n * (entry - stop) + rt.fees <= budget
        assert n * entry + rt.buy.total <= cash
        # one more lot would break a limit (it is the largest)
        rt2 = round_trip_cost(n + 100, entry, stop)
        assert (
            (n + 100) * (entry - stop) + rt2.fees > budget
            or (n + 100) * entry + rt2.buy.total > cash
            or (n + 100) * entry > D(capital)
        )
