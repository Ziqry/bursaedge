"""Trading calendar and session phases in Asia/Kuala_Lumpur."""

from __future__ import annotations

from datetime import date, datetime, time, timedelta
from functools import lru_cache
from zoneinfo import ZoneInfo

from bursaedge.market.config import HolidaysConfig, Phase, SessionsConfig, bursa_config

KL = ZoneInfo("Asia/Kuala_Lumpur")


def observed_holidays(cfg: HolidaysConfig | None = None) -> dict[date, str]:
    """Published holidays plus derived observed days (Sunday -> next free weekday)."""
    c = cfg or bursa_config().holidays
    published = {h.date: h.name for year in c.holidays.values() for h in year}
    observed = dict(published)
    for d, name in sorted(published.items()):
        if d.weekday() == 6:  # Sunday
            nxt = d + timedelta(days=1)
            while nxt.weekday() >= 5 or nxt in observed:
                nxt += timedelta(days=1)
            observed[nxt] = f"{name} (observed, derived)"
    return observed


@lru_cache(maxsize=1)
def _default_holidays() -> dict[date, str]:
    return observed_holidays()


def covered_years(cfg: HolidaysConfig | None = None) -> set[int]:
    return set((cfg or bursa_config().holidays).holidays.keys())


def is_trading_day(d: date, *, holidays: dict[date, str] | None = None) -> bool:
    if d.year not in covered_years():
        raise LookupError(f"No Bursa holiday calendar loaded for {d.year}")
    if d.weekday() not in bursa_config().sessions.trading_weekdays:
        return False
    return d not in (holidays if holidays is not None else _default_holidays())


def next_trading_day(d: date) -> date:
    nxt = d + timedelta(days=1)
    while not is_trading_day(nxt):
        nxt += timedelta(days=1)
    return nxt


def _to_kl(ts: datetime) -> datetime:
    if ts.tzinfo is None:
        raise ValueError("timestamps must be timezone-aware")
    return ts.astimezone(KL)


def phase_at(ts: datetime, cfg: SessionsConfig | None = None) -> Phase | None:
    """Trading phase at ``ts``, or None when the market is closed (non-trading day or off-hours)."""
    local = _to_kl(ts)
    if not is_trading_day(local.date()):
        return None
    t = local.time()
    for ph in (cfg or bursa_config().sessions).phases:
        if ph.start <= t < ph.end:
            return None if ph.kind == "closed" else ph
    return None


def is_continuous(ts: datetime) -> bool:
    ph = phase_at(ts)
    return ph is not None and ph.kind == "continuous"


def flat_by(d: date, cfg: SessionsConfig | None = None) -> datetime:
    """BursaEdge policy time by which every position must be closed on trading day ``d``."""
    t: time = (cfg or bursa_config().sessions).policy_flat_by
    return datetime.combine(d, t, tzinfo=KL)
