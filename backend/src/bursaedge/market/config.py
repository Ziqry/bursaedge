"""Load and validate the Bursa rule and cost configuration."""

from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import date, time
from decimal import Decimal
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

STALE_AFTER_DAYS = 90


def config_dir() -> Path:
    """Repository ``config/`` directory, overridable with BURSAEDGE_CONFIG_DIR."""
    env = os.environ.get("BURSAEDGE_CONFIG_DIR")
    if env:
        return Path(env)
    here = Path(__file__).resolve()
    for parent in here.parents:
        candidate = parent / "config" / "bursa"
        if candidate.is_dir():
            return parent / "config"
    raise FileNotFoundError("config/ directory not found; set BURSAEDGE_CONFIG_DIR")


class _Model(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Sourced(_Model):
    source_url: str
    retrieved_on: date
    verified: bool
    secondary_source_url: str | None = None


class Phase(_Model):
    name: str
    start: time
    end: time
    kind: Literal["auction_call", "continuous", "closed", "trading_at_last"]


class SessionsConfig(Sourced):
    timezone: str
    trading_weekdays: list[int]
    phases: list[Phase]
    notes: str = ""
    policy_flat_by: time


class TickBand(_Model):
    from_: Decimal = Field(alias="from")
    tick: Decimal


class TicksConfig(Sourced):
    board_lot: int
    securities: list[TickBand]
    equity_etf: list[TickBand]


class ClearingFee(Sourced):
    rate: Decimal
    max_per_contract: Decimal
    min_per_contract: Decimal


class StampDuty(Sourced):
    per_thousand: Decimal
    max_per_contract: Decimal
    remission_expires_on: date


class BrokerageProfile(Sourced):
    description: str
    rate: Decimal
    min_fee: Decimal


class SstOnBrokerage(Sourced):
    rate: Decimal


class CostsConfig(_Model):
    clearing_fee: ClearingFee
    stamp_duty: StampDuty
    brokerage_profiles: dict[str, BrokerageProfile]
    default_brokerage_profile: str
    sst_on_brokerage: SstOnBrokerage


class StaticLimits(_Model):
    below_one_ringgit_abs: Decimal
    from_one_ringgit_pct: Decimal


class LimitsConfig(Sourced):
    static: StaticLimits


class Holiday(_Model):
    date: date
    name: str
    tentative: bool = False


class HolidaysConfig(Sourced):
    sunday_rule: Literal["next_weekday"]
    holidays: dict[int, list[Holiday]]


@dataclass(frozen=True)
class BursaConfig:
    sessions: SessionsConfig
    ticks: TicksConfig
    costs: CostsConfig
    limits: LimitsConfig
    holidays: HolidaysConfig

    def sourced_items(self) -> dict[str, Sourced]:
        """Every config item that carries a source, for the Data health page."""
        items: dict[str, Sourced] = {
            "sessions": self.sessions,
            "ticks": self.ticks,
            "limits": self.limits,
            "holidays": self.holidays,
            "clearing_fee": self.costs.clearing_fee,
            "stamp_duty": self.costs.stamp_duty,
            "sst_on_brokerage": self.costs.sst_on_brokerage,
        }
        for name, prof in self.costs.brokerage_profiles.items():
            items[f"brokerage:{name}"] = prof
        return items

    def freshness_report(self, today: date) -> list[dict[str, Any]]:
        report = []
        for name, item in self.sourced_items().items():
            age = (today - item.retrieved_on).days
            status = "ok"
            if not item.verified:
                status = "unverified"
            elif age > STALE_AFTER_DAYS:
                status = "stale"
            report.append(
                {
                    "item": name,
                    "status": status,
                    "verified": item.verified,
                    "age_days": age,
                    "retrieved_on": item.retrieved_on.isoformat(),
                    "source_url": item.source_url,
                }
            )
        return report


def _load(path: Path) -> Any:
    with path.open(encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def load_bursa_config(base: Path | None = None) -> BursaConfig:
    root = (base or config_dir()) / "bursa"
    return BursaConfig(
        sessions=SessionsConfig.model_validate(_load(root / "sessions.yaml")),
        ticks=TicksConfig.model_validate(_load(root / "ticks.yaml")),
        costs=CostsConfig.model_validate(_load(root / "costs.yaml")),
        limits=LimitsConfig.model_validate(_load(root / "limits.yaml")),
        holidays=HolidaysConfig.model_validate(_load(root / "holidays.yaml")),
    )


@lru_cache(maxsize=1)
def bursa_config() -> BursaConfig:
    return load_bursa_config()
