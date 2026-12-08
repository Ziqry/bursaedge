"""Risk settings from config/risk.yaml, validated. The 2% per-trade hard cap is enforced in code."""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from bursaedge.market.config import config_dir

HARD_CAP = Decimal("0.02")  # never configurable upward


class RiskConfig(BaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True)

    capital_rm: Decimal = Field(gt=0)
    risk_per_trade_pct: Decimal = Field(gt=0)
    risk_per_trade_hard_cap_pct: Decimal = HARD_CAP
    daily_loss_limit_pct: Decimal = Field(gt=0, le=Decimal("0.10"))
    max_concurrent_positions: int = Field(ge=1, le=20)
    max_exposure_per_stock_pct: Decimal = Field(gt=0, le=1)
    max_exposure_per_sector_pct: Decimal = Field(gt=0, le=1)
    max_consecutive_losses: int = Field(ge=1)
    ev_margin_rm: Decimal = Field(ge=0)
    kill_switch: bool = False
    brokerage_profile: str | None = None
    # entries must leave at least this many minutes before the flat-by time
    min_minutes_before_flat: int = Field(default=20, ge=0)

    @field_validator("risk_per_trade_hard_cap_pct")
    @classmethod
    def _cap_not_raised(cls, v: Decimal) -> Decimal:
        if v > HARD_CAP:
            raise ValueError(f"hard cap cannot exceed {HARD_CAP}")
        return v

    @model_validator(mode="after")
    def _risk_within_cap(self) -> RiskConfig:
        if self.risk_per_trade_pct > self.risk_per_trade_hard_cap_pct:
            raise ValueError("risk_per_trade_pct exceeds the hard cap")
        return self

    @property
    def risk_budget_rm(self) -> Decimal:
        return self.capital_rm * self.risk_per_trade_pct

    @property
    def daily_loss_limit_rm(self) -> Decimal:
        return self.capital_rm * self.daily_loss_limit_pct


def load_risk_config(path: Path | None = None) -> RiskConfig:
    p = path or config_dir() / "risk.yaml"
    with p.open(encoding="utf-8") as f:
        return RiskConfig.model_validate(yaml.safe_load(f))
