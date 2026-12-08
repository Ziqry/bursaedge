"""Instrument master snapshots, status lists and the tradeable-universe filter."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Any

import pandas as pd
import yaml
from pydantic import BaseModel, ConfigDict

from bursaedge.market.config import config_dir


class UniverseConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    min_avg_daily_value_rm: Decimal
    adv_lookback_days: int
    min_price_rm: Decimal
    boards: list[str]
    exclude_statuses: list[str]
    instrument_types: list[str]
    shariah_only: bool


def load_universe_config(base: Path | None = None) -> UniverseConfig:
    with ((base or config_dir()) / "universe.yaml").open(encoding="utf-8") as fh:
        return UniverseConfig.model_validate(yaml.safe_load(fh))


def classify(name: str) -> str:
    n = name.upper()
    if "STAPLED" in n:
        return "STAPLED"
    if "REIT" in n or "REAL ESTATE INVESTMENT TRUST" in n:
        return "REIT"
    if n.endswith(" TRUST"):
        return "TRUST"
    return "ORDINARY_SHARE"


@dataclass(frozen=True)
class Snapshot:
    df: pd.DataFrame
    source_url: str
    retrieved_on: date


def _header(lines: list[str]) -> dict[str, str]:
    meta = {}
    for ln in lines:
        if ln.startswith("#") and ":" in ln:
            k, v = ln[1:].split(":", 1)
            meta[k.strip()] = v.strip()
    return meta


def load_listing(path: Path, board: str) -> Snapshot:
    """Read a ``code|name`` snapshot of Bursa's listing directory."""
    lines = path.read_text(encoding="utf-8").splitlines()
    meta = _header(lines)
    rows = [ln.split("|", 1) for ln in lines if ln and not ln.startswith("#")]
    df = pd.DataFrame(rows, columns=["bursa_code", "name"])
    df["board"] = board
    df["instrument_type"] = df["name"].map(classify)
    df["yahoo_symbol"] = df["bursa_code"] + ".KL"
    if df["bursa_code"].duplicated().any():
        raise ValueError(f"duplicate codes in {path}")
    return Snapshot(df, meta["source_url"], date.fromisoformat(meta["retrieved_on"]))


def latest_listing(board: str = "MAIN", base: Path | None = None) -> Snapshot:
    folder = (base or config_dir()) / "lists"
    files = sorted(folder.glob(f"{board.lower()}_market_*.psv"))
    if not files:
        raise FileNotFoundError(f"no {board} listing snapshot in {folder}")
    return load_listing(files[-1], board)


def load_statuses(base: Path | None = None) -> pd.DataFrame:
    """All status rows (PN17/GN3 so far) with the date each list was published."""
    folder = (base or config_dir()) / "lists"
    frames = []
    for f in sorted(folder.glob("pn17_gn3_*.yaml")):
        doc: dict[str, Any] = yaml.safe_load(f.read_text(encoding="utf-8"))
        df = pd.DataFrame(doc["companies"])
        df["as_at"] = doc["as_at"]
        df["source_url"] = doc["source_url"]
        frames.append(df)
    if not frames:
        return pd.DataFrame(columns=["code", "name", "status", "trading", "as_at", "source_url"])
    out = pd.concat(frames, ignore_index=True)
    out["as_at"] = pd.to_datetime(out["as_at"]).dt.date
    return out


def statuses_as_of(statuses: pd.DataFrame, as_of: date) -> pd.DataFrame:
    """Rows from the most recent list published on or before ``as_of`` (point-in-time)."""
    known = statuses[statuses["as_at"] <= as_of]
    if known.empty:
        return known
    return pd.DataFrame(known[known["as_at"] == known["as_at"].max()])


def excluded_codes(statuses: pd.DataFrame, as_of: date, exclude: list[str]) -> set[str]:
    cur = statuses_as_of(statuses, as_of)
    codes: set[str] = set()
    for _, r in cur.iterrows():
        if r["code"] is None or pd.isna(r["code"]):
            continue
        if r["status"] in exclude or ("SUSPENDED" in exclude and r["trading"] == "Suspended"):
            codes.add(str(r["code"]))
    return codes


def liquidity_stats(daily: pd.DataFrame, as_of: date, lookback: int) -> pd.DataFrame:
    """Average daily value traded and last close per symbol from daily bars strictly before as_of.

    ``daily`` needs columns symbol, ts, close, volume (volume in shares).
    """
    d = daily[daily["ts"].dt.date < as_of].sort_values("ts")
    d = d.assign(value=d["close"] * d["volume"])
    g = d.groupby("symbol").tail(lookback).groupby("symbol")
    return pd.DataFrame({"adv_rm": g["value"].mean(), "last_close": g["close"].last()})


def build_universe(
    listing: pd.DataFrame,
    statuses: pd.DataFrame,
    daily: pd.DataFrame,
    as_of: date,
    cfg: UniverseConfig,
) -> pd.DataFrame:
    """Tradeable universe on ``as_of`` with a reason column for every exclusion."""
    u = listing.copy()
    u["reason"] = ""

    def flag(mask: pd.Series, why: str) -> None:
        sel = mask & (u["reason"] == "")
        u.loc[sel, "reason"] = why

    flag(~u["board"].isin(cfg.boards), "board")
    flag(~u["instrument_type"].isin(cfg.instrument_types), "instrument_type")
    flag(u["bursa_code"].isin(excluded_codes(statuses, as_of, cfg.exclude_statuses)), "status")
    stats = liquidity_stats(daily, as_of, cfg.adv_lookback_days)
    u = u.merge(stats, left_on="bursa_code", right_index=True, how="left")
    flag(u["adv_rm"].isna(), "no_data")
    flag(u["adv_rm"] < float(cfg.min_avg_daily_value_rm), "liquidity")
    flag(u["last_close"] < float(cfg.min_price_rm), "price")
    if cfg.shariah_only:
        flag(pd.Series(True, index=u.index), "shariah_list_not_loaded")
    u["eligible"] = u["reason"] == ""
    return u
