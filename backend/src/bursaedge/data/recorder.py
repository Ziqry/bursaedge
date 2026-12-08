"""Live bar recorder: builds BursaEdge's own intraday history from day one.

Run on the PC during market hours:  uv run bursaedge-record --symbols 1155 1023 5347
"""

from __future__ import annotations

import argparse
import logging
import time
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
from sqlalchemy.engine import Engine

from bursaedge.data import quality, storage
from bursaedge.data.provider import DataProvider
from bursaedge.data.universe import (
    build_universe,
    latest_listing,
    load_statuses,
    load_universe_config,
)
from bursaedge.market.calendar import KL, is_trading_day, phase_at
from bursaedge.settings import Settings

log = logging.getLogger("bursaedge.recorder")


def record_once(
    engine: Engine,
    provider: DataProvider,
    symbols: list[str],
    interval: str = "5m",
    now: datetime | None = None,
    batch: int = 50,
) -> int:
    """Fetch today's bars so far, store new ones, run quality checks, write a heartbeat."""
    now = now or datetime.now(KL)
    start = now.replace(hour=0, minute=0, second=0, microsecond=0)
    try:
        frames = [
            provider.bars(symbols[i : i + batch], start, now + timedelta(minutes=1), interval)
            for i in range(0, len(symbols), batch)
        ]
        nonempty = [f for f in frames if not f.empty]
        if not nonempty:
            storage.write_heartbeat(engine, provider.name, True, 0, "no bars returned")
            return 0
        df = pd.concat(nonempty, ignore_index=True)
        n = storage.write_bars(engine, df)
        storage.write_issues(
            engine,
            quality.run_all(df, interval),
            replace_symbols=sorted(df["symbol"].unique()),
            replace_from=start,
            replace_to=now + timedelta(days=1),
        )
        storage.write_heartbeat(engine, provider.name, True, n)
        return n
    except Exception as exc:  # recorder must survive a bad fetch and report it
        log.exception("record_once failed")
        storage.write_heartbeat(engine, provider.name, False, 0, repr(exc)[:500])
        return 0


def select_universe(
    provider: DataProvider, as_of: datetime, batch: int = 100, lookback_days: int = 45
) -> pd.DataFrame:
    """Download recent daily bars for every listed stock and apply the universe filter.

    Uses only daily bars dated before ``as_of`` (yesterday and earlier): no same-day data.
    """
    listing = latest_listing("MAIN").df
    cfg = load_universe_config()
    candidates = listing[listing["instrument_type"].isin(cfg.instrument_types)]
    codes = candidates["bursa_code"].tolist()
    start = as_of - timedelta(days=lookback_days)
    frames = []
    for i in range(0, len(codes), batch):
        try:
            frames.append(provider.bars(codes[i : i + batch], start, as_of, "1d"))
        except Exception:  # one bad batch must not stop the morning selection
            log.exception("daily batch %d failed", i // batch)
    nonempty = [f for f in frames if not f.empty]
    if not nonempty:
        raise RuntimeError("no daily data: cannot build universe")
    daily = pd.concat(nonempty, ignore_index=True)
    return build_universe(listing, load_statuses(), daily, as_of.date(), cfg)


def should_run(now: datetime) -> bool:
    """True from pre-opening to the end of trading-at-last on trading days."""
    return is_trading_day(now.date()) and phase_at(now) is not None


def main() -> None:  # pragma: no cover - long-running loop, exercised manually
    from bursaedge.data.yahoo import YahooProvider

    ap = argparse.ArgumentParser(description="Record Bursa intraday bars")
    grp = ap.add_mutually_exclusive_group(required=True)
    grp.add_argument("--symbols", nargs="+", help="Bursa codes, e.g. 1155 1023")
    grp.add_argument(
        "--universe", action="store_true", help="record the filtered universe, rebuilt daily"
    )
    ap.add_argument("--interval", default="5m")
    ap.add_argument("--every", type=int, default=300, help="seconds between polls")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO)
    engine = storage.make_engine(Settings().database_url)
    storage.init_db(engine)
    provider = YahooProvider()
    symbols: list[str] = args.symbols or []
    universe_day = None
    while True:
        now = datetime.now(KL)
        if should_run(now):
            if args.universe and universe_day != now.date():
                u = select_universe(provider, now)
                out = Path("../data") / f"universe_{now.date()}.csv"
                out.parent.mkdir(parents=True, exist_ok=True)
                u.to_csv(out, index=False)
                symbols = u.loc[u["eligible"], "bursa_code"].tolist()
                universe_day = now.date()
                log.info("universe: %d eligible of %d listed (saved %s)", len(symbols), len(u), out)
            n = record_once(engine, provider, symbols, args.interval, now)
            log.info("wrote %d new bars for %d symbols", n, len(symbols))
        time.sleep(args.every)
