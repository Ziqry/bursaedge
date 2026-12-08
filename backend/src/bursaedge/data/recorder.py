"""Live bar recorder: builds BursaEdge's own intraday history from day one.

Run on the PC during market hours:  uv run bursaedge-record --symbols 1155 1023 5347
"""

from __future__ import annotations

import argparse
import logging
import time
from datetime import datetime, timedelta

from sqlalchemy.engine import Engine

from bursaedge.data import quality, storage
from bursaedge.data.provider import DataProvider
from bursaedge.market.calendar import KL, is_trading_day, phase_at
from bursaedge.settings import Settings

log = logging.getLogger("bursaedge.recorder")


def record_once(
    engine: Engine,
    provider: DataProvider,
    symbols: list[str],
    interval: str = "5m",
    now: datetime | None = None,
) -> int:
    """Fetch today's bars so far, store new ones, run quality checks, write a heartbeat."""
    now = now or datetime.now(KL)
    start = now.replace(hour=0, minute=0, second=0, microsecond=0)
    try:
        df = provider.bars(symbols, start, now + timedelta(minutes=1), interval)
        n = storage.write_bars(engine, df)
        storage.write_issues(engine, quality.run_all(df, interval))
        storage.write_heartbeat(engine, provider.name, True, n)
        return n
    except Exception as exc:  # recorder must survive a bad fetch and report it
        log.exception("record_once failed")
        storage.write_heartbeat(engine, provider.name, False, 0, repr(exc)[:500])
        return 0


def should_run(now: datetime) -> bool:
    """True from pre-opening to the end of trading-at-last on trading days."""
    return is_trading_day(now.date()) and phase_at(now) is not None


def main() -> None:  # pragma: no cover - long-running loop, exercised manually
    from bursaedge.data.yahoo import YahooProvider

    ap = argparse.ArgumentParser(description="Record Bursa intraday bars")
    ap.add_argument("--symbols", nargs="+", required=True, help="Bursa codes, e.g. 1155 1023")
    ap.add_argument("--interval", default="5m")
    ap.add_argument("--every", type=int, default=300, help="seconds between polls")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO)
    engine = storage.make_engine(Settings().database_url)
    storage.init_db(engine)
    provider = YahooProvider()
    while True:
        now = datetime.now(KL)
        if should_run(now):
            n = record_once(engine, provider, args.symbols, args.interval, now)
            log.info("wrote %d new bars", n)
        time.sleep(args.every)
