"""Database tables and persistence. PostgreSQL + TimescaleDB in Docker; SQLite works for tests."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
from sqlalchemy import (
    Boolean,
    Column,
    Date,
    DateTime,
    Float,
    Integer,
    MetaData,
    String,
    Table,
    Text,
    create_engine,
    delete,
    insert,
    select,
    text,
)
from sqlalchemy.engine import Engine

from bursaedge.data.quality import Issue
from bursaedge.data.schema import BAR_COLUMNS

metadata = MetaData()

instrument = Table(
    "instrument",
    metadata,
    Column("bursa_code", String(16), primary_key=True),
    Column("yahoo_symbol", String(24)),
    Column("name", String(128)),
    Column("board", String(8)),  # MAIN | ACE | LEAP
    Column("instrument_type", String(24)),  # ORDINARY_SHARE | WARRANT | ETF | REIT ...
    Column("sector", String(64)),
    Column("listed_on", Date),
    Column("delisted_on", Date),  # kept forever: survivorship-bias protection
)

instrument_status = Table(
    "instrument_status",
    metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("bursa_code", String(16), nullable=False),
    Column("status", String(24), nullable=False),  # PN17 GN3 SUSPENDED IDSS IDSS_SUSPENDED SHARIAH
    Column("valid_from", Date, nullable=False),
    Column("valid_to", Date),
    Column("source_url", Text, nullable=False),
)

corporate_action = Table(
    "corporate_action",
    metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("bursa_code", String(16), nullable=False),
    Column("ex_date", Date, nullable=False),
    Column("type", String(24), nullable=False),
    Column("value", Float, nullable=False),
    Column("announced_ts", DateTime(timezone=True)),
)

bar = Table(
    "bar",
    metadata,
    Column("symbol", String(16), primary_key=True),
    Column("ts", DateTime(timezone=True), primary_key=True),
    Column("interval", String(4), primary_key=True),
    Column("provider", String(16), primary_key=True),
    Column("open", Float),
    Column("high", Float),
    Column("low", Float),
    Column("close", Float),
    Column("volume", Float),
    Column("available_ts", DateTime(timezone=True), nullable=False),
    Column("ingested_ts", DateTime(timezone=True), nullable=False),
)

data_quality_issue = Table(
    "data_quality_issue",
    metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("symbol", String(16)),
    Column("ts", DateTime(timezone=True)),
    Column("check", String(24)),
    Column("severity", String(8)),
    Column("detail", Text),
    Column("found_ts", DateTime(timezone=True)),
)

heartbeat = Table(
    "recorder_heartbeat",
    metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("ts", DateTime(timezone=True), nullable=False),
    Column("provider", String(16)),
    Column("ok", Boolean, nullable=False),
    Column("bars_written", Integer),
    Column("message", Text),
)


def make_engine(url: str) -> Engine:
    if url.startswith("sqlite:///"):
        path = Path(url.removeprefix("sqlite:///"))
        if str(path) != ":memory:":
            path.parent.mkdir(parents=True, exist_ok=True)
    return create_engine(url, future=True)


def init_db(engine: Engine) -> None:
    from bursaedge.data import maybank  # noqa: F401  (registers the quote table)

    metadata.create_all(engine)
    if engine.dialect.name == "postgresql":
        with engine.begin() as conn:
            conn.execute(text("CREATE EXTENSION IF NOT EXISTS timescaledb"))
            conn.execute(
                text(
                    "SELECT create_hypertable('bar', 'ts', "
                    "if_not_exists => TRUE, migrate_data => TRUE)"
                )
            )


def _now() -> datetime:
    return datetime.now(UTC)


def write_bars(engine: Engine, df: pd.DataFrame) -> int:
    """Insert bars, skipping rows already stored (same symbol/ts/interval/provider)."""
    if df.empty:
        return 0
    rows: list[dict[str, Any]] = [
        {str(k): v for k, v in r.items()} for r in df[BAR_COLUMNS].to_dict("records")
    ]
    now = _now()
    written = 0
    with engine.begin() as conn:
        for r in rows:
            key = (
                (bar.c.symbol == r["symbol"])
                & (bar.c.ts == r["ts"].to_pydatetime())
                & (bar.c.interval == r["interval"])
                & (bar.c.provider == r["provider"])
            )
            if conn.execute(select(bar.c.symbol).where(key)).first():
                continue
            conn.execute(
                insert(bar).values(
                    **{
                        **r,
                        "ts": r["ts"].to_pydatetime(),
                        "available_ts": r["available_ts"].to_pydatetime(),
                        "ingested_ts": now,
                    }
                )
            )
            written += 1
    return written


def write_issues(
    engine: Engine,
    issues: list[Issue],
    replace_symbols: list[str] | None = None,
    replace_from: datetime | None = None,
    replace_to: datetime | None = None,
) -> None:
    """Store issues. With ``replace_*`` set, first delete earlier issues for those symbols in
    that time range, so a re-check of the same data supersedes the previous findings."""
    now = _now()
    with engine.begin() as conn:
        if replace_symbols and replace_from is not None and replace_to is not None:
            conn.execute(
                delete(data_quality_issue).where(
                    data_quality_issue.c.symbol.in_(replace_symbols),
                    data_quality_issue.c.ts >= replace_from,
                    data_quality_issue.c.ts < replace_to,
                )
            )
        if issues:
            conn.execute(
                insert(data_quality_issue),
                [{**i.as_dict(), "ts": i.ts.to_pydatetime(), "found_ts": now} for i in issues],
            )


def write_heartbeat(
    engine: Engine, provider: str, ok: bool, bars_written: int, message: str = ""
) -> None:
    with engine.begin() as conn:
        conn.execute(
            insert(heartbeat).values(
                ts=_now(), provider=provider, ok=ok, bars_written=bars_written, message=message
            )
        )


def last_heartbeat(engine: Engine) -> dict[str, object] | None:
    with engine.connect() as conn:
        row = (
            conn.execute(select(heartbeat).order_by(heartbeat.c.id.desc()).limit(1))
            .mappings()
            .first()
        )
    return dict(row) if row else None


def recent_issues(engine: Engine, limit: int = 200) -> list[dict[str, object]]:
    with engine.connect() as conn:
        rows = conn.execute(
            select(data_quality_issue).order_by(data_quality_issue.c.id.desc()).limit(limit)
        ).mappings()
        return [dict(r) for r in rows]
