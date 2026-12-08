"""FastAPI application entry point."""

from __future__ import annotations

import html
from datetime import UTC, datetime
from functools import lru_cache
from typing import Annotated, Any
from zoneinfo import ZoneInfo

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from sqlalchemy.engine import Engine

from bursaedge import DISCLAIMER, __version__
from bursaedge.data import maybank, storage
from bursaedge.market.config import bursa_config
from bursaedge.settings import Settings

KL = ZoneInfo("Asia/Kuala_Lumpur")
HEARTBEAT_STALE_SECONDS = 15 * 60

app = FastAPI(title="BursaEdge", version=__version__, description=DISCLAIMER)


@lru_cache(maxsize=1)
def get_engine() -> Engine:
    engine = storage.make_engine(Settings().database_url)
    storage.init_db(engine)
    return engine


EngineDep = Annotated[Engine, Depends(get_engine)]


@app.get("/health")
def health() -> dict[str, str]:
    return {
        "status": "ok",
        "version": __version__,
        "server_time_kl": datetime.now(KL).isoformat(timespec="seconds"),
        "live_orders": "disabled",
        "notice": DISCLAIMER,
    }


def data_health(engine: Engine, now: datetime | None = None) -> dict[str, Any]:
    now = now or datetime.now(UTC)
    cfg = bursa_config().freshness_report(now.astimezone(KL).date())
    hb = storage.last_heartbeat(engine)
    recorder: dict[str, Any] = {"status": "never_run"}
    if hb:
        ts = hb["ts"]
        assert isinstance(ts, datetime)
        ts = ts if ts.tzinfo else ts.replace(tzinfo=UTC)
        age = (now - ts).total_seconds()
        status = "ok" if hb["ok"] else "failing"
        if age > HEARTBEAT_STALE_SECONDS:
            status = "silent"
        recorder = {**hb, "ts": ts.isoformat(), "age_seconds": int(age), "status": status}
    mb_ts = maybank.last_snapshot_ts(engine)
    maybank_feed: dict[str, Any] = {"status": "not_connected"}
    if mb_ts:
        mb_age = (now - mb_ts).total_seconds()
        maybank_feed = {
            "last_snapshot": mb_ts.isoformat(),
            "age_seconds": int(mb_age),
            "status": "ok" if mb_age <= 120 else "silent",
        }
    issues = storage.recent_issues(engine)
    for i in issues:
        for k in ("ts", "found_ts"):
            v = i.get(k)
            if isinstance(v, datetime):
                i[k] = v.isoformat()
    overall = "green"
    if any(c["status"] != "ok" for c in cfg) or any(i["severity"] == "warn" for i in issues):
        overall = "amber"
    if recorder["status"] in ("failing", "silent") or any(i["severity"] == "error" for i in issues):
        overall = "red"
    return {
        "overall": overall,
        "config": cfg,
        "recorder": recorder,
        "maybank_feed": maybank_feed,
        "issues": issues,
    }


LOOPBACK = {"127.0.0.1", "::1", "localhost", "testclient"}


@app.post("/api/maybank/quotes")
def post_maybank_quotes(
    snap: maybank.QuoteSnapshot, request: Request, engine: EngineDep
) -> dict[str, int]:
    """Receive a quote snapshot from the read-only browser extension. Loopback only."""
    host = request.client.host if request.client else ""
    if host not in LOOPBACK:
        raise HTTPException(status_code=403, detail="local connections only")
    return {"stored": maybank.write_snapshot(engine, snap)}


@app.get("/api/data-health")
def api_data_health(engine: EngineDep) -> dict[str, Any]:
    return data_health(engine)


_CSS = (
    "body{font:14px system-ui;margin:2rem;max-width:1000px}"
    "table{border-collapse:collapse;width:100%}"
    "td,th{border-bottom:1px solid #ddd;padding:4px 8px;text-align:left}"
    ".notice{background:#fff3cd;padding:8px}"
)
_COLORS = {"green": "#1a7f37", "amber": "#b26b00", "red": "#c62828"}


@app.get("/data-health", response_class=HTMLResponse)
def page_data_health(engine: EngineDep) -> str:
    """Minimal Phase 1 page; the full Next.js page comes in Phase 5."""
    d = data_health(engine)
    e = html.escape
    cfg_rows = "".join(
        f"<tr><td>{e(c['item'])}</td><td>{e(c['status'])}</td><td>{c['age_days']}</td>"
        f"<td><a href='{e(c['source_url'])}'>source</a></td></tr>"
        for c in d["config"]
    )
    issue_rows = (
        "".join(
            f"<tr><td>{e(str(i['symbol']))}</td><td>{e(str(i['ts']))}</td><td>{e(str(i['check']))}</td>"
            f"<td>{e(str(i['severity']))}</td><td>{e(str(i['detail']))}</td></tr>"
            for i in d["issues"]
        )
        or "<tr><td colspan=5>No issues recorded.</td></tr>"
    )
    rec = d["recorder"]
    return f"""<!doctype html><html><head><meta charset=utf-8><title>BursaEdge · Data health</title>
<style>{_CSS}</style>
</head><body><p class=notice>{e(DISCLAIMER)}</p>
<h1>Data health: <span style="color:{_COLORS[d["overall"]]}">{d["overall"].upper()}</span></h1>
<h2>Recorder</h2><p>Status: <b>{e(str(rec.get("status")))}</b>
{e(str(rec.get("ts", "")))} {e(str(rec.get("message", "") or ""))}</p>
<h2>Maybank live feed (optional)</h2><p>Status: <b>{e(str(d["maybank_feed"]["status"]))}</b>
{e(str(d["maybank_feed"].get("last_snapshot", "")))}</p>
<h2>Bursa rules &amp; costs config</h2>
<table><tr><th>Item</th><th>Status</th><th>Age (days)</th><th>Source</th></tr>{cfg_rows}</table>
<h2>Data-quality issues (latest 200)</h2>
<table><tr><th>Symbol</th><th>Bar</th><th>Check</th><th>Severity</th><th>Detail</th></tr>{issue_rows}</table>
</body></html>"""
