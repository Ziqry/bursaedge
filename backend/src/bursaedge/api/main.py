"""FastAPI application entry point."""

from datetime import datetime
from zoneinfo import ZoneInfo

from fastapi import FastAPI

from bursaedge import DISCLAIMER, __version__

KL = ZoneInfo("Asia/Kuala_Lumpur")

app = FastAPI(title="BursaEdge", version=__version__, description=DISCLAIMER)


@app.get("/health")
def health() -> dict[str, str]:
    return {
        "status": "ok",
        "version": __version__,
        "server_time_kl": datetime.now(KL).isoformat(timespec="seconds"),
        "live_orders": "disabled",
        "notice": DISCLAIMER,
    }
