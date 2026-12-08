"""Runtime settings loaded from environment / .env. Secrets never live in code."""

from typing import Any

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # Local mode default: a SQLite file, no Docker needed. Docker Compose sets a Postgres URL.
    database_url: str = "sqlite:///../data/bursaedge.db"
    mlflow_tracking_uri: str = "http://localhost:5000"
    tz: str = "Asia/Kuala_Lumpur"
    # Present only so that someone setting it gets a loud error. BursaEdge has no order path.
    live_orders_enabled: bool = False

    def model_post_init(self, context: Any, /) -> None:
        if self.live_orders_enabled:
            raise ValueError(
                "BursaEdge never places live orders. LIVE_ORDERS_ENABLED must be false."
            )
