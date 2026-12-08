import pytest
from fastapi.testclient import TestClient

from bursaedge import DISCLAIMER
from bursaedge.api.main import app
from bursaedge.settings import Settings


def test_health_reports_ok_and_notice() -> None:
    r = TestClient(app).get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["live_orders"] == "disabled"
    assert body["notice"] == DISCLAIMER
    assert body["server_time_kl"].endswith("+08:00")


def test_live_orders_cannot_be_enabled() -> None:
    with pytest.raises(ValueError, match="never places live orders"):
        Settings(live_orders_enabled=True)
