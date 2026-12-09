from pathlib import Path

from fastapi.testclient import TestClient
import pytest

APP = Path(__file__).resolve().parent.parent / "app" / "dashboard.py"


@pytest.fixture
def client(truth):
    from api.main import app

    return TestClient(app)


@pytest.mark.parametrize("path", [
    "/health", "/kpis/summary?start=2024-01-01&end=2024-03-31", "/revenue/trend?grain=week",
    "/breakdown/category?region=West&region=Midwest", "/products/top?n=5",
    "/cohorts/retention?max_months=6", "/segments?as_of=2024-06-30", "/forecast?horizon=7",
    "/anomalies?metric=orders",
])
def test_endpoints(client, path):
    r = client.get(path)
    assert r.status_code == 200, r.text
    assert r.json()


def test_bad_input_is_a_422(client):
    assert client.get("/revenue/trend?grain=fortnight").status_code == 422
    assert client.get("/breakdown/password").status_code == 422


def test_dashboard_renders(truth):
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(APP), default_timeout=180).run()
    assert not at.exception, [e.value for e in at.exception]
    assert len(at.tabs) == 6
