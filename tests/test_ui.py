from fastapi.testclient import TestClient
from src.api.main import app

client = TestClient(app)


def test_ui_serves_html():
    response = client.get("/")
    assert response.status_code == 200
    assert "text/html" in response.headers.get("content-type", "")
    assert "Vetted" in response.text
    assert "Two-Way Trust" in response.text
    assert "Career Agent" in response.text


def test_ui_app_alias():
    response = client.get("/app")
    assert response.status_code == 200
    assert "text/html" in response.headers.get("content-type", "")
    assert "WhatsApp / Telegram Forward Auditor" in response.text
