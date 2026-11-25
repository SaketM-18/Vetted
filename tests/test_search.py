import pytest
from fastapi.testclient import TestClient
from src.api.main import app
from src.search.hybrid import hybrid_engine

client = TestClient(app)


def test_health_endpoint():
    response = client.get("/api/v1/healthz")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert data["total_jobs_indexed"] >= 1000


def test_hybrid_search_query():
    payload = {
        "query": "Backend Python Docker",
        "min_stipend": 0,
        "limit": 5
    }
    response = client.post("/api/v1/search", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["query"] == payload["query"]
    assert len(data["results"]) > 0
    assert data["latency_ms"] < 200.0  # Fast sub-200ms latency

    for job in data["results"]:
        assert "rrf_score" in job
        assert job["rrf_score"] > 0
        assert job.get("application_url")


def test_exclude_unpaid_filter():
    payload = {
        "query": "developer intern",
        "exclude_unpaid": True,
        "limit": 20
    }
    response = client.post("/api/v1/search", json=payload)
    assert response.status_code == 200
    data = response.json()
    for job in data["results"]:
        assert job["stipend_type"] != "unpaid"


def test_location_and_work_mode_filter():
    payload = {
        "query": "Software Engineer Intern",
        "location": "Bengaluru",
        "work_mode": "remote",
        "limit": 5
    }
    response = client.post("/api/v1/search", json=payload)
    assert response.status_code == 200
    data = response.json()
    for job in data["results"]:
        assert job["work_mode"] == "remote"


def test_job_detail_endpoint():
    assert len(hybrid_engine.jobs) > 0
    sample_id = hybrid_engine.jobs[0]["id"]

    response = client.get(f"/api/v1/jobs/{sample_id}")
    assert response.status_code == 200
    data = response.json()
    assert data["id"] == sample_id
    assert "title" in data
    assert "description" in data
    assert "skills" in data
