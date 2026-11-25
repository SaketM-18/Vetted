import pytest
from fastapi.testclient import TestClient
from src.api.main import app
from src.agent.core import career_agent
from src.agent.memory import get_messages, clear_session
from src.trust.listing_trust import evaluate_listing_trust
from src.trust.applicant_faithfulness import evaluate_applicant_faithfulness
from src.search.hybrid import hybrid_engine

client = TestClient(app)


def test_trust_evaluation_unpaid_trap():
    job = {
        "id": "test-job-unpaid",
        "company_name": "ScamCo",
        "title": "Software Intern",
        "description": "Work on frontend apps. Note: this is an unpaid internship for college students.",
        "stipend_type": "unpaid",
        "min_stipend": 0,
        "max_stipend": 0,
        "repost_count": 0
    }
    report = evaluate_listing_trust(job)
    assert report.trust_score < 0.80
    assert any(f.category == "unpaid_trap" for f in report.red_flags)
    # Check verbatim quote grounding
    unpaid_flag = next(f for f in report.red_flags if f.category == "unpaid_trap")
    assert "unpaid" in unpaid_flag.evidence_quote.lower()


def test_trust_evaluation_deposit_scam():
    job = {
        "id": "test-job-deposit",
        "company_name": "ShadyCorp",
        "title": "Backend Intern",
        "description": "Must pay a refundable security deposit of ₹5000 for laptop allocation.",
        "stipend_type": "fixed",
        "min_stipend": 15000,
        "max_stipend": 15000,
        "repost_count": 0
    }
    report = evaluate_listing_trust(job)
    assert report.verdict in ["caution_advised", "high_risk_scam"]
    assert any(f.category == "security_deposit" for f in report.red_flags)
    dep_flag = next(f for f in report.red_flags if f.category == "security_deposit")
    assert "deposit" in dep_flag.evidence_quote.lower()


def test_applicant_faithfulness_evaluation():
    job = {
        "id": "test-job-python",
        "title": "Backend Intern (FastAPI)",
        "skills": ["Python", "FastAPI", "PostgreSQL", "Docker", "Kubernetes"]
    }
    # Candidate lists Kubernetes in skills, but projects only prove Python, FastAPI, and PostgreSQL
    resume = """
    TECHNICAL SKILLS: Python, FastAPI, PostgreSQL, Docker, Kubernetes
    PROJECTS:
    - E-Commerce Microservice: Built asynchronous REST APIs using Python and FastAPI.
    - Database Optimization: Designed normalized relational schemas in PostgreSQL with index tuning.
    """
    report = evaluate_applicant_faithfulness(job, resume)
    assert "Python" in report.verified_skills
    assert "FastAPI" in report.verified_skills
    assert "PostgreSQL" in report.verified_skills
    # Kubernetes and Docker should be flagged as unsubstantiated or missing from project evidence
    assert "Kubernetes" in report.unsubstantiated_skills or "Kubernetes" in report.missing_requirements
    assert report.faithfulness_score > 0.0


def test_agent_conversational_turn_and_memory():
    session_id = "test-session-agent-123"
    clear_session(session_id)

    # Turn 1: Search for backend roles
    resp1 = career_agent.chat(
        session_id=session_id,
        message="Find me remote python backend roles"
    )
    assert resp1.session_id == session_id
    assert len(resp1.reply) > 20
    assert len(resp1.referenced_jobs) > 0

    # Verify history recorded
    history = get_messages(session_id)
    assert len(history) == 2  # user + assistant

    # Turn 2: Ask about red flags for the first returned job
    first_job_id = resp1.referenced_jobs[0].id
    resp2 = career_agent.chat(
        session_id=session_id,
        message=f"Are there any red flags or trust concerns for job {first_job_id}?"
    )
    assert "Trust Report" in resp2.reply
    assert "Trust Score" in resp2.reply


def test_agent_chat_api_endpoint():
    payload = {
        "session_id": "api-test-session",
        "message": "Find remote AI and LLM internships"
    }
    response = client.post("/api/v1/agent/chat", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["session_id"] == payload["session_id"]
    assert "reply" in data
    assert len(data["suggested_actions"]) > 0
