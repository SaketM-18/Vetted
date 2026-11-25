import pytest
from fastapi.testclient import TestClient
from src.api.main import app
from src.ingest.ats_client import clean_html, extract_skills_from_text, ats_client
from src.trust.forward_auditor import audit_forwarded_job_message, check_domain_dns
from src.trust.callback_predictor import predict_callback_and_skill_gaps
from src.search.hybrid import hybrid_engine

client = TestClient(app)


def test_ats_html_cleaning_and_skill_extraction():
    raw_html = "<p>Looking for a <strong>Backend Intern</strong> with experience in Python, FastAPI, and Docker containerization.</p>"
    cleaned = clean_html(raw_html)
    assert "Backend Intern" in cleaned
    assert "<strong>" not in cleaned

    skills = extract_skills_from_text(cleaned)
    assert "Python" in skills
    assert "FastAPI" in skills
    assert "Docker" in skills


def test_forward_auditor_fake_domain():
    # Use an intentionally non-existent domain to test DNS validation
    fake_msg = """
    Urgent Hiring: Python Developer Intern
    Company: Apex Global Labs
    Stipend: ₹20,000 / month
    Contact: careers@non-existent-throwaway-domain-xyz-987654.org
    """
    report = audit_forwarded_job_message(fake_msg)
    assert report.domain_resolves is False
    assert any(t.category == "fake_nonexistent_domain" for t in report.detected_traps)
    assert report.risk_score >= 0.40


def test_forward_auditor_deposit_and_bait_switch():
    scam_msg = """
    🔥 EXCLUSIVE INTERNSHIP: Backend SDE Intern
    Stipend: ₹35,000 per month (note: 2 months unpaid training period before stipend starts)
    Requirements: Python, PostgreSQL
    Note: Selected candidates must submit a refundable laptop fee of ₹3,000 upon onboarding.
    Email: hr@startup.in
    """
    report = audit_forwarded_job_message(scam_msg)
    assert report.verdict == "confirmed_trap"
    categories = [t.category for t in report.detected_traps]
    assert "security_deposit_scam" in categories
    assert "unpaid_probation" in categories


def test_callback_predictor_hard_blocker_grad_year():
    job = {
        "title": "Backend Intern 2025",
        "company_name": "Razorpay",
        "skills": ["Python", "FastAPI", "PostgreSQL"],
        "batch_eligible": [2024, 2025],
        "location": "Bengaluru",
        "work_mode": "remote"
    }
    # Candidate graduating in 2027 (hard blocker)
    resume = "TECHNICAL SKILLS: Python, FastAPI, PostgreSQL. PROJECTS: Built FastAPI backend."
    report = predict_callback_and_skill_gaps(
        job=job,
        candidate_resume=resume,
        candidate_grad_year=2027,
        candidate_location="Bengaluru"
    )
    assert len(report.hard_blockers) > 0
    assert report.hard_blockers[0].category == "batch_year_mismatch"
    assert report.readiness_tier == "high_risk_rejection"
    assert report.callback_probability <= 0.20


def test_callback_predictor_strong_match():
    job = {
        "title": "Backend Intern",
        "company_name": "Postman",
        "skills": ["Python", "FastAPI", "PostgreSQL"],
        "batch_eligible": [2025],
        "location": "Bengaluru",
        "work_mode": "remote"
    }
    resume = """
    PROJECTS:
    - Microservice Architecture: Developed high-throughput REST APIs in Python using FastAPI.
    - Database Performance: Engineered indexed PostgreSQL schemas reducing latency by 45%.
    """
    report = predict_callback_and_skill_gaps(
        job=job,
        candidate_resume=resume,
        candidate_grad_year=2025,
        candidate_location="Bengaluru"
    )
    assert len(report.hard_blockers) == 0
    assert "Python" in report.verified_skills
    assert "FastAPI" in report.verified_skills
    assert "PostgreSQL" in report.verified_skills
    assert report.readiness_tier == "ready_to_apply"
    assert report.callback_probability >= 0.70


def test_api_audit_forward_endpoint():
    payload = {
        "raw_text": "Hiring Python Intern! ₹20,000/mo. Requires ₹2,000 security deposit. Contact hr@gmail.com"
    }
    response = client.post("/api/v1/audit/forward", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["verdict"] in ["suspicious_caution", "confirmed_trap"]
    assert len(data["detected_traps"]) > 0


def test_api_predict_callback_endpoint():
    assert len(hybrid_engine.jobs) > 0
    sample_job_id = hybrid_engine.jobs[0]["id"]

    payload = {
        "job_id": sample_job_id,
        "resume_text": "Projects: Built Python backend using FastAPI and Docker.",
        "candidate_grad_year": 2025,
        "candidate_location": "Bengaluru"
    }
    response = client.post("/api/v1/applicant/predict-callback", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "callback_probability" in data
    assert "actionable_roadmap" in data
