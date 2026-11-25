from src.agent.core import career_agent, parse_search_intent, _SESSION_SEARCH_STATE
from src.agent.memory import clear_session
from src.search.hybrid import hybrid_engine
from src.trust.forward_auditor import audit_forwarded_job_message
from src.trust.callback_predictor import predict_callback_and_skill_gaps


def test_synonym_and_bm25_accuracy():
    # Query using shorthand 'ml' and 'remote'
    results = hybrid_engine.search_hybrid(query="ml python", work_mode="remote", limit=5)
    assert len(results) > 0
    for item in results:
        assert item["job"]["work_mode"] == "remote"


def test_query_parser_strips_filler_and_preserves_multiturn_state():
    sid = "accuracy-multiturn-test"
    clear_session(sid)
    _SESSION_SEARCH_STATE.pop(sid, None)

    p1 = parse_search_intent("Find Python FastAPI internships in Pune paying at least 20k", sid)
    assert p1["location"] == "Pune"
    assert p1["min_stipend"] == 20000
    assert p1["exclude_unpaid"] is True
    assert "find" not in p1["query"].lower()
    assert "python" in p1["query"].lower()

    # Follow-up turn refines work_mode without repeating query or location
    p2 = parse_search_intent("only remote ones", sid)
    assert p2["work_mode"] == "remote"
    assert p2["location"] == "Pune"
    assert "python" in p2["query"].lower()


def test_forward_auditor_catches_lookalike_domain_and_assessment_fee():
    msg = """
    Hiring: Backend Intern
    Company: Razorpay
    Stipend: ₹35,000/month
    Note: Mandatory ₹999 assessment fee for coding test.
    Contact: hr@razorpay-careers.xyz
    """
    report = audit_forwarded_job_message(msg)
    cats = [t.category for t in report.detected_traps]
    assert "security_deposit_scam" in cats
    assert "fake_nonexistent_domain" in cats
    assert report.verdict == "confirmed_trap"


def test_skill_evidence_inference_from_frameworks():
    job = {
        "title": "Backend Intern",
        "company_name": "TestCo",
        "skills": ["Python", "SQL", "REST APIs", "Docker"],
        "batch_eligible": [2025],
        "location": "Bengaluru",
        "work_mode": "remote",
    }
    # Resume never writes the literal word 'Python' or 'SQL' or 'REST APIs',
    # but proves them via FastAPI, PostgreSQL, and Docker Compose in Internships.
    resume = """
    INTERNSHIPS:
    - Built microservices using FastAPI and PostgreSQL with indexed queries, containerized with Docker Compose.
    """
    report = predict_callback_and_skill_gaps(job, resume, candidate_grad_year=2025, candidate_location="Bengaluru")
    assert "Python" in report.verified_skills
    assert "SQL" in report.verified_skills
    assert "REST APIs" in report.verified_skills
    assert "Docker" in report.verified_skills
    assert report.callback_probability >= 0.80


def test_india_remote_location_filter_excludes_europe():
    results = hybrid_engine.search_hybrid(query="python engineer", location="india_remote", limit=10)
    assert len(results) > 0
    for item in results:
        loc = item["job"]["location"].lower()
        assert "berlin" not in loc
        assert "munich" not in loc
        assert "germany" not in loc


def test_internship_query_excludes_senior_roles():
    sid = "intern-filter-test"
    clear_session(sid)
    _SESSION_SEARCH_STATE.pop(sid, None)
    resp = career_agent.chat(session_id=sid, message="business management internship in bangalore")
    for j in resp.referenced_jobs:
        assert "internal audit" not in j.title.lower()
        assert "sr " not in j.title.lower()
        assert "intern" in j.title.lower() or "apprentice" in j.title.lower() or "trainee" in j.title.lower()
