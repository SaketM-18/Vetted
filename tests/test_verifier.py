from fastapi.testclient import TestClient
from src.api.main import app
from src.rag.fetcher import chunk_text
from src.rag.store import evidence_store
from src.trust.verifier_agent import verify_company_and_listing

client = TestClient(app)


def test_chunk_text_overlap():
    text = "A" * 1100
    chunks = chunk_text(text, chunk_size=500, overlap=80)
    assert len(chunks) == 3
    assert len(chunks[0]) == 500


def test_rag_store_upsert_and_retrieve_local():
    evidence_store.upsert_evidence(
        company_name="TestRAGCorp",
        domain="testragcorp.io",
        github_org="testragcorp",
        ats_source="greenhouse",
        chunks=[
            {"source_type": "website", "source_url": "https://testragcorp.io", "chunk_index": 0, "content": "TestRAGCorp builds distributed PostgreSQL vector databases in Bengaluru."},
            {"source_type": "github_org", "source_url": "https://github.com/testragcorp", "chunk_index": 0, "content": "Public GitHub repos: pg-engine (Python, 120 stars)"},
        ],
    )
    results = evidence_store.retrieve("TestRAGCorp", "PostgreSQL vector database", top_k=2)
    assert len(results) == 2
    assert any("PostgreSQL" in r["content"] for r in results)


def test_verifier_agent_unknown_company_honesty():
    report = verify_company_and_listing(
        "Hiring Backend Intern at UnknownStealth99, ₹20,000/mo",
        live_lookup=False,
    )
    assert report.verdict == "insufficient_evidence"
    assert report.ats_status == "could_not_verify"
    assert report.github_status == "could_not_verify"
    assert report.website_status == "could_not_verify"
    assert len(report.unverified_claims) >= 3


def test_verifier_agent_catches_trap_and_cites_quote():
    report = verify_company_and_listing(
        "Hiring Python Intern at ShadyCorp. Stipend ₹25k. Must pay ₹4,999 refundable security deposit for laptop. Email: hr@shadycorp.xyz",
        live_lookup=False,
    )
    assert report.verdict == "high_risk_trap"
    assert len(report.red_flags) >= 1
    assert any("deposit" in rf.quote.lower() for rf in report.red_flags)


def test_api_verify_endpoint():
    resp = client.post(
        "/api/v1/verify",
        json={
            "raw_input": "Hiring SDE Intern at StealthTestCo. First 2 months unpaid probation before stipend starts.",
            "live_lookup": False,
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["verdict"] == "high_risk_trap"
    assert "unverified_claims" in data
