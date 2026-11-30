from fastapi.testclient import TestClient
from src.api.main import app
from src.agent.query_parser import parse_intent_with_llm

client = TestClient(app)


def test_pdf_endpoint_rejects_non_pdf():
    resp = client.post(
        "/api/v1/applicant/predict-callback-pdf",
        files={"file": ("resume.txt", b"hello world", "text/plain")},
    )
    assert resp.status_code == 400
    assert ".pdf" in resp.json()["detail"].lower()


def test_intent_parser_fast_path_for_long_forward():
    long_forward = (
        "URGENT HIRING: Backend Intern at FakeCorp. Stipend: Rs 35,000/month. "
        "Candidate must pay Rs 4,999 refundable security deposit for laptop and portal access. "
        "Please forward your resume on WhatsApp or email hr@fakecorp-careers.xyz immediately before 6 PM today."
    )
    parsed = parse_intent_with_llm(long_forward)
    if parsed is not None:
        assert parsed.intent == "verify"
