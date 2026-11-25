from typing import Dict, Any, List, Optional
from src.search.hybrid import hybrid_engine
from src.trust.listing_trust import evaluate_listing_trust, ListingTrustReport
from src.trust.applicant_faithfulness import evaluate_applicant_faithfulness, ApplicantFitReport


def tool_search_jobs(
    query: str,
    min_stipend: int = 0,
    location: Optional[str] = None,
    work_mode: Optional[str] = None,
    exclude_unpaid: bool = False,
    intern_only: bool = False,
    limit: int = 5
) -> Dict[str, Any]:
    """Search for relevant CS internships using hybrid retrieval with RRF ranking."""
    results = hybrid_engine.search_hybrid(
        query=query,
        min_stipend=min_stipend,
        location=location,
        work_mode=work_mode,
        exclude_unpaid=exclude_unpaid,
        intern_only=intern_only,
        limit=limit
    )

    clean_results = []
    for item in results:
        j = item["job"]
        clean_results.append({
            "id": j["id"],
            "company_name": j.get("company_name", "Unknown"),
            "title": j["title"],
            "location": j["location"],
            "work_mode": j["work_mode"],
            "min_stipend": j["min_stipend"],
            "max_stipend": j["max_stipend"],
            "raw_stipend_text": j.get("raw_stipend_text", ""),
            "skills": j.get("skills", []),
            "rrf_score": item["rrf_score"],
            "has_red_flags": item["has_red_flags"],
            "application_url": j.get("application_url"),
            "source": j.get("source")
        })

    return {
        "query": query,
        "count": len(clean_results),
        "jobs": clean_results
    }


def tool_get_job_details(job_id: str) -> Dict[str, Any]:
    """Fetch complete job description, requirements, and metadata."""
    for j in hybrid_engine.jobs:
        if j["id"] == job_id:
            return {
                "id": j["id"],
                "company_name": j.get("company_name", "Unknown"),
                "title": j["title"],
                "description": j["description"],
                "location": j["location"],
                "work_mode": j["work_mode"],
                "raw_stipend_text": j.get("raw_stipend_text", ""),
                "min_stipend": j["min_stipend"],
                "max_stipend": j["max_stipend"],
                "stipend_type": j["stipend_type"],
                "skills": j.get("skills", []),
                "repost_count": j.get("repost_count", 0),
                "posted_at": j.get("posted_at", "")
            }
    return {"error": f"Job ID {job_id} not found."}


def tool_check_employer_trust(job_id: str) -> Dict[str, Any]:
    """Inspect a job listing for unpaid traps, deposit scams, and ghost reposts."""
    for j in hybrid_engine.jobs:
        if j["id"] == job_id:
            report: ListingTrustReport = evaluate_listing_trust(j)
            return report.model_dump()
    return {"error": f"Job ID {job_id} not found."}


from src.trust.forward_auditor import audit_forwarded_job_message, ForwardAuditReport
from src.trust.callback_predictor import predict_callback_and_skill_gaps, CallbackPredictionReport
from src.trust.verifier_agent import verify_company_and_listing


def tool_verify_company_and_listing(raw_input: str, session_id: Optional[str] = None) -> Dict[str, Any]:
    """Run live multi-source RAG verification (website, ATS, GitHub, trap audit) on a job forward or company."""
    report = verify_company_and_listing(raw_input=raw_input, session_id=session_id, live_lookup=True)
    return report.model_dump()


def tool_evaluate_applicant_fit(job_id: str, resume_text: str) -> Dict[str, Any]:
    """Evaluate candidate profile faithfulness and skill gaps against job requirements."""
    for j in hybrid_engine.jobs:
        if j["id"] == job_id:
            report: ApplicantFitReport = evaluate_applicant_faithfulness(j, resume_text)
            return report.model_dump()
    return {"error": f"Job ID {job_id} not found."}


def tool_audit_forwarded_job(raw_text: str) -> Dict[str, Any]:
    """Audit a raw job message forwarded on WhatsApp or Telegram for traps and DNS validity."""
    report: ForwardAuditReport = audit_forwarded_job_message(raw_text)
    return report.model_dump()


def tool_predict_callback_and_gaps(
    job_id: str,
    resume_text: str,
    candidate_grad_year: Optional[int] = None,
    candidate_location: Optional[str] = None
) -> Dict[str, Any]:
    """Calculate callback probability and identify actionable skill gaps for a candidate."""
    for j in hybrid_engine.jobs:
        if j["id"] == job_id:
            report: CallbackPredictionReport = predict_callback_and_skill_gaps(
                job=j,
                candidate_resume=resume_text,
                candidate_grad_year=candidate_grad_year,
                candidate_location=candidate_location
            )
            return report.model_dump()
    return {"error": f"Job ID {job_id} not found."}


# Tool definitions for LLM function calling
AGENT_TOOLS_METADATA = [
    {
        "type": "function",
        "function": {
            "name": "search_jobs",
            "description": "Search for CS internships with Indian stipend filters, location, and hybrid RRF ranking.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query e.g. 'Backend FastAPI', 'Machine Learning'"},
                    "min_stipend": {"type": "integer", "description": "Minimum monthly stipend in INR"},
                    "location": {"type": "string", "description": "Preferred city or Remote"},
                    "work_mode": {"type": "string", "enum": ["remote", "hybrid", "onsite"]},
                    "exclude_unpaid": {"type": "boolean", "description": "Exclude unpaid roles"},
                    "limit": {"type": "integer", "description": "Number of listings to return"}
                },
                "required": ["query"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_job_details",
            "description": "Retrieve full job description and requirements by job ID.",
            "parameters": {
                "type": "object",
                "properties": {
                    "job_id": {"type": "string", "description": "The unique UUID of the job"}
                },
                "required": ["job_id"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "check_employer_trust",
            "description": "Analyze listing for red flags, unpaid traps, security deposits, and ghost reposts.",
            "parameters": {
                "type": "object",
                "properties": {
                    "job_id": {"type": "string", "description": "The unique UUID of the job"}
                },
                "required": ["job_id"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "verify_company_and_listing",
            "description": "Run live multi-source RAG verification (website, DNS, official ATS, GitHub org, and trap extraction) on a job forward or company.",
            "parameters": {
                "type": "object",
                "properties": {
                    "raw_input": {"type": "string", "description": "Forwarded job message, JD text, or company + role"}
                },
                "required": ["raw_input"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "audit_forwarded_job",
            "description": "Audit an unstructured WhatsApp or Telegram job forward for scams, deposit demands, and DNS validity.",
            "parameters": {
                "type": "object",
                "properties": {
                    "raw_text": {"type": "string", "description": "The exact forwarded text message"}
                },
                "required": ["raw_text"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "predict_callback_and_gaps",
            "description": "Predict interview callback likelihood and map skill gaps to protect pay-on-hire conversion.",
            "parameters": {
                "type": "object",
                "properties": {
                    "job_id": {"type": "string", "description": "Target job UUID"},
                    "resume_text": {"type": "string", "description": "Candidate resume text"},
                    "candidate_grad_year": {"type": "integer", "description": "Graduation batch year"},
                    "candidate_location": {"type": "string", "description": "Candidate city"}
                },
                "required": ["job_id", "resume_text"]
            }
        }
    }
]
