import time
from typing import List, Dict, Any
from fastapi import APIRouter, HTTPException, Depends
from src.api.schemas import (
    SearchRequest,
    SearchResponse,
    JobSummary,
    JobDetailResponse,
    TrustSignalItem,
    HealthResponse,
    ChatRequest,
    ChatResponse,
    AuditForwardRequest,
    PredictCallbackRequest,
    AtsIngestRequest,
    VerifyRequest
)
from src.search.hybrid import hybrid_engine
from src.agent.core import career_agent
from src.trust.forward_auditor import audit_forwarded_job_message, ForwardAuditReport
from src.trust.callback_predictor import predict_callback_and_skill_gaps, CallbackPredictionReport
from src.trust.verifier_agent import verify_company_and_listing, CompanyVerificationReport
from src.ingest.ats_client import ats_client
from src.db.connection import check_db_health
from src.config import settings

router = APIRouter(prefix="/api/v1")


@router.post("/verify", response_model=CompanyVerificationReport)
def verify_listing_endpoint(req: VerifyRequest):
    """
    Runs live multi-source RAG verification (DNS, Website, Official ATS, GitHub Org, and Trap Extraction)
    over any forwarded job message or company + role description.
    """
    return verify_company_and_listing(
        raw_input=req.raw_input,
        session_id=req.session_id,
        live_lookup=req.live_lookup,
    )


@router.post("/audit/forward", response_model=ForwardAuditReport)
def audit_forward_endpoint(req: AuditForwardRequest):
    """
    Audits raw unstructured job text forwarded on WhatsApp/Telegram.
    Checks DNS resolution, bait-and-switch clauses, and deposit traps.
    """
    return audit_forwarded_job_message(req.raw_text)


@router.post("/applicant/predict-callback", response_model=CallbackPredictionReport)
def predict_callback_endpoint(req: PredictCallbackRequest):
    """
    Predicts callback likelihood and detects hard blockers (batch year, relocation)
    as well as evidence-backed skill matches to protect employer conversion.
    """
    for j in hybrid_engine.jobs:
        if j["id"] == req.job_id:
            return predict_callback_and_skill_gaps(
                job=j,
                candidate_resume=req.resume_text,
                candidate_grad_year=req.candidate_grad_year,
                candidate_location=req.candidate_location
            )
    raise HTTPException(status_code=404, detail="Job listing not found")


@router.post("/ingest/ats")
def ingest_ats_endpoint(req: AtsIngestRequest):
    """
    Triggers live ingestion from public, official Greenhouse, Lever, or Ashby ATS endpoints
    and indexes the fetched jobs into the live search engine.
    """
    if req.source == "greenhouse":
        jobs = ats_client.fetch_greenhouse_jobs(req.board_token)
    elif req.source == "lever":
        jobs = ats_client.fetch_lever_jobs(req.board_token)
    else:
        jobs = ats_client.fetch_ashby_jobs(req.board_token)

    added = hybrid_engine.add_jobs(jobs)
    return {
        "source": req.source,
        "board_token": req.board_token,
        "jobs_fetched": len(jobs),
        "newly_indexed": added,
        "sample_titles": [j["title"] for j in jobs[:5]]
    }


@router.post("/agent/chat", response_model=ChatResponse)
def agent_chat_endpoint(req: ChatRequest):
    """
    Conversational endpoint for the Two-Way Trust & Job Search Agent.
    Handles natural language queries, trust audits, and resume faithfulness reviews.
    """
    return career_agent.chat(
        session_id=req.session_id,
        message=req.message,
        resume_text=req.resume_text,
        location=req.location
    )


@router.post("/search", response_model=SearchResponse)
def search_jobs_endpoint(req: SearchRequest):
    """
    Search tech internships using Hybrid Search (BM25 + Vector Embeddings + RRF).
    Supports Indian stipend filters, location, and unpaid exclusions.
    """
    start_time = time.perf_counter()

    results = hybrid_engine.search_hybrid(
        query=req.query,
        min_stipend=req.min_stipend,
        location=req.location,
        work_mode=req.work_mode,
        exclude_unpaid=req.exclude_unpaid,
        limit=req.limit
    )

    latency_ms = round((time.perf_counter() - start_time) * 1000, 2)

    summaries = []
    for item in results:
        j = item["job"]
        summaries.append(JobSummary(
            id=j["id"],
            company_name=j.get("company_name", "Unknown"),
            title=j["title"],
            location=j["location"],
            work_mode=j["work_mode"],
            min_stipend=j["min_stipend"],
            max_stipend=j["max_stipend"],
            stipend_type=j["stipend_type"],
            skills=j.get("skills", []),
            repost_count=j.get("repost_count", 0),
            posted_at=j.get("posted_at", ""),
            rrf_score=item["rrf_score"],
            bm25_rank=item.get("bm25_rank"),
            vector_rank=item.get("vector_rank"),
            has_red_flags=item.get("has_red_flags", False),
            application_url=j.get("application_url"),
            source=j.get("source")
        ))

    return SearchResponse(
        query=req.query,
        total_returned=len(summaries),
        latency_ms=latency_ms,
        results=summaries
    )


@router.get("/jobs/{job_id}", response_model=JobDetailResponse)
def get_job_detail_endpoint(job_id: str):
    """Fetches full job listing details along with detected trust signals."""
    for j in hybrid_engine.jobs:
        if j["id"] == job_id:
            # Look up trust signals
            signals = []
            if j.get("stipend_type") == "unpaid":
                signals.append(TrustSignalItem(
                    signal_type="unpaid_trap",
                    severity="high",
                    evidence_text="Job requires work commitment with zero guaranteed monthly stipend."
                ))
            if j.get("stipend_type") == "performance_based":
                signals.append(TrustSignalItem(
                    signal_type="performance_only",
                    severity="medium",
                    evidence_text=f"Stipend is performance-based ({j.get('raw_stipend_text')}). Base pay may be ₹0."
                ))
            if j.get("repost_count", 0) > 10:
                signals.append(TrustSignalItem(
                    signal_type="stale_repost",
                    severity="medium",
                    evidence_text=f"Listing reposted {j.get('repost_count')} times over multiple months."
                ))

            return JobDetailResponse(
                id=j["id"],
                company_name=j.get("company_name", "Unknown"),
                title=j["title"],
                description=j["description"],
                location=j["location"],
                work_mode=j["work_mode"],
                raw_stipend_text=j.get("raw_stipend_text", ""),
                min_stipend=j["min_stipend"],
                max_stipend=j["max_stipend"],
                stipend_type=j["stipend_type"],
                skills=j.get("skills", []),
                batch_eligible=j.get("batch_eligible", []),
                repost_count=j.get("repost_count", 0),
                posted_at=j.get("posted_at", ""),
                trust_signals=signals
            )

    raise HTTPException(status_code=404, detail="Job listing not found")


@router.get("/healthz", response_model=HealthResponse)
def health_check():
    """Service health and database status endpoint."""
    db_ok = check_db_health()
    return HealthResponse(
        status="healthy",
        database_connected=db_ok,
        total_jobs_indexed=len(hybrid_engine.jobs),
        embedding_dimension=settings.EMBEDDING_DIM,
        environment=settings.ENV
    )
