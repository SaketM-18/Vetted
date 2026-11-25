import json
import logging
import uuid
from typing import List, Optional, Literal, Dict, Any
from pydantic import BaseModel, Field

from src.db.connection import check_db_health, get_db_connection
from src.llm.client import generate_structured, has_llm_configured
from src.rag.fetcher import gather_live_evidence
from src.rag.store import evidence_store
from src.trust.forward_auditor import audit_forwarded_job_message, TrapDetail

logger = logging.getLogger(__name__)


class EvidenceCitation(BaseModel):
    claim: str
    source_type: Literal["website", "ats_board", "github_org", "listing_text"]
    source_url: Optional[str] = None
    quote: str


class LLMVerificationSynthesis(BaseModel):
    verdict: Literal["verified_legitimate", "caution_advised", "high_risk_trap", "insufficient_evidence"]
    summary: str
    additional_red_flags: List[TrapDetail] = []
    citations: List[EvidenceCitation] = []
    unverified_claims: List[str] = []


class CompanyVerificationReport(BaseModel):
    company_name: str
    role_title: Optional[str] = None
    domain: Optional[str] = None
    verdict: Literal["verified_legitimate", "caution_advised", "high_risk_trap", "insufficient_evidence"]
    ats_status: Literal["confirmed_open", "board_found_role_missing", "could_not_verify"]
    github_status: Literal["active_engineering", "could_not_verify"]
    website_status: Literal["active_product_site", "unreachable_or_parked", "could_not_verify"]
    red_flags: List[TrapDetail] = []
    citations: List[EvidenceCitation] = []
    unverified_claims: List[str] = []
    summary: str
    used_llm: bool = False


VERIFIER_SYSTEM_PROMPT = """You are Vetted, a strict due-diligence agent verifying internship listings and WhatsApp forwards.
Rules:
1. Ground EVERY claim strictly in the provided retrieved evidence chunks. Never invent company facts, funding, or ratings.
2. Quote verbatim snippets from the chunks in your citations.
3. If an external source (ATS, GitHub, Website) is missing or empty, explicitly add it to unverified_claims as 'Could not verify ...'.
4. Flag any predatory terms: unpaid probation, laptop/security/assessment fees, bonds, fake/lookalike domains, or target-only commission.
"""


def _save_audit_to_db(session_id: Optional[str], raw_input: str, report: CompanyVerificationReport) -> None:
    if not check_db_health():
        return
    try:
        with get_db_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO verification_audits (id, session_id, raw_input, company_name, verdict, report_json)
                    VALUES (%s, %s, %s, %s, %s, %s);
                    """,
                    (
                        str(uuid.uuid4()),
                        session_id,
                        raw_input[:4000],
                        report.company_name,
                        report.verdict,
                        json.dumps(report.model_dump()),
                    ),
                )
            conn.commit()
    except Exception as e:
        logger.warning(f"Failed to persist verification audit: {e}")


def verify_company_and_listing(
    raw_input: str,
    session_id: Optional[str] = None,
    live_lookup: bool = True,
) -> CompanyVerificationReport:
    """
    Runs end-to-end multi-source RAG verification on any job posting, company name, or WhatsApp forward:
    1. Extracts entities, domain DNS, and deterministic trap clauses.
    2. Fetches live website, official ATS board, and public GitHub org evidence.
    3. Indexes & retrieves chunks via pgvector (or local TF-IDF fallback).
    4. Synthesizes a cited, non-hallucinated report via LLM (or grounded fallback).
    """
    forward_audit = audit_forwarded_job_message(raw_input)
    company_name = forward_audit.extracted_company or (
        forward_audit.extracted_domain.split(".")[0].title()
        if forward_audit.extracted_domain
        else "Unknown Company"
    )
    role_title = forward_audit.extracted_title
    domain = forward_audit.extracted_domain

    # Avoid crawling personal email domains like gmail.com
    free_domains = {"gmail.com", "yahoo.com", "outlook.com", "hotmail.com", "proton.me", "rediffmail.com"}
    crawl_domain = None if (domain in free_domains) else domain

    # If user just typed a company name (no email), infer likely .com / .io only via slug for ATS & GitHub
    evidence = gather_live_evidence(
        company_name=company_name if company_name != "Unknown Company" else None,
        domain=crawl_domain,
        role_title=role_title,
        listing_text=raw_input,
        live_lookup=live_lookup,
    )

    ats_info = evidence["ats"]
    gh_info = evidence["github"]
    web_info = evidence["website"]

    evidence_store.upsert_evidence(
        company_name=company_name,
        domain=crawl_domain,
        github_org=company_name.lower() if gh_info["ok"] else None,
        ats_source=ats_info.get("ats_source"),
        chunks=evidence["chunks"],
    )

    retrieved = evidence_store.retrieve(
        company_name=company_name,
        query=f"{company_name} {role_title or ''} engineering stipend probation deposit",
        top_k=6,
    )

    # Determine deterministic source statuses
    if ats_info["ok"]:
        ats_status = "confirmed_open" if ats_info["role_matched"] else "board_found_role_missing"
    else:
        ats_status = "could_not_verify"

    github_status = "active_engineering" if gh_info["ok"] else "could_not_verify"

    if web_info["ok"]:
        website_status = "active_product_site"
    elif crawl_domain and forward_audit.domain_resolves is False:
        website_status = "unreachable_or_parked"
    else:
        website_status = "could_not_verify"

    # Build base unverified list honestly
    unverified: List[str] = []
    if ats_status == "could_not_verify":
        unverified.append("Could not verify an official Greenhouse, Lever, or Ashby ATS board for this company.")
    elif ats_status == "board_found_role_missing":
        unverified.append(f"Official {ats_info['ats_source']} board exists, but this exact role title was not found on it.")
    if github_status == "could_not_verify":
        unverified.append("Could not verify an active public GitHub engineering organization.")
    if website_status == "could_not_verify":
        unverified.append("Could not verify an official company product website.")

    # Build grounded citations from retrieved chunks
    citations: List[EvidenceCitation] = []
    for ch in retrieved:
        if ch["source_type"] in {"website", "ats_board", "github_org"}:
            citations.append(EvidenceCitation(
                claim=f"Retrieved {ch['source_type'].replace('_', ' ')} evidence",
                source_type=ch["source_type"],
                source_url=ch.get("source_url"),
                quote=ch["content"][:220],
            ))

    red_flags = list(forward_audit.detected_traps)
    used_llm = False
    summary = forward_audit.actionable_advice
    verdict: Literal["verified_legitimate", "caution_advised", "high_risk_trap", "insufficient_evidence"]

    # Optional real LLM synthesis over retrieved RAG chunks
    if has_llm_configured() and retrieved:
        chunks_text = "\n\n".join(
            f"[{c['source_type']}] (url={c.get('source_url') or 'input'}): {c['content']}"
            for c in retrieved
        )
        user_prompt = (
            f"Company: {company_name}\nRole: {role_title or 'Unspecified'}\n"
            f"ATS Status: {ats_status}\nGitHub Status: {github_status}\nWebsite Status: {website_status}\n"
            f"Deterministic Flags: {[f.model_dump() for f in red_flags]}\n\n"
            f"Retrieved Evidence Chunks:\n{chunks_text}"
        )
        llm_res = generate_structured(VERIFIER_SYSTEM_PROMPT, user_prompt, LLMVerificationSynthesis)
        if llm_res is not None:
            used_llm = True
            verdict = llm_res.verdict
            summary = llm_res.summary
            # Merge any new LLM-discovered traps without duplicating quotes
            existing_quotes = {rf.quote.lower() for rf in red_flags}
            for extra in llm_res.additional_red_flags:
                if extra.quote.lower() not in existing_quotes and extra.quote.lower() in raw_input.lower():
                    red_flags.append(extra)
            if llm_res.citations:
                citations = llm_res.citations
            if llm_res.unverified_claims:
                unverified = llm_res.unverified_claims

    if not used_llm:
        has_high_trap = any(f.severity == "high" for f in red_flags)
        if has_high_trap or forward_audit.verdict == "confirmed_trap":
            verdict = "high_risk_trap"
            summary = f"High-risk trap detected for {company_name}: {len(red_flags)} red flag(s) found directly in listing text."
        elif red_flags or website_status == "unreachable_or_parked":
            verdict = "caution_advised"
            summary = f"Caution advised for {company_name}. Review the flagged clauses and unverified company footprint before applying."
        elif ats_status == "confirmed_open" or (website_status == "active_product_site" and github_status == "active_engineering"):
            verdict = "verified_legitimate"
            summary = f"{company_name} shows verified live footprint ({ats_status.replace('_', ' ')}, {website_status.replace('_', ' ')}) with zero predatory clauses."
        elif website_status == "active_product_site" or ats_status == "board_found_role_missing":
            verdict = "caution_advised"
            summary = f"Found live web/ATS presence for {company_name}, but could not confirm all aspects of this specific role."
        else:
            verdict = "insufficient_evidence"
            summary = f"Couldn't verify {company_name}: no official website, ATS board, or GitHub engineering footprint could be confirmed."

    report = CompanyVerificationReport(
        company_name=company_name,
        role_title=role_title,
        domain=crawl_domain or domain,
        verdict=verdict,
        ats_status=ats_status,
        github_status=github_status,
        website_status=website_status,
        red_flags=red_flags,
        citations=citations,
        unverified_claims=unverified,
        summary=summary,
        used_llm=used_llm,
    )
    _save_audit_to_db(session_id, raw_input, report)
    return report
