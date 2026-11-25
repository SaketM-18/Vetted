import logging
from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field

from src.llm.client import generate_structured, has_llm_configured

logger = logging.getLogger(__name__)


class SemanticJobMatch(BaseModel):
    job_id: str
    fit_reason: str = Field(..., description="1-sentence explanation of why this job genuinely fits the user's intent")


class SemanticRerankResult(BaseModel):
    matches: List[SemanticJobMatch] = []
    no_match_explanation: Optional[str] = Field(
        default=None,
        description="If no candidate genuinely fits the role/seniority/domain requested, explain honestly why."
    )


RERANK_SYSTEM_PROMPT = """You are a strict, honest technical career matching judge.
Given a user's search request and a list of candidate jobs, READ each job's title, company, location, and description to decide if it GENUINELY matches the user's intent.

Rules:
1. Understand seniority & role type: If the user asks for an 'internship', NEVER include 'Senior', 'Staff', 'Lead', 'Manager', 'Assistant Manager', or 'Director' roles. Only include genuine internships, trainees, apprentices, or explicit entry-level/new-grad roles if appropriate.
2. Understand domain deeply:
   - If the user asks for 'business management' (or 'business'), include strategy, founders associate, business operations, business controller, corporate finance, product management, sales/growth, or general management internships. NEVER include 'IT Operations', 'Information Security', 'Software Engineer', 'Data Science', 'Product Designer', or 'Internal Audit' just because keywords overlap.
   - If the user asks for a technical role, match the engineering/data/design specialization accurately.
3. Understand location/work mode: Respect the user's city or remote constraint.
4. Rank matches strictly from most relevant to least relevant. For each genuine match, write a concise 1-sentence fit_reason grounded in the job text.
5. If NONE of the candidates genuinely fit what the user asked for, return matches=[] and provide a clear, honest no_match_explanation.
"""


def semantic_rerank_jobs(
    user_query: str,
    candidates: List[Dict[str, Any]],
    location_filter: Optional[str] = None,
    max_results: int = 6,
) -> Optional[SemanticRerankResult]:
    """
    Uses the configured LLM to semantically evaluate and rerank retrieved candidates.
    Returns None if no LLM is configured or if the call fails.
    """
    if not has_llm_configured() or not candidates:
        return None

    # Format compact candidate summaries for the LLM judge
    cand_blocks = []
    valid_ids = set()
    for c in candidates[:25]:
        jid = c["id"]
        valid_ids.add(jid)
        desc_snippet = (c.get("description") or "")[:280].replace("\n", " ")
        skills = ", ".join(c.get("skills") or [])
        cand_blocks.append(
            f"- ID: {jid}\n"
            f"  Title: {c.get('title')} | Company: {c.get('company_name')}\n"
            f"  Location: {c.get('location')} ({c.get('work_mode')}) | Skills: {skills}\n"
            f"  Summary: {desc_snippet}"
        )

    user_prompt = (
        f"User Request: \"{user_query}\"\n"
        f"Active Location Filter: {location_filter or 'None'}\n\n"
        f"Candidate Jobs:\n" + "\n".join(cand_blocks)
    )

    result = generate_structured(RERANK_SYSTEM_PROMPT, user_prompt, SemanticRerankResult)
    if result is None:
        return None

    # Filter out any hallucinated IDs not in candidates
    result.matches = [m for m in result.matches if m.job_id in valid_ids][:max_results]
    return result
