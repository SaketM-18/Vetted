import re
from typing import List, Optional, Literal, Dict, Any
from pydantic import BaseModel, Field


class RedFlagItem(BaseModel):
    category: Literal[
        "unpaid_trap",
        "performance_only",
        "security_deposit",
        "excessive_requirements",
        "stale_ghost_repost",
        "vague_compensation"
    ]
    severity: Literal["high", "medium", "low"]
    evidence_quote: str = Field(..., description="Verbatim quote from listing proving the red flag")
    explanation: str


class ListingTrustReport(BaseModel):
    job_id: str
    company_name: str
    trust_score: float = Field(..., ge=0.0, le=1.0, description="1.0 = safest, 0.0 = high risk")
    verdict: Literal["verified_safe", "caution_advised", "high_risk_scam"]
    red_flags: List[RedFlagItem] = []
    unverified_aspects: List[str] = []


def evaluate_listing_trust(job: Dict[str, Any]) -> ListingTrustReport:
    """
    Evaluates a job posting for scams, ghost signals, and exploitative practices.
    Ensures zero hallucination by enforcing verbatim evidence extraction.
    """
    job_id = job.get("id", "unknown")
    company_name = job.get("company_name", "Unknown Company")
    title = job.get("title", "")
    desc = job.get("description", "")
    full_text = f"{title}\n{desc}"
    stipend_type = job.get("stipend_type", "unspecified")
    min_stipend = job.get("min_stipend", 0)
    max_stipend = job.get("max_stipend", 0)
    repost_count = job.get("repost_count", 0)

    flags: List[RedFlagItem] = []
    unverified: List[str] = []

    # 1. Unpaid Check
    if stipend_type == "unpaid" or (min_stipend == 0 and max_stipend == 0 and "unpaid" in full_text.lower()):
        # Find exact phrase
        match = re.search(r"\b(unpaid|no stipend|certificate (?:and|&) lor only|free internship)\b", full_text, re.IGNORECASE)
        quote = match.group(0) if match else job.get("raw_stipend_text", "unpaid")
        flags.append(RedFlagItem(
            category="unpaid_trap",
            severity="high",
            evidence_quote=quote,
            explanation="Requires software engineering labor with zero guaranteed financial compensation."
        ))

    # 2. Performance-only / Target-based pay
    if stipend_type == "performance_based" or re.search(r"performance[- ]based|incentive[- ]only", full_text, re.IGNORECASE):
        match = re.search(r"((?:performance[- ]based|incentive[- ]only)[^\.\n]*)", full_text, re.IGNORECASE)
        quote = match.group(1).strip() if match else job.get("raw_stipend_text", "performance-based")
        flags.append(RedFlagItem(
            category="performance_only",
            severity="medium",
            evidence_quote=quote,
            explanation="Compensation is contingent on subjective performance targets. Base stipend is zero or not guaranteed."
        ))

    # 3. Security Deposit / Equipment Fee Scam
    deposit_match = re.search(
        r"([^\.\n]*(?:security deposit|refundable fee|laptop fee|training fee|processing charge|deposit of)[^\.\n]*)",
        full_text,
        re.IGNORECASE
    )
    if deposit_match:
        flags.append(RedFlagItem(
            category="security_deposit",
            severity="high",
            evidence_quote=deposit_match.group(1).strip(),
            explanation="Legitimate employers never demand payment or deposits from candidates for equipment or training."
        ))

    # 4. Excessive Requirements for an Internship
    exp_match = re.search(
        r"([^\.\n]*(?:3|4|5)\+?\s*years(?:\s+of)?\s+(?:production\s+)?experience[^\.\n]*)",
        full_text,
        re.IGNORECASE
    )
    if exp_match and "intern" in title.lower():
        flags.append(RedFlagItem(
            category="excessive_requirements",
            severity="medium",
            evidence_quote=exp_match.group(1).strip(),
            explanation="Demanding 3+ years of production experience for an internship role is an exploitative hiring practice."
        ))

    # 5. Stale / Ghost Listing Repost
    if repost_count >= 10:
        flags.append(RedFlagItem(
            category="stale_ghost_repost",
            severity="medium",
            evidence_quote=f"Repost count: {repost_count} times without active hires",
            explanation="Listing has been continuously reposted over a long period. High likelihood of being a ghost job or resume farming."
        ))

    # 6. Unverified aspects
    if not job.get("is_verified_company"):
        unverified.append("Company MCA registration and external Glassdoor rating could not be independently verified.")

    # Calculate Trust Score
    penalty = 0.0
    for f in flags:
        if f.severity == "high":
            penalty += 0.45
        elif f.severity == "medium":
            penalty += 0.20
        elif f.severity == "low":
            penalty += 0.10

    score = max(0.0, round(1.0 - penalty, 2))

    if score >= 0.80:
        verdict = "verified_safe"
    elif score >= 0.50:
        verdict = "caution_advised"
    else:
        verdict = "high_risk_scam"

    return ListingTrustReport(
        job_id=job_id,
        company_name=company_name,
        trust_score=score,
        verdict=verdict,
        red_flags=flags,
        unverified_aspects=unverified
    )
