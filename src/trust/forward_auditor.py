import re
import socket
from typing import List, Dict, Any, Optional, Literal
from pydantic import BaseModel, Field
from src.normalizers.stipend import normalize_stipend


class TrapDetail(BaseModel):
    category: Literal[
        "bait_and_switch_stipend",
        "security_deposit_scam",
        "unpaid_probation",
        "fake_nonexistent_domain",
        "free_email_red_flag",
        "unrealistic_intern_experience"
    ]
    severity: Literal["high", "medium", "low"]
    quote: str = Field(..., description="Verbatim text from the message proving the trap")
    explanation: str


class ForwardAuditReport(BaseModel):
    extracted_title: Optional[str] = None
    extracted_company: Optional[str] = None
    extracted_email: Optional[str] = None
    extracted_domain: Optional[str] = None
    domain_resolves: Optional[bool] = None
    risk_score: float = Field(..., ge=0.0, le=1.0, description="0.0 = safe, 1.0 = confirmed scam")
    verdict: Literal["legitimate", "suspicious_caution", "confirmed_trap"]
    detected_traps: List[TrapDetail] = []
    actionable_advice: str


def check_domain_dns(domain: str) -> bool:
    """Verifies whether the extracted domain actually exists and has active DNS records."""
    if not domain or len(domain) < 3 or "." not in domain:
        return False
    try:
        # Standard DNS hostname resolution
        socket.gethostbyname(domain.strip())
        return True
    except (socket.gaierror, socket.herror, Exception):
        return False


def audit_forwarded_job_message(raw_text: str) -> ForwardAuditReport:
    """
    Audits a raw job message forwarded on WhatsApp, Telegram, or placement channels.
    Extracts metadata, performs live DNS checks, and detects fine-print traps.
    """
    if not raw_text or not raw_text.strip():
        return ForwardAuditReport(
            risk_score=1.0,
            verdict="confirmed_trap",
            detected_traps=[],
            actionable_advice="Empty message provided. Cannot audit."
        )

    text = raw_text.strip()
    text_lower = text.lower()
    traps: List[TrapDetail] = []

    # 1. Entity Extraction
    # Email extraction
    email_match = re.search(r"[\w\.-]+@([\w\.-]+\.\w+)", text)
    extracted_email = email_match.group(0) if email_match else None
    extracted_domain = email_match.group(1).lower() if email_match else None

    # Title extraction (common patterns: "Hiring: ...", "Role: ...", "Position: ...", "Internship: ...")
    title_match = re.search(r"(?:hiring|role|position|opening|job title)\s*[:\-]?\s*([^\n\r,]+)", text, re.IGNORECASE)
    extracted_title = title_match.group(1).strip() if title_match else None

    # Company extraction (stop cleanly before next field keyword or newline/comma)
    company_match = re.search(
        r"(?:company|organization|startup|at)\s*[:\-]?\s*([^\n\r,]+?)(?=\s+(?:stipend|location|role|email|note|requirements|apply|contact)\s*[:\-]|[\n\r,]|$)",
        text,
        re.IGNORECASE,
    )
    extracted_company = company_match.group(1).strip() if company_match else None

    # 2. Domain & Email Authenticity Check
    domain_resolves = None
    if extracted_domain:
        FREE_EMAIL_DOMAINS = {"gmail.com", "yahoo.com", "outlook.com", "hotmail.com", "proton.me", "rediffmail.com"}
        if extracted_domain in FREE_EMAIL_DOMAINS:
            traps.append(TrapDetail(
                category="free_email_red_flag",
                severity="medium",
                quote=extracted_email or extracted_domain,
                explanation="Employer uses a free personal email address rather than a verified company domain."
            ))
        else:
            # Check if domain has active DNS records on the internet
            domain_resolves = check_domain_dns(extracted_domain)
            if not domain_resolves:
                traps.append(TrapDetail(
                    category="fake_nonexistent_domain",
                    severity="high",
                    quote=extracted_domain,
                    explanation=f"The domain '{extracted_domain}' does not exist on public DNS. High probability of a fake agency or phishing."
                ))

    # 3. Security Deposit / Assessment / Training Fee / Bond Check
    deposit_match = re.search(
        r"([^\.\n]*(?:security deposit|refundable fee|laptop fee|training fee|registration charge|assessment fee|certification fee|bond of ₹?\d+|fee of ₹?\d+|deposit of ₹?\d+)[^\.\n]*)",
        text,
        re.IGNORECASE
    )
    if deposit_match:
        traps.append(TrapDetail(
            category="security_deposit_scam",
            severity="high",
            quote=deposit_match.group(1).strip(),
            explanation="Demanding payment, laptop security deposits, or assessment/training fees is a direct violation of legitimate hiring practices."
        ))

    # 3b. Brand-impersonation / Suspicious Lookalike Domain Check
    SUSPICIOUS_TLDS = (".xyz", ".site", ".top", ".click", ".biz", ".online")
    if extracted_domain and extracted_company:
        comp_slug = re.sub(r"[^a-z0-9]", "", extracted_company.lower())
        dom_name = extracted_domain.split(".")[0].replace("-", "")
        if extracted_domain.endswith(SUSPICIOUS_TLDS) or (
            comp_slug and len(comp_slug) >= 4 and comp_slug in dom_name and "-" in extracted_domain
        ):
            traps.append(TrapDetail(
                category="fake_nonexistent_domain",
                severity="medium",
                quote=extracted_domain,
                explanation=f"Domain '{extracted_domain}' uses a high-risk TLD or hyphenated lookalike pattern often used in recruitment phishing."
            ))

    # 4. Bait-and-Switch Stipend Discrepancy (Headline vs Body)
    stipend_norm = normalize_stipend(text)
    
    # Check if headline advertises a high number but body mentions unpaid probation
    probation_unpaid = re.search(r"([^\.\n]*(?:unpaid (?:probation|training)|0 stipend during|training without stipend)[^\.\n]*)", text, re.IGNORECASE)
    if probation_unpaid:
        traps.append(TrapDetail(
            category="unpaid_probation",
            severity="high",
            quote=probation_unpaid.group(1).strip(),
            explanation="Requires unpaid full-time labor under the guise of 'training' or 'probation' before any stipend is paid."
        ))

    # Check for performance-only clause despite a fixed headline
    perf_clause = re.search(r"([^\.\n]*(?:based on (?:sales|targets|performance)|commission only)[^\.\n]*)", text, re.IGNORECASE)
    if perf_clause and stipend_norm.min_stipend > 0:
        traps.append(TrapDetail(
            category="bait_and_switch_stipend",
            severity="high",
            quote=perf_clause.group(1).strip(),
            explanation="Bait-and-Switch: Advertises a headline stipend, but payouts are tied to subjective sales or targets with ₹0 base pay."
        ))

    # 5. Excessive Experience Requirements for an Intern
    exp_match = re.search(r"([^\.\n]*(?:2|3|4|5)\+?\s*years(?:\s+of)?\s+experience[^\.\n]*)", text, re.IGNORECASE)
    if exp_match:
        traps.append(TrapDetail(
            category="unrealistic_intern_experience",
            severity="low",
            quote=exp_match.group(1).strip(),
            explanation="Demands multi-year professional experience for an internship role."
        ))

    # Deduplicate traps by (category, quote)
    deduped_traps: List[TrapDetail] = []
    seen_traps = set()
    for t in traps:
        key = (t.category, t.quote.lower())
        if key not in seen_traps:
            seen_traps.add(key)
            deduped_traps.append(t)
    traps = deduped_traps

    # 6. Calculate Risk Score & Verdict
    penalty = 0.0
    for t in traps:
        if t.severity == "high":
            penalty += 0.45
        elif t.severity == "medium":
            penalty += 0.20
        elif t.severity == "low":
            penalty += 0.10

    risk_score = min(1.0, round(penalty, 2))

    if risk_score >= 0.45:
        verdict = "confirmed_trap"
        advice = "DO NOT APPLY. This listing exhibits verified scam patterns (monetary deposit or unpaid labor traps)."
    elif risk_score >= 0.20:
        verdict = "suspicious_caution"
        advice = "Proceed with caution. Free email domain or conditional stipend clauses detected. Clarify terms in writing before committing."
    else:
        verdict = "legitimate"
        advice = "No common predatory clauses detected. Verified company domain and standard compensation structure."

    return ForwardAuditReport(
        extracted_title=extracted_title,
        extracted_company=extracted_company,
        extracted_email=extracted_email,
        extracted_domain=extracted_domain,
        domain_resolves=domain_resolves,
        risk_score=risk_score,
        verdict=verdict,
        detected_traps=traps,
        actionable_advice=advice
    )
