import logging
from typing import Literal, Optional
from pydantic import BaseModel, Field

from src.llm.client import generate_structured, has_llm_configured

logger = logging.getLogger(__name__)


class ParsedUserIntent(BaseModel):
    intent: Literal["verify", "search", "trust_check", "fit_check"] = Field(
        default="search",
        description=(
            "'verify' if the user is asking to verify a company, WhatsApp/Telegram forward, or pasted job text; "
            "'trust_check' if checking red flags on an already-listed job ID; "
            "'fit_check' if evaluating their resume against a job; "
            "'search' if looking for jobs/internships."
        ),
    )
    clean_query: str = Field(
        default="",
        description="Core role, domain, and skill keywords for search (stripped of filler words and location/stipend constraints).",
    )
    location: Optional[str] = Field(
        default=None,
        description="Explicit city/country requested (normalize Bangalore/blore/blr -> Bengaluru, Gurgaon -> Gurugram), or null if unspecified.",
    )
    work_mode: Optional[Literal["remote", "hybrid", "onsite"]] = Field(
        default=None,
        description="Explicit work mode if requested, else null.",
    )
    min_stipend: int = Field(
        default=0,
        description="Minimum monthly stipend in INR if requested (e.g. '25k' -> 25000), else 0.",
    )
    intern_only: bool = Field(
        default=False,
        description="True if the user specifically asks for an internship, intern, trainee, or apprentice role.",
    )
    exclude_unpaid: bool = Field(
        default=False,
        description="True if the user asks for paid roles or explicitly excludes unpaid roles.",
    )


INTENT_SYSTEM_PROMPT = """You are a fast, precise intent & query parser for Vetted, a career verification and internship search agent.
Analyze the user's message and extract structured intent and search filters.

Rules:
- If the user pastes a job forward, asks "is <company> legit/real/scam?", or asks to verify a company/link/domain, set intent='verify'.
- If the user asks to check red flags or trust on a specific listing UUID, set intent='trust_check'.
- If the user asks to evaluate their resume or callback odds, set intent='fit_check'.
- Otherwise set intent='search'.
- For clean_query, keep the domain, role, and skills (e.g. "business management", "Python FastAPI backend", "machine learning").
- Normalize Indian city abbreviations: "blore", "blr", "bangalore" -> "Bengaluru"; "gurgaon" -> "Gurugram".
"""


def parse_intent_with_llm(message: str) -> Optional[ParsedUserIntent]:
    """Uses the configured LLM to parse user intent & search constraints, or returns None if unavailable."""
    if not has_llm_configured() or not message or len(message.strip()) < 3:
        return None
    # Fast-path: very long pasted job forwards with stipend/deposit/email are unambiguously verification
    if len(message) > 220 and any(k in message.lower() for k in ["stipend", "deposit", "hiring", "@", "http", "whatsapp"]):
        return ParsedUserIntent(intent="verify")
    try:
        return generate_structured(
            INTENT_SYSTEM_PROMPT,
            f"User message: {message[:600]}",
            ParsedUserIntent,
        )
    except Exception as e:
        logger.warning(f"LLM intent parse failed: {e}")
        return None
