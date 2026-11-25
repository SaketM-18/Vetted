from typing import List, Optional, Literal, Dict, Any
from pydantic import BaseModel, Field


class SearchRequest(BaseModel):
    query: str = Field(..., description="Job role, tech stack, or semantic description")
    min_stipend: int = Field(default=0, ge=0, description="Minimum monthly stipend in INR")
    location: Optional[str] = Field(default=None, description="Preferred city e.g. Bengaluru, Gurugram, or Remote")
    work_mode: Optional[Literal["remote", "hybrid", "onsite"]] = Field(default=None, description="Work mode filter")
    exclude_unpaid: bool = Field(default=False, description="Strictly exclude unpaid internships")
    limit: int = Field(default=10, ge=1, le=50, description="Number of results to return")


class JobSummary(BaseModel):
    id: str
    company_name: str
    title: str
    location: str
    work_mode: str
    min_stipend: int
    max_stipend: int
    stipend_type: str
    skills: List[str]
    repost_count: int
    posted_at: str
    rrf_score: float
    bm25_rank: Optional[int] = None
    vector_rank: Optional[int] = None
    has_red_flags: bool = False
    application_url: Optional[str] = None
    source: Optional[str] = None
    match_reason: Optional[str] = None


class SearchResponse(BaseModel):
    query: str
    total_returned: int
    latency_ms: float
    results: List[JobSummary]


class TrustSignalItem(BaseModel):
    signal_type: str
    severity: Literal["low", "medium", "high"]
    evidence_text: str


class JobDetailResponse(BaseModel):
    id: str
    company_name: str
    title: str
    description: str
    location: str
    work_mode: str
    raw_stipend_text: str
    min_stipend: int
    max_stipend: int
    stipend_type: str
    skills: List[str]
    batch_eligible: List[int]
    repost_count: int
    posted_at: str
    trust_signals: List[TrustSignalItem] = []


class ChatRequest(BaseModel):
    session_id: str = Field(..., description="Unique conversational session identifier")
    message: str = Field(..., description="User message or query")
    resume_text: Optional[str] = Field(default=None, description="Optional resume snippet or profile text")
    location: Optional[str] = Field(default=None, description="Preferred location filter (e.g. India, Bengaluru, Remote, All)")


class ChatResponse(BaseModel):
    session_id: str
    reply: str
    suggested_actions: List[str] = []
    referenced_jobs: List[JobSummary] = []
    trust_alert: Optional[str] = None


class HealthResponse(BaseModel):
    status: str
    database_connected: bool
    total_jobs_indexed: int
    embedding_dimension: int
    environment: str


class AuditForwardRequest(BaseModel):
    raw_text: str = Field(..., description="Raw unstructured text from WhatsApp or Telegram forward")


class PredictCallbackRequest(BaseModel):
    job_id: str = Field(..., description="Target job UUID")
    resume_text: str = Field(..., description="Candidate resume text or project breakdown")
    candidate_grad_year: Optional[int] = Field(default=None, description="Graduation batch year e.g. 2025")
    candidate_location: Optional[str] = Field(default=None, description="Candidate current city")


class AtsIngestRequest(BaseModel):
    source: Literal["greenhouse", "lever", "ashby"] = Field(..., description="Target ATS platform")
    board_token: str = Field(..., description="Company public board token (e.g. 'postman', 'linear', 'spotify')")


class VerifyRequest(BaseModel):
    raw_input: str = Field(..., description="Forwarded job message, JD text, or company + role")
    session_id: Optional[str] = Field(default=None, description="Optional session ID for audit history")
    live_lookup: bool = Field(default=True, description="Whether to fetch live website, ATS, and GitHub evidence")

