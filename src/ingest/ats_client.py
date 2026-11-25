import html
import logging
import re
import uuid
from typing import List, Dict, Any
import httpx
from src.normalizers.stipend import normalize_stipend

logger = logging.getLogger(__name__)


def clean_html(raw_html: str) -> str:
    """Strips HTML tags and unescapes HTML entities."""
    if not raw_html:
        return ""
    text = re.sub(r"<[^>]+>", " ", raw_html)
    text = html.unescape(text)
    return re.sub(r"\s+", " ", text).strip()


def extract_skills_from_text(text: str) -> List[str]:
    """Extracts common CS programming languages and tools from job text."""
    candidate_skills = [
        "Python", "FastAPI", "Django", "Flask", "Go", "Golang", "Java", "Spring",
        "Node.js", "React", "TypeScript", "JavaScript", "Docker", "Kubernetes",
        "PostgreSQL", "Redis", "Kafka", "AWS", "GCP", "Linux", "Git",
        "REST APIs", "GraphQL", "PyTorch", "TensorFlow", "SQL", "Terraform",
        "Next.js", "Rust", "C++"
    ]
    text_lower = text.lower()
    found = []
    for skill in candidate_skills:
        pattern = r"\b" + re.escape(skill.lower()) + r"\b"
        if re.search(pattern, text_lower):
            found.append(skill)
    return found


def _build_job_record(
    *,
    source: str,
    company_name: str,
    title: str,
    description: str,
    location: str,
    work_mode: str,
    application_url: str,
    posted_at: str,
    raw_salary: str = "",
) -> Dict[str, Any]:
    """Builds a normalized job dictionary compatible with HybridSearchEngine."""
    clean_desc = clean_html(description)[:2500]
    skills = extract_skills_from_text(f"{title} {clean_desc}")

    # Only parse salary from explicit raw_salary or an explicit compensation snippet in clean_desc
    if raw_salary:
        norm_stipend = normalize_stipend(raw_salary)
        raw_stipend_display = norm_stipend.raw_text[:80]
    else:
        sal_m = re.search(r"(?:stipend|salary|compensation)\s*[:\-]\s*([^\.\n]{3,60})", clean_desc, re.IGNORECASE)
        if sal_m:
            norm_stipend = normalize_stipend(sal_m.group(1))
            raw_stipend_display = sal_m.group(1).strip()[:80]
        else:
            norm_stipend = normalize_stipend("")
            raw_stipend_display = "Not disclosed"

    return {
        "id": str(uuid.uuid4()),
        "source": source,
        "company_name": company_name,
        "title": title,
        "description": clean_desc,
        "location": location or "Remote",
        "work_mode": work_mode,
        "raw_stipend_text": raw_stipend_display,
        "min_stipend": norm_stipend.min_stipend,
        "max_stipend": norm_stipend.max_stipend,
        "stipend_type": norm_stipend.stipend_type,
        "skills": skills,
        "batch_eligible": [2024, 2025, 2026],
        "repost_count": 0,
        "posted_at": posted_at,
        "application_url": application_url,
    }


class PublicATSClient:
    """
    Client for legal, rate-limit-safe ingestion from official public ATS endpoints
    and free public job APIs (Greenhouse, Lever, Ashby, Remotive, Arbeitnow, RemoteOK).
    """

    def __init__(self, timeout: float = 12.0):
        self.timeout = timeout
        self.headers = {"User-Agent": "VettedJobSearch/1.0 (public-ats-aggregator)"}

    def fetch_greenhouse_jobs(self, board_token: str) -> List[Dict[str, Any]]:
        """Fetches live jobs from public Greenhouse API."""
        url = f"https://boards-api.greenhouse.io/v1/boards/{board_token}/jobs?content=true"
        jobs: List[Dict[str, Any]] = []
        try:
            with httpx.Client(timeout=self.timeout, headers=self.headers) as client:
                resp = client.get(url)
                if resp.status_code != 200:
                    return jobs
                for rj in resp.json().get("jobs", []):
                    title = rj.get("title", "")
                    content = rj.get("content", "")
                    loc = (rj.get("location") or {}).get("name", "Remote")
                    work_mode = "remote" if "remote" in loc.lower() else "onsite"
                    jobs.append(_build_job_record(
                        source=f"greenhouse:{board_token}",
                        company_name=board_token.title(),
                        title=title,
                        description=content,
                        location=loc,
                        work_mode=work_mode,
                        application_url=rj.get("absolute_url", ""),
                        posted_at=rj.get("updated_at", ""),
                    ))
        except Exception as e:
            logger.warning(f"Greenhouse fetch failed for {board_token}: {e}")
        return jobs

    def fetch_lever_jobs(self, board_token: str) -> List[Dict[str, Any]]:
        """Fetches live jobs from public Lever API."""
        url = f"https://api.lever.co/v0/postings/{board_token}?mode=json"
        jobs: List[Dict[str, Any]] = []
        try:
            with httpx.Client(timeout=self.timeout, headers=self.headers) as client:
                resp = client.get(url)
                if resp.status_code != 200:
                    return jobs
                for rj in resp.json():
                    title = rj.get("text", "")
                    desc = rj.get("descriptionPlain", "") or rj.get("description", "")
                    cats = rj.get("categories") or {}
                    loc = cats.get("location", "Remote")
                    work_mode = (
                        "remote"
                        if "remote" in loc.lower() or cats.get("workplaceType") == "remote"
                        else "onsite"
                    )
                    jobs.append(_build_job_record(
                        source=f"lever:{board_token}",
                        company_name=board_token.title(),
                        title=title,
                        description=desc,
                        location=loc,
                        work_mode=work_mode,
                        application_url=rj.get("hostedUrl", ""),
                        posted_at=str(rj.get("createdAt", "")),
                    ))
        except Exception as e:
            logger.warning(f"Lever fetch failed for {board_token}: {e}")
        return jobs

    def fetch_ashby_jobs(self, board_token: str) -> List[Dict[str, Any]]:
        """Fetches live jobs from public Ashby API."""
        url = f"https://api.ashbyhq.com/posting-api/job-board/{board_token}"
        jobs: List[Dict[str, Any]] = []
        try:
            with httpx.Client(timeout=self.timeout, headers=self.headers) as client:
                resp = client.get(url)
                if resp.status_code != 200:
                    return jobs
                for rj in resp.json().get("jobs", []):
                    title = rj.get("title", "")
                    desc = rj.get("descriptionPlain", "") or rj.get("descriptionHtml", "")
                    loc = rj.get("location", "Remote")
                    is_remote = rj.get("isRemote", False) or "remote" in loc.lower()
                    jobs.append(_build_job_record(
                        source=f"ashby:{board_token}",
                        company_name=board_token.title(),
                        title=title,
                        description=desc,
                        location=loc,
                        work_mode="remote" if is_remote else "onsite",
                        application_url=rj.get("jobUrl", ""),
                        posted_at=rj.get("publishedAt", ""),
                    ))
        except Exception as e:
            logger.warning(f"Ashby fetch failed for {board_token}: {e}")
        return jobs

    def fetch_remotive_jobs(self, limit: int = 100) -> List[Dict[str, Any]]:
        """Fetches live software dev jobs from Remotive's public API."""
        url = "https://remotive.com/api/remote-jobs?category=software-dev"
        jobs: List[Dict[str, Any]] = []
        try:
            with httpx.Client(timeout=self.timeout, headers=self.headers) as client:
                resp = client.get(url)
                if resp.status_code != 200:
                    return jobs
                for rj in resp.json().get("jobs", [])[:limit]:
                    jobs.append(_build_job_record(
                        source="remotive",
                        company_name=rj.get("company_name", "Unknown"),
                        title=rj.get("title", ""),
                        description=rj.get("description", ""),
                        location=rj.get("candidate_required_location", "Remote"),
                        work_mode="remote",
                        application_url=rj.get("url", ""),
                        posted_at=rj.get("publication_date", ""),
                        raw_salary=rj.get("salary", "") or "",
                    ))
        except Exception as e:
            logger.warning(f"Remotive fetch failed: {e}")
        return jobs

    def fetch_arbeitnow_jobs(self, pages: int = 2) -> List[Dict[str, Any]]:
        """Fetches live tech jobs from Arbeitnow's public JSON API."""
        jobs: List[Dict[str, Any]] = []
        try:
            with httpx.Client(timeout=self.timeout, headers=self.headers) as client:
                for page in range(1, pages + 1):
                    resp = client.get(f"https://www.arbeitnow.com/api/job-board-api?page={page}")
                    if resp.status_code != 200:
                        break
                    for rj in resp.json().get("data", []):
                        is_remote = bool(rj.get("remote", False))
                        jobs.append(_build_job_record(
                            source="arbeitnow",
                            company_name=rj.get("company_name", "Unknown"),
                            title=rj.get("title", ""),
                            description=rj.get("description", ""),
                            location=rj.get("location", "Remote" if is_remote else "Hybrid"),
                            work_mode="remote" if is_remote else "onsite",
                            application_url=rj.get("url", ""),
                            posted_at=str(rj.get("created_at", "")),
                        ))
        except Exception as e:
            logger.warning(f"Arbeitnow fetch failed: {e}")
        return jobs


# Global client instance
ats_client = PublicATSClient()
