import html
import logging
import re
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, Any, List, Optional
import httpx

from src.ingest.ats_client import ats_client

logger = logging.getLogger(__name__)


def _strip_html_full(raw_html: str) -> str:
    """Removes script/style blocks and HTML tags, returning clean readable text."""
    if not raw_html:
        return ""
    cleaned = re.sub(r"<(script|style|noscript)[^>]*>.*?</\1>", " ", raw_html, flags=re.DOTALL | re.IGNORECASE)
    cleaned = re.sub(r"<[^>]+>", " ", cleaned)
    cleaned = html.unescape(cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def chunk_text(text: str, chunk_size: int = 500, overlap: int = 80) -> List[str]:
    """Splits text into overlapping character chunks for RAG indexing."""
    if not text or not text.strip():
        return []
    text = text.strip()
    if len(text) <= chunk_size:
        return [text]

    chunks: List[str] = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end].strip())
        if end >= len(text):
            break
        start = max(start + 1, end - overlap)
    return chunks


def fetch_company_website(domain: Optional[str], timeout: float = 5.0) -> Dict[str, Any]:
    """Fetches and extracts clean text from the company's live website."""
    if not domain:
        return {"ok": False, "url": None, "text": ""}

    headers = {"User-Agent": "VettedVerifier/1.0"}
    urls_to_try = [f"https://{domain}", f"https://{domain}/careers"]
    collected_parts: List[str] = []
    final_url: Optional[str] = None

    try:
        with httpx.Client(timeout=timeout, follow_redirects=True, headers=headers) as client:
            for url in urls_to_try:
                try:
                    resp = client.get(url)
                    if resp.status_code == 200 and "text/html" in resp.headers.get("content-type", ""):
                        text = _strip_html_full(resp.text)[:3000]
                        if len(text) > 80:
                            collected_parts.append(text)
                            final_url = final_url or str(resp.url)
                except Exception:
                    continue
    except Exception as e:
        logger.debug(f"Website fetch failed for {domain}: {e}")

    if collected_parts:
        return {"ok": True, "url": final_url or f"https://{domain}", "text": " ".join(collected_parts)}
    return {"ok": False, "url": f"https://{domain}", "text": ""}


def fetch_github_org_evidence(company_slug: str, timeout: float = 5.0) -> Dict[str, Any]:
    """Fetches public repository metadata from GitHub to verify engineering activity."""
    if not company_slug:
        return {"ok": False, "url": None, "text": ""}

    headers = {"User-Agent": "VettedVerifier/1.0", "Accept": "application/vnd.github+json"}
    endpoints = [
        f"https://api.github.com/orgs/{company_slug}/repos?sort=updated&per_page=8",
        f"https://api.github.com/users/{company_slug}/repos?sort=updated&per_page=8",
    ]
    try:
        with httpx.Client(timeout=timeout, headers=headers) as client:
            for url in endpoints:
                resp = client.get(url)
                if resp.status_code == 200:
                    repos = resp.json()
                    if isinstance(repos, list) and len(repos) > 0:
                        summaries = []
                        for r in repos[:8]:
                            lang = r.get("language") or "Unknown"
                            stars = r.get("stargazers_count", 0)
                            desc = r.get("description") or ""
                            summaries.append(f"{r.get('name')} ({lang}, {stars} stars): {desc}")
                        return {
                            "ok": True,
                            "url": f"https://github.com/{company_slug}",
                            "text": f"Public GitHub repos for {company_slug}: " + " | ".join(summaries),
                        }
    except Exception as e:
        logger.debug(f"GitHub fetch failed for {company_slug}: {e}")

    return {"ok": False, "url": None, "text": ""}


def fetch_official_ats_evidence(company_slug: str, role_title: Optional[str] = None) -> Dict[str, Any]:
    """Cross-checks Greenhouse, Lever, and Ashby public boards for open roles."""
    if not company_slug:
        return {"ok": False, "ats_source": None, "role_matched": False, "url": None, "text": ""}

    for source_name, fetcher, base_url in [
        ("greenhouse", ats_client.fetch_greenhouse_jobs, f"https://boards.greenhouse.io/{company_slug}"),
        ("lever", ats_client.fetch_lever_jobs, f"https://jobs.lever.co/{company_slug}"),
        ("ashby", ats_client.fetch_ashby_jobs, f"https://jobs.ashbyhq.com/{company_slug}"),
    ]:
        jobs = fetcher(company_slug)
        if jobs:
            titles = [j.get("title", "") for j in jobs]
            role_matched = False
            if role_title:
                rt_tokens = {t for t in re.findall(r"[a-z0-9]+", role_title.lower()) if len(t) > 2}
                for t in titles:
                    t_tokens = set(re.findall(r"[a-z0-9]+", t.lower()))
                    if rt_tokens and len(rt_tokens.intersection(t_tokens)) >= max(1, len(rt_tokens) // 2):
                        role_matched = True
                        break
            sample_str = "; ".join(titles[:12])
            return {
                "ok": True,
                "ats_source": source_name,
                "role_matched": role_matched,
                "url": base_url,
                "text": f"Official {source_name.title()} ATS board has {len(jobs)} open roles. Sample titles: {sample_str}",
            }

    return {"ok": False, "ats_source": None, "role_matched": False, "url": None, "text": ""}


def gather_live_evidence(
    company_name: Optional[str],
    domain: Optional[str],
    role_title: Optional[str],
    listing_text: str,
    live_lookup: bool = True,
) -> Dict[str, Any]:
    """
    Concurrently gathers live evidence from website, official ATS, and GitHub org,
    then chunks all sources for RAG indexing.
    """
    slug = re.sub(r"[^a-z0-9]", "", (company_name or "").lower())
    if not slug and domain:
        slug = re.sub(r"[^a-z0-9]", "", domain.split(".")[0].lower())

    website_res = {"ok": False, "url": None, "text": ""}
    github_res = {"ok": False, "url": None, "text": ""}
    ats_res = {"ok": False, "ats_source": None, "role_matched": False, "url": None, "text": ""}

    if live_lookup and (domain or slug):
        with ThreadPoolExecutor(max_workers=3) as pool:
            f_web = pool.submit(fetch_company_website, domain)
            f_gh = pool.submit(fetch_github_org_evidence, slug)
            f_ats = pool.submit(fetch_official_ats_evidence, slug, role_title)
            try:
                website_res = f_web.result(timeout=7)
            except Exception:
                pass
            try:
                github_res = f_gh.result(timeout=7)
            except Exception:
                pass
            try:
                ats_res = f_ats.result(timeout=12)
            except Exception:
                pass

    chunks: List[Dict[str, Any]] = []
    sources_spec = [
        ("listing_text", None, listing_text),
        ("website", website_res.get("url"), website_res.get("text", "")),
        ("ats_board", ats_res.get("url"), ats_res.get("text", "")),
        ("github_org", github_res.get("url"), github_res.get("text", "")),
    ]

    for source_type, source_url, raw_text in sources_spec:
        for idx, ch in enumerate(chunk_text(raw_text)):
            chunks.append({
                "source_type": source_type,
                "source_url": source_url,
                "chunk_index": idx,
                "content": ch,
            })

    return {
        "chunks": chunks,
        "website": website_res,
        "github": github_res,
        "ats": ats_res,
    }
