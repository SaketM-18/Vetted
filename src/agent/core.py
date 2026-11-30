import json
import logging
import re
from typing import Dict, Any, List, Optional
from concurrent.futures import ThreadPoolExecutor
from src.config import settings
from src.ingest.ats_client import ats_client
from src.search.hybrid import hybrid_engine
from src.search.semantic_reranker import semantic_rerank_jobs
from src.agent.tools import (
    tool_search_jobs,
    tool_get_job_details,
    tool_check_employer_trust,
    tool_evaluate_applicant_fit,
    tool_audit_forwarded_job,
    tool_predict_callback_and_gaps,
    tool_verify_company_and_listing,
    AGENT_TOOLS_METADATA
)
from src.agent.memory import add_message, get_messages
from src.api.schemas import ChatResponse, JobSummary

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are Elip's Two-Way Trust & Job Search Career Agent.
Your mission is to help Indian CS students find legitimate tech internships while protecting both sides of the marketplace:

1. PROTECT THE CANDIDATE (Listing Integrity):
   - Actively check for predatory patterns: unpaid labor disguised as internships, performance-only/commission pay, security deposits, and ghost reposts.
   - Always cite exact verbatim quotes when warning about a listing. Never invent or assume facts. If information is missing, state "could not be verified".

2. PROTECT THE EMPLOYER (Applicant Integrity / Pay-on-Hire Protection):
   - When the user shares resume text or project details, verify whether their claimed skills are backed by actual project evidence or if they are merely keyword-stuffed.
   - Provide constructive gap analysis to prevent spam applications, as Elip only earns revenue when a candidate successfully gets hired.

Maintain a professional, encouraging, and direct tone. Always prioritize actionable, high-signal advice.
"""


# Session search state for multi-turn filter persistence
_SESSION_SEARCH_STATE: Dict[str, Dict[str, Any]] = {}

CITY_PATTERNS = {
    "Bengaluru": r"\b(?:bangalore|bengaluru|blr)\b",
    "Gurugram": r"\b(?:gurgaon|gurugram)\b",
    "Hyderabad": r"\b(?:hyderabad|hyd)\b",
    "Pune": r"\bpune\b",
    "Mumbai": r"\bmumbai\b",
    "Noida": r"\bnoida\b",
    "Delhi": r"\b(?:delhi|ncr)\b",
    "Chennai": r"\bchennai\b",
}

FILLER_WORDS = {
    "find", "show", "me", "give", "list", "get", "search", "looking", "for",
    "internships", "internship", "intern", "roles", "role", "jobs", "job",
    "openings", "opening", "paying", "pay", "stipend", "at", "least", "min",
    "minimum", "above", "over", "more", "than", "only", "ones", "one", "in",
    "with", "and", "or", "the", "a", "an", "are", "there", "any", "please",
    "what", "about", "how", "without", "exclude", "no", "paid", "unpaid",
    "traps", "trap", "per", "month", "pm", "mo", "remote", "hybrid", "onsite",
    "wfh", "bangalore", "bengaluru", "blr", "gurgaon", "gurugram", "hyderabad",
    "hyd", "pune", "mumbai", "noida", "delhi", "ncr", "chennai"
}


def parse_search_intent(message: str, session_id: str) -> Dict[str, Any]:
    """Extracts structured search constraints and merges with prior turn state."""
    text_lower = message.lower()
    prev = _SESSION_SEARCH_STATE.get(session_id, {})

    # Extract location
    location = None
    for city, pat in CITY_PATTERNS.items():
        if re.search(pat, text_lower):
            location = city
            break

    # Extract work_mode
    work_mode = None
    if re.search(r"\b(?:remote|wfh|work from home)\b", text_lower):
        work_mode = "remote"
    elif re.search(r"\bhybrid\b", text_lower):
        work_mode = "hybrid"
    elif re.search(r"\b(?:onsite|on-site|in-office|office)\b", text_lower):
        work_mode = "onsite"

    # Extract min_stipend
    min_stipend = None
    lpa_m = re.search(r"(\d+(?:\.\d+)?)\s*lpa\b", text_lower)
    k_m = re.search(r"(\d+)\s*k\b", text_lower)
    num_m = re.search(r"\b(\d{4,6})\b", text_lower)
    if lpa_m:
        min_stipend = int((float(lpa_m.group(1)) * 100_000) / 12)
    elif k_m:
        min_stipend = int(k_m.group(1)) * 1000
    elif num_m:
        val = int(num_m.group(1))
        if val >= 2000:  # avoid matching years like 2025/2026
            min_stipend = val

    exclude_unpaid = bool(
        re.search(r"\b(?:paid|exclude unpaid|no unpaid|without unpaid)\b", text_lower)
        or (min_stipend and min_stipend > 0)
    )
    intern_only = bool(re.search(r"\b(?:intern|internship|internships)\b", text_lower))

    # Strip numbers, symbols, and filler words to isolate core role/tech terms
    raw_tokens = re.findall(r"[a-z0-9\.\+#]+", text_lower)
    core_tokens = [
        t for t in raw_tokens
        if t not in FILLER_WORDS and not re.fullmatch(r"\d+k?", t)
    ]
    cleaned_query = " ".join(core_tokens).strip()

    # Merge with previous turn state if this is a follow-up refinement
    is_followup = len(core_tokens) == 0 or bool(
        re.search(r"^(?:only|what about|how about|show only|filter|make it|and)\b", text_lower)
    )
    if is_followup and prev:
        final_query = cleaned_query if len(core_tokens) >= 2 else prev.get("query", cleaned_query or "backend")
        final_location = location if location is not None else prev.get("location")
        final_work_mode = work_mode if work_mode is not None else prev.get("work_mode")
        final_min_stipend = min_stipend if min_stipend is not None else prev.get("min_stipend", 0)
        final_exclude_unpaid = exclude_unpaid or prev.get("exclude_unpaid", False)
        final_intern_only = intern_only or prev.get("intern_only", False)
    else:
        final_query = cleaned_query or message
        final_location = location
        final_work_mode = work_mode
        final_min_stipend = min_stipend or 0
        final_exclude_unpaid = exclude_unpaid
        final_intern_only = intern_only

    state = {
        "query": final_query,
        "location": final_location,
        "work_mode": final_work_mode,
        "min_stipend": final_min_stipend,
        "exclude_unpaid": final_exclude_unpaid,
        "intern_only": final_intern_only,
    }
    _SESSION_SEARCH_STATE[session_id] = state
    return state


class ConversationalAgent:
    """Multi-turn conversational career agent with tool execution and Two-Way Trust."""

    def __init__(self):
        self.system_prompt = SYSTEM_PROMPT

    def _execute_tool(self, name: str, args: Dict[str, Any]) -> Dict[str, Any]:
        """Dispatch tool calls to Python implementations."""
        if name == "search_jobs":
            return tool_search_jobs(
                query=args.get("query", ""),
                min_stipend=args.get("min_stipend", 0),
                location=args.get("location"),
                work_mode=args.get("work_mode"),
                exclude_unpaid=args.get("exclude_unpaid", False),
                intern_only=args.get("intern_only", False),
                limit=args.get("limit", 5)
            )
        elif name == "get_job_details":
            return tool_get_job_details(job_id=args.get("job_id", ""))
        elif name == "check_employer_trust":
            return tool_check_employer_trust(job_id=args.get("job_id", ""))
        elif name == "evaluate_applicant_fit":
            return tool_evaluate_applicant_fit(
                job_id=args.get("job_id", ""),
                resume_text=args.get("resume_text", "")
            )
        elif name == "verify_company_and_listing":
            return tool_verify_company_and_listing(
                raw_input=args.get("raw_input", ""),
                session_id=args.get("session_id")
            )
        elif name == "audit_forwarded_job":
            return tool_audit_forwarded_job(raw_text=args.get("raw_text", ""))
        elif name == "predict_callback_and_gaps":
            return tool_predict_callback_and_gaps(
                job_id=args.get("job_id", ""),
                resume_text=args.get("resume_text", ""),
                candidate_grad_year=args.get("candidate_grad_year"),
                candidate_location=args.get("candidate_location")
            )
        return {"error": f"Unknown tool: {name}"}

    def _rule_based_turn(
        self,
        session_id: str,
        message: str,
        resume_text: Optional[str],
        default_location: Optional[str] = None
    ) -> ChatResponse:
        """
        Deterministic ReAct turn execution for offline environments,
        ensuring fast, reproducible behavior and evals without external API dependencies.
        """
        text_lower = message.lower()
        referenced_jobs = []
        trust_alert = None
        suggested_actions = []

        # LLM Intent & Constraint Router (falls back gracefully to deterministic rules when offline)
        from src.agent.query_parser import parse_intent_with_llm
        llm_intent = parse_intent_with_llm(message)

        # Intent 0: WhatsApp / Telegram Forward or Company Verification (Live RAG Pipeline)
        is_verify_intent = (
            (llm_intent is not None and llm_intent.intent == "verify")
            or any(w in text_lower for w in ["whatsapp", "forward", "audit this", "verify", "is this real", "is this forward legit"])
            or ("hiring" in text_lower and ("deposit" in text_lower or "@" in text_lower or "stipend" in text_lower))
        )
        if is_verify_intent:
            v_data = self._execute_tool("verify_company_and_listing", {"raw_input": message, "session_id": session_id})
            verdict_label = v_data["verdict"].replace("_", " ").upper()
            lines = [
                f"**Due-Diligence Report: {v_data['company_name']}**\n",
                f"**Verdict:** `{verdict_label}`",
                f"• **Official ATS:** {v_data['ats_status'].replace('_', ' ')}",
                f"• **GitHub Engineering:** {v_data['github_status'].replace('_', ' ')}",
                f"• **Website:** {v_data['website_status'].replace('_', ' ')}\n",
                f"{v_data['summary']}\n",
            ]
            if v_data.get("red_flags"):
                lines.append("**Detected Red Flags:**")
                for t in v_data["red_flags"]:
                    lines.append(f"• [{t['category']}] \"{t['quote']}\" — {t['explanation']}")
            if v_data.get("citations"):
                lines.append("\n**Verified Sources:**")
                for c in v_data["citations"][:3]:
                    lines.append(f"• [{c['source_type']}] {c.get('source_url') or 'listing'}")
            if v_data.get("unverified_claims"):
                lines.append("\n**Couldn't Verify:**")
                for u in v_data["unverified_claims"]:
                    lines.append(f"• {u}")
            return ChatResponse(
                session_id=session_id,
                reply="\n".join(lines),
                suggested_actions=["Search verified roles instead", "Verify another message"]
            )

        # Intent 1: Check Trust / Red Flags on a specific listing
        if any(w in text_lower for w in ["trust", "red flag", "scam", "legit", "safe", "warning"]):
            # Find any referenced UUID or use recent context
            job_match = re.search(r"([0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})", message)
            if job_match:
                jid = job_match.group(1)
                trust_data = self._execute_tool("check_employer_trust", {"job_id": jid})
                if "error" not in trust_data:
                    score = trust_data["trust_score"]
                    verdict = trust_data["verdict"]
                    flags = trust_data.get("red_flags", [])
                    if flags:
                        trust_alert = f"Identified {len(flags)} trust warning(s) for {trust_data['company_name']}."
                        reasons = "\n".join([f"• [{f['category']}] Quote: \"{f['evidence_quote']}\" — {f['explanation']}" for f in flags])
                        reply = (
                            f"**Listing Trust Report for {trust_data['company_name']}**\n\n"
                            f"**Trust Score**: {score * 100:.0f}/100 ({verdict.replace('_', ' ').title()})\n\n"
                            f"**Detected Flags:**\n{reasons}\n\n"
                            f"*Citations are verified directly against the raw listing text.*"
                        )
                    else:
                        reply = (
                            f"**Listing Trust Report for {trust_data['company_name']}**\n\n"
                            f"**Trust Score**: {score * 100:.0f}/100 (Verified Safe)\n"
                            "No predatory compensation terms, security deposits, or abnormal repost spikes detected."
                        )
                    suggested_actions = ["Evaluate my resume for this role", "Find alternative verified internships"]
                    return ChatResponse(session_id=session_id, reply=reply, suggested_actions=suggested_actions, trust_alert=trust_alert)

        # Intent 2: Evaluate Applicant Fit / Resume Faithfulness
        if resume_text or any(w in text_lower for w in ["fit", "resume", "evaluate my", "qualification"]):
            # Check for job id
            job_match = re.search(r"([0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})", message)
            sample_profile = resume_text or message
            
            # If no specific job ID, pick the top relevant search match
            search_res = self._execute_tool("search_jobs", {"query": message, "limit": 1})
            jobs_found = search_res.get("jobs", [])
            target_job_id = job_match.group(1) if job_match else (jobs_found[0]["id"] if jobs_found else None)

            if target_job_id:
                fit_data = self._execute_tool("evaluate_applicant_fit", {"job_id": target_job_id, "resume_text": sample_profile})
                if "error" not in fit_data:
                    ver_str = ", ".join(fit_data["verified_skills"]) if fit_data["verified_skills"] else "None"
                    unsub_str = ", ".join(fit_data["unsubstantiated_skills"]) if fit_data["unsubstantiated_skills"] else "None"
                    miss_str = ", ".join(fit_data["missing_requirements"]) if fit_data["missing_requirements"] else "None"

                    reply = (
                        f"**Applicant Faithfulness & Qualification Audit**\n\n"
                        f"**Role:** {fit_data['job_title']}\n"
                        f"**Match Score:** {fit_data['match_score'] * 100:.0f}%\n"
                        f"**Resume Faithfulness:** {fit_data['faithfulness_score'] * 100:.0f}%\n"
                        f"**Recommendation:** `{fit_data['recommendation']}`\n\n"
                        f"• **Verified Project Evidence:** {ver_str}\n"
                        f"• **Unsubstantiated Keywords (No Project Proof):** {unsub_str}\n"
                        f"• **Missing Core Skills:** {miss_str}\n\n"
                        f"**Actionable Feedback:** {fit_data['actionable_gap_analysis']}"
                    )
                    suggested_actions = ["Search for better matching roles", "Check employer red flags"]
                    return ChatResponse(session_id=session_id, reply=reply, suggested_actions=suggested_actions)

        # Intent 3: General Job Search (LLM intent parser + deterministic fallback + multi-turn memory)
        parsed = parse_search_intent(message, session_id)
        if llm_intent is not None and llm_intent.intent == "search":
            if llm_intent.clean_query:
                parsed["query"] = llm_intent.clean_query
            if llm_intent.location:
                parsed["location"] = llm_intent.location
            if llm_intent.work_mode:
                parsed["work_mode"] = llm_intent.work_mode
            if llm_intent.min_stipend > parsed["min_stipend"]:
                parsed["min_stipend"] = llm_intent.min_stipend
            if llm_intent.intern_only:
                parsed["intern_only"] = True
            if llm_intent.exclude_unpaid:
                parsed["exclude_unpaid"] = True
        effective_location = parsed["location"] or default_location

        search_res = self._execute_tool("search_jobs", {
            "query": parsed["query"],
            "min_stipend": parsed["min_stipend"],
            "work_mode": parsed["work_mode"],
            "location": effective_location,
            "exclude_unpaid": parsed["exclude_unpaid"],
            "intern_only": parsed["intern_only"],
            "limit": 25
        })

        found_jobs = search_res.get("jobs", [])

        # Live on-demand API check if local/Postgres index has sparse results
        if len(found_jobs) < 2:
            try:
                live_batch = []
                with ThreadPoolExecutor(max_workers=4) as pool:
                    futs = [
                        pool.submit(ats_client.fetch_greenhouse_jobs, "groww"),
                        pool.submit(ats_client.fetch_greenhouse_jobs, "postman"),
                        pool.submit(ats_client.fetch_remotive_jobs, 50),
                        pool.submit(ats_client.fetch_arbeitnow_jobs, 1),
                    ]
                    for f in futs:
                        try:
                            live_batch.extend(f.result(timeout=4))
                        except Exception:
                            pass
                if live_batch and hybrid_engine.add_jobs(live_batch) > 0:
                    search_res = self._execute_tool("search_jobs", {
                        "query": parsed["query"],
                        "min_stipend": parsed["min_stipend"],
                        "work_mode": parsed["work_mode"],
                        "location": effective_location,
                        "exclude_unpaid": parsed["exclude_unpaid"],
                        "intern_only": parsed["intern_only"],
                        "limit": 15
                    })
                    found_jobs = search_res.get("jobs", [])
            except Exception as e:
                logger.debug(f"Live on-demand ATS refresh skipped: {e}")

        # Stage 2: LLM semantic understanding & reranking (when API key is configured)
        no_match_msg = None
        if found_jobs:
            job_lookup = {j["id"]: j for j in hybrid_engine.jobs}
            enriched_cands = [job_lookup.get(j["id"], j) for j in found_jobs]
            rerank_res = semantic_rerank_jobs(
                user_query=message,
                candidates=enriched_cands,
                location_filter=effective_location,
                max_results=6,
            )
            if rerank_res is not None:
                if rerank_res.matches:
                    by_id = {j["id"]: j for j in found_jobs}
                    reranked = []
                    for m in rerank_res.matches:
                        if m.job_id in by_id:
                            item = dict(by_id[m.job_id])
                            item["match_reason"] = m.fit_reason
                            reranked.append(item)
                    found_jobs = reranked
                else:
                    found_jobs = []
                    no_match_msg = rerank_res.no_match_explanation

        found_jobs = found_jobs[:6]
        if not found_jobs:
            reply = no_match_msg or "I couldn't find any listings matching those exact constraints. Try broadening your location or switching to All Locations."
            return ChatResponse(session_id=session_id, reply=reply, suggested_actions=["Search remote backend jobs", "Show all Bangalore roles"])

        reply_lines = [f"Found {len(found_jobs)} matching internships using Hybrid RRF ranking:\n"]
        for idx, j in enumerate(found_jobs, 1):
            flag_badge = "⚠️ [Trust Warning]" if j["has_red_flags"] else "✅ [Verified]"
            stipend_str = f"₹{j['min_stipend']:,} - ₹{j['max_stipend']:,}/mo" if j['max_stipend'] > 0 else j['raw_stipend_text']
            reply_lines.append(
                f"**{idx}. {j['title']}** at **{j['company_name']}** ({j['location']} - {j['work_mode']})\n"
                f"   • Stipend: {stipend_str} | Status: {flag_badge}\n"
                f"   • Skills: {', '.join(j['skills'])}\n"
                f"   • ID: `{j['id']}`\n"
            )
            referenced_jobs.append(JobSummary(
                id=j["id"],
                company_name=j["company_name"],
                title=j["title"],
                location=j["location"],
                work_mode=j["work_mode"],
                min_stipend=j["min_stipend"],
                max_stipend=j["max_stipend"],
                stipend_type="fixed" if not j["has_red_flags"] else "unpaid",
                skills=j["skills"],
                repost_count=0,
                posted_at="",
                rrf_score=j["rrf_score"],
                has_red_flags=j["has_red_flags"],
                application_url=j.get("application_url"),
                source=j.get("source"),
                match_reason=j.get("match_reason")
            ))

        reply_lines.append("\n*Reply with a listing ID to inspect red flags or evaluate your resume fit against it.*")
        suggested_actions = [
            f"Check red flags for {found_jobs[0]['company_name']}",
            "Evaluate my resume against the first role",
            "Show only remote options"
        ]

        return ChatResponse(
            session_id=session_id,
            reply="\n".join(reply_lines),
            suggested_actions=suggested_actions,
            referenced_jobs=referenced_jobs
        )

    def chat(
        self,
        session_id: str,
        message: str,
        resume_text: Optional[str] = None,
        location: Optional[str] = None
    ) -> ChatResponse:
        """Processes a conversational user message, updating memory and returning structured response."""
        # 1. Record user turn
        add_message(session_id=session_id, role="user", content=message)

        # 2. Execute turn
        if settings.OPENAI_API_KEY and settings.OPENAI_API_KEY.startswith("sk-"):
            try:
                from openai import OpenAI
                client = OpenAI(api_key=settings.OPENAI_API_KEY)
                history = get_messages(session_id, limit=6)
                sys_content = self.system_prompt
                if location and location.lower() != "all":
                    sys_content += f"\nDefault preferred location filter from UI: {location}."
                messages = [{"role": "system", "content": sys_content}]
                for h in history:
                    messages.append({"role": h["role"], "content": h["content"] or ""})

                response = client.chat.completions.create(
                    model=settings.OPENAI_MODEL,
                    messages=messages,
                    tools=AGENT_TOOLS_METADATA,
                    tool_choice="auto"
                )
                msg = response.choices[0].message
                referenced_jobs: List[JobSummary] = []

                if msg.tool_calls:
                    messages.append(msg.model_dump(exclude_none=True))
                    for tool_call in msg.tool_calls:
                        name = tool_call.function.name
                        args = json.loads(tool_call.function.arguments)
                        tool_output = self._execute_tool(name, args)

                        if name == "search_jobs" and isinstance(tool_output, dict):
                            for j in tool_output.get("jobs", []):
                                referenced_jobs.append(JobSummary(
                                    id=j["id"],
                                    company_name=j["company_name"],
                                    title=j["title"],
                                    location=j["location"],
                                    work_mode=j["work_mode"],
                                    min_stipend=j["min_stipend"],
                                    max_stipend=j["max_stipend"],
                                    stipend_type="fixed" if not j["has_red_flags"] else "unpaid",
                                    skills=j["skills"],
                                    repost_count=0,
                                    posted_at="",
                                    rrf_score=j["rrf_score"],
                                    has_red_flags=j["has_red_flags"],
                                    application_url=j.get("application_url"),
                                    source=j.get("source"),
                                ))

                        messages.append({
                            "role": "tool",
                            "tool_call_id": tool_call.id,
                            "content": json.dumps(tool_output)
                        })

                    second_resp = client.chat.completions.create(
                        model=settings.OPENAI_MODEL,
                        messages=messages
                    )
                    final_text = second_resp.choices[0].message.content or "Completed."
                    add_message(session_id=session_id, role="assistant", content=final_text)
                    return ChatResponse(session_id=session_id, reply=final_text, referenced_jobs=referenced_jobs)
                else:
                    final_text = msg.content or "I am here to help you find tech internships."
                    add_message(session_id=session_id, role="assistant", content=final_text)
                    return ChatResponse(session_id=session_id, reply=final_text)

            except Exception as e:
                logger.warning(f"OpenAI agent execution failed ({e}), falling back to deterministic ReAct loop.")

        # Fallback to high-speed deterministic ReAct loop
        chat_resp = self._rule_based_turn(session_id, message, resume_text, default_location=location)
        add_message(session_id=session_id, role="assistant", content=chat_resp.reply)
        return chat_resp


# Global singleton agent
career_agent = ConversationalAgent()
