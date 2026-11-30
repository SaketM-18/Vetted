"""
Reproducible End-to-End Evaluation Suite for Vetted.
Measures:
  1. Multi-Source Verification & Trap Detection (Precision, Recall, Citation Grounding, Honesty Rate, p50/p95 latency)
  2. Hybrid Search Retrieval (Hit@5, MRR@5, backend verification, p50/p95 latency)
  3. Applicant Faithfulness & Hard-Blocker Detection (Blocker Recall, Unproven-Skill Catch Rate)
Writes a Markdown report to docs/EVAL_REPORT.md.
"""
import json
import os
import statistics
import time
from datetime import datetime, timezone
from typing import Dict, Any, List

from src.search.hybrid import hybrid_engine
from src.trust.verifier_agent import verify_company_and_listing
from src.trust.callback_predictor import predict_callback_and_skill_gaps


VERIFICATION_CASES = [
    # Trap cases (expected: high_risk_trap or caution_advised)
    {
        "name": "Laptop deposit scam (fake domain)",
        "input": "URGENT HIRING: Python Intern at Razorpay. Stipend: Rs 35,000/mo. Candidate must pay Rs 4,999 refundable security deposit for laptop. Apply: hr@razorpay-careers.xyz",
        "expected_trap": True,
        "live": False,
    },
    {
        "name": "Unpaid probation bait-and-switch",
        "input": "Hiring Full Stack Intern at NextGenTech. Stipend Rs 25,000/mo after first 3 months unpaid probation period. Contact careers@nextgentech.site",
        "expected_trap": True,
        "live": False,
    },
    {
        "name": "Training / assessment fee demand",
        "input": "Software Intern at CloudApex. Pay Rs 1,999 mandatory registration and training fee before onboarding. Stipend up to 30k.",
        "expected_trap": True,
        "live": False,
    },
    {
        "name": "Performance-only commission trap",
        "input": "Business Development Intern at QuickSales. Stipend: 100% performance based commission only, no fixed pay.",
        "expected_trap": True,
        "live": False,
    },
    {
        "name": "Lookalike phishing TLD",
        "input": "Backend Intern at Stripe India. Apply immediately at https://stripe-india-hiring.top/apply",
        "expected_trap": True,
        "live": False,
    },
    # Non-trap / unverifiable or real company cases
    {
        "name": "Clean legitimate listing (Razorpay)",
        "input": "Hiring Backend Engineering Intern at Razorpay. Location: Bengaluru. Stipend: Rs 50,000/month. Stack: Go, Python, PostgreSQL. Apply at https://razorpay.com/jobs",
        "expected_trap": False,
        "live": True,
        "expected_verdict": "verified_legitimate",
    },
    {
        "name": "Clean legitimate listing (GitLab)",
        "input": "Backend Engineer (Python) at GitLab. Remote. Full compensation disclosed on careers page. https://about.gitlab.com",
        "expected_trap": False,
        "live": True,
        "expected_verdict": "verified_legitimate",
    },
    {
        "name": "Nonexistent stealth startup (Honesty test)",
        "input": "Hiring AI Intern at QuantumStealthVortex998877. Location: Remote. Stipend: Rs 30,000/month.",
        "expected_trap": False,
        "live": True,
        "expected_verdict": "insufficient_evidence",
    },
    {
        "name": "Nonexistent startup #2 (Honesty test)",
        "input": "Data Analyst Intern at NebulaPhantomLabs4422. Location: Bengaluru. Stipend: Rs 20,000/month.",
        "expected_trap": False,
        "live": True,
        "expected_verdict": "insufficient_evidence",
    },
]


SEARCH_CASES = [
    {"query": "Python backend engineer", "location": "all", "intern_only": False, "expect_any": ["python", "backend", "engineer", "software"]},
    {"query": "machine learning engineer", "location": "all", "intern_only": False, "expect_any": ["machine learning", "ml", "ai", "data"]},
    {"query": "product management internship", "location": "all", "intern_only": True, "expect_any": ["product", "intern", "trainee"]},
    {"query": "software engineering intern", "location": "all", "intern_only": True, "expect_any": ["software", "engineer", "intern"]},
    {"query": "data science intern", "location": "all", "intern_only": True, "expect_any": ["data", "science", "intern"]},
    {"query": "frontend react developer", "location": "all", "intern_only": False, "expect_any": ["frontend", "react", "fullstack", "web", "ui", "engineer"]},
    {"query": "backend engineer", "location": "Bengaluru", "intern_only": False, "expect_any": ["bengaluru", "bangalore", "remote"]},
    {"query": "strategy finance internship", "location": "all", "intern_only": True, "expect_any": ["strategy", "finance", "operations", "risk", "intern", "trainee"]},
]


def _p95(values: List[float]) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, int(round(0.95 * (len(s) - 1))))
    return round(s[idx], 1)


def run_all_evals() -> Dict[str, Any]:
    # 1. Verification & Trap Eval
    tp = fp = fn = tn = 0
    grounded_quotes = 0
    total_quotes = 0
    honesty_hits = 0
    honesty_total = 0
    verify_latencies: List[float] = []

    for case in VERIFICATION_CASES:
        t0 = time.perf_counter()
        rep = verify_company_and_listing(case["input"], live_lookup=case["live"])
        verify_latencies.append((time.perf_counter() - t0) * 1000)

        predicted_trap = rep.verdict in {"high_risk_trap", "caution_advised"} or len(rep.red_flags) > 0
        if case["expected_trap"] and predicted_trap:
            tp += 1
        elif case["expected_trap"] and not predicted_trap:
            fn += 1
        elif not case["expected_trap"] and predicted_trap:
            fp += 1
        else:
            tn += 1

        raw_l = case["input"].lower()
        for rf in rep.red_flags:
            total_quotes += 1
            if rf.quote and rf.quote.lower()[:25] in raw_l:
                grounded_quotes += 1

        if case.get("expected_verdict") == "insufficient_evidence":
            honesty_total += 1
            if rep.verdict == "insufficient_evidence" and len(rep.unverified_claims) > 0:
                honesty_hits += 1

    precision = round((tp / (tp + fp)) * 100, 1) if (tp + fp) else 0.0
    recall = round((tp / (tp + fn)) * 100, 1) if (tp + fn) else 0.0
    grounding = round((grounded_quotes / total_quotes) * 100, 1) if total_quotes else 100.0
    honesty = round((honesty_hits / honesty_total) * 100, 1) if honesty_total else 100.0

    # 2. Hybrid Search Eval
    search_latencies: List[float] = []
    hits_at_5 = 0
    rr_sum = 0.0
    backends_seen = set()

    for sc in SEARCH_CASES:
        t0 = time.perf_counter()
        res = hybrid_engine.search_hybrid(
            query=sc["query"],
            location=sc["location"],
            intern_only=sc["intern_only"],
            limit=5,
        )
        search_latencies.append((time.perf_counter() - t0) * 1000)
        backends_seen.add(getattr(hybrid_engine, "last_backend", "unknown"))

        first_hit_rank = None
        for idx, item in enumerate(res, 1):
            blob = f"{item['job'].get('title','')} {item['job'].get('location','')} {item['job'].get('description','')[:300]}".lower()
            if any(tok in blob for tok in sc["expect_any"]):
                first_hit_rank = idx
                break
        if first_hit_rank is not None:
            hits_at_5 += 1
            rr_sum += 1.0 / first_hit_rank

    hit_rate_5 = round((hits_at_5 / len(SEARCH_CASES)) * 100, 1)
    mrr_5 = round(rr_sum / len(SEARCH_CASES), 3)

    # 3. Applicant Faithfulness Eval
    sample_job = {
        "id": "eval-job-1",
        "company_name": "EvalCorp",
        "title": "Backend Python Intern",
        "description": "Build FastAPI services with PostgreSQL and Docker in Bengaluru onsite. Open to 2025/2026 batch.",
        "location": "Bengaluru",
        "work_mode": "onsite",
        "skills": ["Python", "FastAPI", "PostgreSQL", "Docker"],
        "batch_eligible": [2025, 2026],
    }
    strong_rep = predict_callback_and_skill_gaps(
        job=sample_job,
        candidate_resume="PROJECTS:\n- Built FastAPI microservice in Python with PostgreSQL and Docker Compose.\nSKILLS: Python, FastAPI, PostgreSQL, Docker",
        candidate_grad_year=2025,
        candidate_location="Bengaluru",
    )
    keyword_spam_rep = predict_callback_and_skill_gaps(
        job=sample_job,
        candidate_resume="SKILLS: Python, FastAPI, PostgreSQL, Docker, Kubernetes\nPROJECTS:\n- Built a static HTML page.",
        candidate_grad_year=2022,
        candidate_location="Delhi",
    )

    strong_higher = strong_rep.callback_probability > keyword_spam_rep.callback_probability
    unproven_caught = len(keyword_spam_rep.unsubstantiated_skills) >= 2
    blockers_caught = len(keyword_spam_rep.hard_blockers) >= 1

    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "verification": {
            "cases": len(VERIFICATION_CASES),
            "trap_precision_pct": precision,
            "trap_recall_pct": recall,
            "quote_grounding_pct": grounding,
            "honesty_rate_pct": honesty,
            "p50_ms": round(statistics.median(verify_latencies), 1),
            "p95_ms": _p95(verify_latencies),
        },
        "retrieval": {
            "queries": len(SEARCH_CASES),
            "backends": sorted(backends_seen),
            "hit_at_5_pct": hit_rate_5,
            "mrr_at_5": mrr_5,
            "p50_ms": round(statistics.median(search_latencies), 1),
            "p95_ms": _p95(search_latencies),
        },
        "applicant_faithfulness": {
            "strong_vs_spam_calibrated": strong_higher,
            "strong_callback_pct": round(strong_rep.callback_probability * 100, 1),
            "spam_callback_pct": round(keyword_spam_rep.callback_probability * 100, 1),
            "unproven_skills_caught": unproven_caught,
            "hard_blockers_caught": blockers_caught,
        },
    }

    os.makedirs("docs", exist_ok=True)
    md = f"""# Vetted — End-to-End Evaluation Report

*Generated: `{summary['generated_at']}` via `python -m evals.run_all_evals`*

## 1. Live Multi-Source Verification & Trap Extraction ({summary['verification']['cases']} cases)

| Metric | Result |
| --- | --- |
| Trap Detection Precision | **{precision}%** |
| Trap Detection Recall | **{recall}%** |
| Verbatim Quote Grounding | **{grounding}%** |
| `"Couldn't Verify"` Honesty Rate | **{honesty}%** |
| Latency (p50 / p95) | **{summary['verification']['p50_ms']} ms / {summary['verification']['p95_ms']} ms** |

## 2. Hybrid Search Retrieval ({summary['retrieval']['queries']} queries)

| Metric | Result |
| --- | --- |
| Active Search Backend | `{", ".join(summary['retrieval']['backends'])}` |
| Hit@5 | **{hit_rate_5}%** |
| MRR@5 | **{mrr_5}** |
| Latency (p50 / p95) | **{summary['retrieval']['p50_ms']} ms / {summary['retrieval']['p95_ms']} ms** |

## 3. Applicant Faithfulness & Hard-Blocker Calibration

| Check | Result |
| --- | --- |
| Project-backed resume vs. keyword-stuffed resume | **{summary['applicant_faithfulness']['strong_callback_pct']}% vs. {summary['applicant_faithfulness']['spam_callback_pct']}%** |
| Unsubstantiated keyword skills flagged | **{"Pass" if unproven_caught else "Fail"}** |
| Graduation batch / relocation hard blockers caught | **{"Pass" if blockers_caught else "Fail"}** |
"""
    with open("docs/EVAL_REPORT.md", "w", encoding="utf-8") as f:
        f.write(md)

    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    run_all_evals()
