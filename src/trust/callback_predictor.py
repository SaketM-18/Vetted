import re
from typing import List, Dict, Any, Optional, Literal
from pydantic import BaseModel, Field
from src.trust.skill_matcher import match_skills_with_evidence


class HardBlocker(BaseModel):
    category: Literal["batch_year_mismatch", "location_work_mode_mismatch", "critical_prerequisite_missing"]
    issue: str
    impact_on_callback: str


class CallbackPredictionReport(BaseModel):
    target_job_title: str
    target_company: str
    callback_probability: float = Field(..., ge=0.0, le=1.0, description="Estimated probability of receiving an interview callback")
    readiness_tier: Literal["ready_to_apply", "minor_gaps_fixable", "high_risk_rejection"]
    hard_blockers: List[HardBlocker] = []
    verified_skills: List[str] = []
    unsubstantiated_skills: List[str] = []
    missing_skills: List[str] = []
    actionable_roadmap: List[str] = []
    summary_verdict: str


def predict_callback_and_skill_gaps(
    job: Dict[str, Any],
    candidate_resume: str,
    candidate_grad_year: Optional[int] = None,
    candidate_location: Optional[str] = None
) -> CallbackPredictionReport:
    """
    Evaluates candidate callback probability and identifies actionable skill gaps.
    Protects employers from resume spam and guides candidates on realistic qualification fit.
    """
    job_title = job.get("title", "Software Engineering Intern")
    company_name = job.get("company_name", "Target Company")
    job_skills = [s.strip() for s in job.get("skills", [])]
    batch_eligible = job.get("batch_eligible", [])
    job_location = job.get("location", "Remote")
    work_mode = job.get("work_mode", "remote")

    resume_clean = candidate_resume.lower()

    hard_blockers: List[HardBlocker] = []

    # 1. Hard Blocker: Graduation Year
    if candidate_grad_year and batch_eligible:
        if candidate_grad_year not in batch_eligible:
            hard_blockers.append(HardBlocker(
                category="batch_year_mismatch",
                issue=f"Job requires graduation in {batch_eligible}, but candidate graduates in {candidate_grad_year}.",
                impact_on_callback="Immediate automated ATS rejection."
            ))

    # 2. Hard Blocker: Work Mode / Location
    if work_mode == "onsite" and candidate_location:
        cand_loc_clean = candidate_location.lower()
        if cand_loc_clean not in job_location.lower() and cand_loc_clean != "remote":
            hard_blockers.append(HardBlocker(
                category="location_work_mode_mismatch",
                issue=f"Job is strictly onsite in {job_location}, but candidate is located in {candidate_location}.",
                impact_on_callback="High rejection rate unless willing to relocate immediately."
            ))

    # 3. Evidence-Backed Skill Analysis
    verified, unsubstantiated, missing = match_skills_with_evidence(
        job_skills=job_skills,
        resume_text=candidate_resume,
    )

    # 4. Calculate Callback Probability
    total_reqs = max(len(job_skills), 1)
    evidence_ratio = len(verified) / total_reqs

    # Baseline probability based on evidence
    base_prob = round(min(0.95, (evidence_ratio * 0.85) + 0.10), 2)

    # Heavy penalty for hard blockers
    if hard_blockers:
        base_prob = round(base_prob * 0.20, 2)  # Cap at 20% if hard blocker exists

    # Penalty for unsubstantiated claims
    if len(unsubstantiated) > len(verified):
        base_prob = max(0.05, round(base_prob - 0.15, 2))

    # 5. Readiness Tier & Actionable Roadmap
    roadmap = []
    if hard_blockers:
        readiness_tier = "high_risk_rejection"
        for hb in hard_blockers:
            roadmap.append(f"Resolve blocker: {hb.issue}")
        verdict = f"High rejection risk (< {int(base_prob*100)}% callback likelihood). Not recommended to apply until hard blockers are addressed."
    elif base_prob >= 0.70:
        readiness_tier = "ready_to_apply"
        roadmap.append("Your projects strongly substantiate the core requirements. Apply directly with customized cover note.")
        if missing:
            roadmap.append(f"Optional: Familiarize yourself with basic concepts of {', '.join(missing[:2])} before the interview.")
        verdict = f"Strong candidate profile! Estimated {int(base_prob*100)}% callback likelihood based on verified project deliverables."
    else:
        readiness_tier = "minor_gaps_fixable"
        if unsubstantiated:
            roadmap.append(f"Add project context: You list {', '.join(unsubstantiated[:2])} in skills, but have no project bullets proving usage.")
        if missing:
            roadmap.append(f"Build a mini-project covering {', '.join(missing[:2])} and link GitHub in resume.")
        verdict = f"Moderate fit ({int(base_prob*100)}% callback likelihood). Address missing project evidence before applying to maximize interview chances."

    return CallbackPredictionReport(
        target_job_title=job_title,
        target_company=company_name,
        callback_probability=base_prob,
        readiness_tier=readiness_tier,
        hard_blockers=hard_blockers,
        verified_skills=verified,
        unsubstantiated_skills=unsubstantiated,
        missing_skills=missing,
        actionable_roadmap=roadmap,
        summary_verdict=verdict
    )
