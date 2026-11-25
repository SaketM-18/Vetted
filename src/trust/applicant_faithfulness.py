import re
from typing import List, Dict, Any, Literal
from pydantic import BaseModel, Field
from src.trust.skill_matcher import match_skills_with_evidence


class ApplicantFitReport(BaseModel):
    job_id: str
    job_title: str
    match_score: float = Field(..., ge=0.0, le=1.0, description="Overall match suitability score")
    faithfulness_score: float = Field(..., ge=0.0, le=1.0, description="Ratio of verified project claims to total claimed skills")
    verified_skills: List[str] = Field(default=[], description="Skills substantiated by concrete project evidence")
    unsubstantiated_skills: List[str] = Field(default=[], description="Skills claimed in resume with zero project context or proof")
    missing_requirements: List[str] = Field(default=[], description="Core job prerequisites not found in candidate profile")
    recommendation: Literal["strong_match", "needs_preparation", "mismatch"]
    actionable_gap_analysis: str = Field(..., description="Constructive feedback on skill gaps")


def evaluate_applicant_faithfulness(
    job: Dict[str, Any],
    resume_or_profile_text: str
) -> ApplicantFitReport:
    """
    Evaluates candidate resume faithfulness against job requirements.
    Detects unverified keyword-stuffing and validates real project evidence.
    """
    job_id = job.get("id", "unknown")
    job_title = job.get("title", "Engineering Role")
    job_skills = [s.strip() for s in job.get("skills", [])]
    verified, unsubstantiated, missing = match_skills_with_evidence(
        job_skills=job_skills,
        resume_text=resume_or_profile_text,
    )

    total_claimed = len(verified) + len(unsubstantiated)
    if total_claimed > 0:
        faithfulness = round(len(verified) / total_claimed, 2)
    else:
        faithfulness = 0.50

    total_reqs = max(len(job_skills), 1)
    coverage = len(verified) / total_reqs
    match_score = round((0.7 * coverage) + (0.3 * faithfulness), 2)

    # Determine recommendation
    if match_score >= 0.70 and len(verified) >= 3:
        recommendation = "strong_match"
        feedback = (
            f"Strong candidate match. Verified evidence found for {', '.join(verified)}. "
            "Profile displays concrete project deliverables matching the tech stack."
        )
    elif match_score >= 0.40 or len(unsubstantiated) > 0:
        recommendation = "needs_preparation"
        unsub_str = f" Claims for {', '.join(unsubstantiated)} lack project evidence." if unsubstantiated else ""
        miss_str = f" Missing requirements: {', '.join(missing)}." if missing else ""
        feedback = (
            f"Candidate meets partial requirements.{unsub_str}{miss_str} "
            "Recommend building a concrete project or contributing code before applying."
        )
    else:
        recommendation = "mismatch"
        feedback = f"Low qualification fit. Candidate lacks core prerequisites: {', '.join(missing)}."

    return ApplicantFitReport(
        job_id=job_id,
        job_title=job_title,
        match_score=match_score,
        faithfulness_score=faithfulness,
        verified_skills=verified,
        unsubstantiated_skills=unsubstantiated,
        missing_requirements=missing,
        recommendation=recommendation,
        actionable_gap_analysis=feedback
    )
