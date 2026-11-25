import re
from typing import Dict, List, Tuple

# Evidence inference: concrete framework/tool usage in projects proves foundational skills
SKILL_EVIDENCE_ALIASES: Dict[str, List[str]] = {
    "python": ["python", "fastapi", "django", "flask", "pytorch", "tensorflow", "scikit-learn", "pandas"],
    "rest apis": ["rest apis", "rest api", "restful", "fastapi", "django rest", "flask", "endpoints", "http api"],
    "sql": ["sql", "postgresql", "postgres", "mysql", "sqlite", "tsvector"],
    "postgresql": ["postgresql", "postgres", "pgvector", "psycopg"],
    "docker": ["docker", "dockerfile", "docker compose", "docker-compose", "containerized"],
    "kubernetes": ["kubernetes", "k8s", "helm", "kubectl"],
    "go": ["go", "golang", "gin", "grpc"],
    "golang": ["golang", "go", "gin", "grpc"],
    "javascript": ["javascript", "react", "next.js", "nextjs", "node.js", "express", "vue"],
    "typescript": ["typescript", "ts", "next.js", "nextjs"],
    "react": ["react", "next.js", "nextjs", "react native"],
    "pytorch": ["pytorch", "torch", "transformers"],
    "nlp": ["nlp", "transformers", "huggingface", "bert", "llm"],
    "rag": ["rag", "retrieval", "pgvector", "embeddings", "vector"],
    "aws": ["aws", "ec2", "s3", "lambda", "ecs"],
    "ci/cd": ["ci/cd", "github actions", "gitlab ci", "jenkins"],
}


def extract_project_evidence_text(resume_lower: str) -> str:
    """Extracts project/internship/experience sections while excluding bare skills blocks."""
    # Find all project/experience blocks; stop at common non-evidence headers
    matches = re.findall(
        r"(?:projects|key projects|experience|work experience|technical experience|internships|work history)\s*:?(.*?)(?=\n\s*(?:skills|technical skills|education|certifications|achievements|hobbies)\b|$)",
        resume_lower,
        flags=re.DOTALL,
    )
    if matches:
        return "\n".join(matches)
    return resume_lower


def match_skills_with_evidence(
    job_skills: List[str],
    resume_text: str,
) -> Tuple[List[str], List[str], List[str]]:
    """
    Categorizes job skills into:
    - verified: explicitly or implicitly backed by project deliverables
    - unsubstantiated: claimed in resume without project evidence
    - missing: absent from resume
    """
    resume_lower = resume_text.lower()
    project_text = extract_project_evidence_text(resume_lower)

    verified: List[str] = []
    unsubstantiated: List[str] = []
    missing: List[str] = []

    for skill in job_skills:
        skill_clean = skill.strip()
        s_term = skill_clean.lower()
        aliases = SKILL_EVIDENCE_ALIASES.get(s_term, [s_term])

        in_projects = any(
            bool(re.search(r"\b" + re.escape(alias) + r"\b", project_text))
            for alias in aliases
        )
        in_resume = bool(re.search(r"\b" + re.escape(s_term) + r"\b", resume_lower))

        if in_projects:
            verified.append(skill_clean)
        elif in_resume:
            unsubstantiated.append(skill_clean)
        else:
            missing.append(skill_clean)

    return verified, unsubstantiated, missing
