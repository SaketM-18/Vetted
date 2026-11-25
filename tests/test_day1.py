import os
import json
import yaml
import pytest


def test_schema_sql_definitions():
    """Verify schema.sql contains all necessary tables, constraints, and indexes."""
    schema_path = os.path.join("src", "db", "schema.sql")
    assert os.path.exists(schema_path), "schema.sql must exist"

    with open(schema_path, "r", encoding="utf-8") as f:
        sql = f.read().lower()

    # Required extensions
    assert 'extension if not exists "uuid-ossp"' in sql
    assert 'extension if not exists vector' in sql

    # Required tables
    assert "create table companies" in sql
    assert "create table jobs" in sql
    assert "create table trust_signals" in sql
    assert "create table user_profiles" in sql
    assert "create table chat_sessions" in sql
    assert "create table messages" in sql
    assert "create table evaluations" in sql

    # Required columns in jobs table
    assert "search_vector tsvector" in sql
    assert "embedding vector(1536)" in sql
    assert "min_stipend integer" in sql
    assert "max_stipend integer" in sql
    assert "stipend_type varchar" in sql

    # Production Indexes
    assert "using gin (search_vector)" in sql
    assert "using hnsw (embedding vector_cosine_ops)" in sql
    assert "idx_jobs_filtering" in sql


def test_docker_compose_validity():
    """Verify docker-compose.yml configuration and service definitions."""
    compose_path = "docker-compose.yml"
    assert os.path.exists(compose_path), "docker-compose.yml must exist"

    with open(compose_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    assert "services" in config
    assert "db" in config["services"]
    db_service = config["services"]["db"]
    assert "pgvector" in db_service["image"]
    assert "5432" in str(db_service["ports"])


def test_real_dataset_completeness():
    """Verify that live-fetched dataset contains at least 1000 real jobs with application URLs."""
    dataset_path = os.path.join("scripts", "data", "real_jobs.json")
    assert os.path.exists(dataset_path), "real_jobs.json must exist"

    with open(dataset_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    jobs = data.get("jobs", [])
    assert len(jobs) >= 1000, f"Expected >= 1000 real jobs, found {len(jobs)}"

    first_job = jobs[0]
    required_keys = [
        "id", "company_name", "title", "description", "location", "work_mode",
        "raw_stipend_text", "min_stipend", "max_stipend", "stipend_type", "skills", "application_url"
    ]
    for key in required_keys:
        assert key in first_job, f"Job missing key: {key}"
        assert first_job[key] is not None
