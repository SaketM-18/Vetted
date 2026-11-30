-- Elip Two-Way Trust & Job Search Schema
-- Supports Full-Text Search (tsvector), Vector Embeddings (pgvector), and Trust Signals

CREATE EXTENSION IF NOT EXISTS "uuid-ossp";
CREATE EXTENSION IF NOT EXISTS vector;

-- Drop tables if needed during fresh initialization
DROP TABLE IF EXISTS evaluations CASCADE;
DROP TABLE IF EXISTS messages CASCADE;
DROP TABLE IF EXISTS chat_sessions CASCADE;
DROP TABLE IF EXISTS user_profiles CASCADE;
DROP TABLE IF EXISTS trust_signals CASCADE;
DROP TABLE IF EXISTS jobs CASCADE;
DROP TABLE IF EXISTS companies CASCADE;

-- 1. Companies Table
CREATE TABLE companies (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    name VARCHAR(255) NOT NULL,
    domain VARCHAR(255),
    is_verified BOOLEAN DEFAULT FALSE,
    trust_score NUMERIC(3, 2) DEFAULT 0.50,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- 2. Jobs Table (Hybrid Search Core: tsvector + vector)
CREATE TABLE jobs (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    company_id UUID NOT NULL REFERENCES companies(id) ON DELETE CASCADE,
    title VARCHAR(255) NOT NULL,
    description TEXT NOT NULL,
    location VARCHAR(100) NOT NULL,
    work_mode VARCHAR(20) NOT NULL DEFAULT 'onsite', -- 'remote', 'hybrid', 'onsite'
    
    -- Indian Compensation Normalization Fields
    raw_stipend_text VARCHAR(255),
    min_stipend INTEGER NOT NULL DEFAULT 0, -- INR per month
    max_stipend INTEGER NOT NULL DEFAULT 0, -- INR per month
    stipend_type VARCHAR(30) NOT NULL DEFAULT 'unspecified', -- 'fixed', 'performance_based', 'unpaid', 'unspecified'
    
    -- Candidate Constraints
    skills TEXT[] NOT NULL DEFAULT '{}',
    batch_eligible INTEGER[] NOT NULL DEFAULT '{}', -- e.g. {2024, 2025, 2026}
    repost_count INTEGER NOT NULL DEFAULT 0,
    application_url TEXT,
    source VARCHAR(50),
    posted_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    -- Full-Text Search Vector (Weighted: Title A > Description C; immutable for Postgres generated column)
    search_vector tsvector GENERATED ALWAYS AS (
        setweight(to_tsvector('english', coalesce(title, '')), 'A') ||
        setweight(to_tsvector('english', coalesce(description, '')), 'C')
    ) STORED,

    -- Dense Vector Embedding (OpenAI text-embedding-3-small or local MiniLM)
    embedding vector(1536)
);

-- 3. Trust Signals Table (Listing Integrity / Candidate Protection)
CREATE TABLE trust_signals (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    job_id UUID NOT NULL REFERENCES jobs(id) ON DELETE CASCADE,
    signal_type VARCHAR(50) NOT NULL, -- 'unpaid_trap', 'security_deposit', 'excessive_requirements', 'stale_repost', 'vague_compensation'
    severity VARCHAR(10) NOT NULL DEFAULT 'medium', -- 'low', 'medium', 'high'
    evidence_text TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- 4. User Profiles (Personalization & Fit Matching)
CREATE TABLE user_profiles (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    session_id VARCHAR(100) UNIQUE NOT NULL,
    target_role VARCHAR(100),
    preferred_locations TEXT[] DEFAULT '{}',
    preferred_work_modes VARCHAR(20)[] DEFAULT '{}',
    min_acceptable_stipend INTEGER DEFAULT 0,
    grad_year INTEGER,
    skills TEXT[] DEFAULT '{}',
    resume_text TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- 5. Chat Sessions & Messages (Conversational Memory)
CREATE TABLE chat_sessions (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    session_id VARCHAR(100) UNIQUE NOT NULL,
    channel VARCHAR(20) NOT NULL DEFAULT 'web', -- 'web', 'telegram'
    metadata JSONB DEFAULT '{}',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE messages (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    session_id VARCHAR(100) NOT NULL,
    role VARCHAR(20) NOT NULL, -- 'user', 'assistant', 'system', 'tool'
    content TEXT,
    tool_calls JSONB,
    tool_call_id VARCHAR(100),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- 6. Applicant Fit Evaluations (Employer Protection / Two-Way Trust)
CREATE TABLE evaluations (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    job_id UUID NOT NULL REFERENCES jobs(id) ON DELETE CASCADE,
    session_id VARCHAR(100) NOT NULL,
    match_score NUMERIC(4, 3) NOT NULL,
    verified_skills TEXT[] DEFAULT '{}',
    unsubstantiated_skills TEXT[] DEFAULT '{}',
    missing_requirements TEXT[] DEFAULT '{}',
    recommendation VARCHAR(30) NOT NULL, -- 'strong_match', 'needs_preparation', 'mismatch'
    reasoning TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- 7. Live Company Intelligence & RAG Evidence Chunks (pgvector)
CREATE TABLE IF NOT EXISTS company_profiles (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    company_name VARCHAR(255) NOT NULL,
    normalized_name VARCHAR(255) UNIQUE NOT NULL,
    domain VARCHAR(255),
    github_org VARCHAR(255),
    ats_source VARCHAR(50),
    last_crawled_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS evidence_chunks (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    company_profile_id UUID NOT NULL REFERENCES company_profiles(id) ON DELETE CASCADE,
    source_type VARCHAR(50) NOT NULL, -- 'website', 'ats_board', 'github_org', 'listing_text'
    source_url TEXT,
    chunk_index INTEGER NOT NULL,
    content TEXT NOT NULL,
    search_vector tsvector GENERATED ALWAYS AS (to_tsvector('english', coalesce(content, ''))) STORED,
    embedding vector(1536),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS verification_audits (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    session_id VARCHAR(100),
    raw_input TEXT NOT NULL,
    company_name VARCHAR(255),
    verdict VARCHAR(40) NOT NULL,
    report_json JSONB NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- ============================================================================
-- INDEXING STRATEGY
-- ============================================================================

-- RAG Evidence Indexes
CREATE INDEX IF NOT EXISTS idx_evidence_search_vector ON evidence_chunks USING GIN (search_vector);
CREATE INDEX IF NOT EXISTS idx_evidence_embedding ON evidence_chunks USING hnsw (embedding vector_cosine_ops)
WITH (m = 16, ef_construction = 64);
CREATE INDEX IF NOT EXISTS idx_evidence_company ON evidence_chunks (company_profile_id, source_type);
CREATE INDEX IF NOT EXISTS idx_audits_session ON verification_audits (session_id, created_at DESC);

-- 1. Full-Text Search GIN Index
CREATE INDEX idx_jobs_search_vector ON jobs USING GIN (search_vector);

-- 2. pgvector HNSW Index (Cosine Similarity)
CREATE INDEX idx_jobs_embedding ON jobs USING hnsw (embedding vector_cosine_ops)
WITH (m = 16, ef_construction = 64);

-- 3. Composite Index for Range Queries & Constraint Filtering
CREATE INDEX idx_jobs_filtering ON jobs (min_stipend, work_mode, location);
CREATE INDEX idx_jobs_posted_at ON jobs (posted_at DESC);
CREATE INDEX idx_jobs_company_id ON jobs (company_id);

-- 4. Trust Signals Index
CREATE INDEX idx_trust_signals_job ON trust_signals (job_id, severity);

-- 5. Chat History & Evaluation Indexes
CREATE INDEX idx_messages_session ON messages (session_id, created_at ASC);
CREATE INDEX idx_evaluations_job_session ON evaluations (job_id, session_id);
