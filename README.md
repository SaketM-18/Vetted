# Vetted — Live Company & Internship Verification Agent

> **Live Demo:** [https://vetted-iccr.onrender.com/](https://vetted-iccr.onrender.com/)  
> **Multi-source RAG due-diligence agent and hybrid job search backend.**  
> *Built with FastAPI, PostgreSQL 16 (`pgvector` + `tsvector`), OpenAI/Gemini structured tool calling, Telegram Bot, and Docker.*

[![Tests](https://img.shields.io/badge/tests-48%20passed-brightgreen.svg)]()
[![Real Jobs](https://img.shields.io/badge/real_jobs-3886-blue.svg)]()
[![Eval Report](https://img.shields.io/badge/evals-docs%2FEVAL__REPORT.md-success.svg)](docs/EVAL_REPORT.md)

---

## 1. What Vetted Solves

Students applying to internships—especially via WhatsApp/Telegram placement forwards and unfamiliar startup links—face two problems:
1. **Unverified Listings & Traps**: Hidden unpaid probation, laptop security deposits, assessment fees, lookalike phishing domains (`.xyz`/`.site`), and ghost postings that don't exist on the company's official ATS.
2. **Unverified Resume Claims**: Applying without knowing whether your actual projects prove the stack the role requires.

**Vetted** sits above job boards and messaging groups:
- **Live Multi-Source RAG Verification (`POST /api/v1/verify`)**: Concurrently checks **DNS**, **live company website**, **official Greenhouse/Lever/Ashby ATS boards**, and **public GitHub org repositories**, chunks & indexes evidence into **PostgreSQL + `pgvector`**, and produces a cited due-diligence report—explicitly stating **"Couldn't verify"** when evidence is missing.
- **Real Live Job Index (`scripts/fetch_real_jobs.py`)**: Ingests **3,880+ live roles** from official public JSON feeds (Greenhouse, Lever, Ashby, Remotive, Arbeitnow) into PostgreSQL (`tsvector` GIN + `pgvector` HNSW with 1536-dim `gemini-embedding-001` embeddings), ranked via native SQL **Hybrid RRF** + **LLM semantic reranking** (`src/search/semantic_reranker.py`) and **LLM intent parsing** (`src/agent/query_parser.py`).
- **Evidence-Backed Fit & Callback Predictor (`POST /api/v1/applicant/predict-callback` & `/predict-callback-pdf`)**: Accepts pasted text or uploaded **PDF resumes**, checks hard blockers (graduation batch, onsite location), and distinguishes project-backed proof from bare keyword lists.
- **Two Interfaces**: A sunny, light-themed **Web UI** (`http://localhost:8000/`) and a **Telegram Bot** (`src/interfaces/telegram_bot.py`) sharing the same FastAPI + Postgres backend.

---

## 2. Architecture

```mermaid
flowchart TD
    subgraph Clients
        Web["Web UI (/)"]
        TG["Telegram Bot"]
    end

    subgraph Backend ["FastAPI Backend"]
        Agent["Conversational & Verification Agent"]
        Fetcher["Live Multi-Source Fetcher (Website, ATS, GitHub, DNS)"]
        Search["Hybrid Search (BM25 + TF-IDF + RRF)"]
        LLM["OpenAI / Gemini Structured Synthesis"]
    end

    subgraph DB ["PostgreSQL 16 + pgvector"]
        Jobs["jobs & companies (GIN tsvector)"]
        RAG["company_profiles & evidence_chunks (HNSW vector)"]
        Memory["chat_sessions, messages, verification_audits"]
    end

    Web <--> Agent
    TG <--> Agent
    Agent --> Fetcher
    Agent --> Search
    Fetcher --> RAG
    RAG --> LLM
    Search --> Jobs
    Agent <--> Memory
```

---

## 3. Adversarial Verification Evals

Evaluated on 15 messy real-world test cases (`evals/data/verification_eval.json`) covering Hinglish forwards, lookalike phishing domains, deposit/bond traps, and unknown stealth startups:

| Metric | Score | Notes |
| :--- | :---: | :--- |
| **Trap Detection Precision** | **100.0%** | Zero false accusations on legitimate postings |
| **Trap Detection Recall** | **100.0%** | Catches deposits, unpaid probation, bonds, lookalike domains |
| **Couldn't-Verify Honesty** | **100.0%** | Refuses to hallucinate verification when evidence is absent |
| **Quote Grounding Rate** | **100.0%** | Every flagged reason cites verbatim text from source |

Run anytime:
```bash
python -m evals.eval_verification
```

---

## 4. Quickstart

### 1. Configure Environment
```bash
cp .env.example .env
# Add OPENAI_API_KEY or GEMINI_API_KEY, and TELEGRAM_BOT_TOKEN
```

### 2. Start PostgreSQL (`pgvector`) & API with Docker
```bash
docker compose up -d --build
python -m scripts.fetch_real_jobs
python -m scripts.ingest
```
Open **`http://localhost:8000/`** (or API docs at **`http://localhost:8000/docs`**).

### 3. Start the Telegram Bot
```bash
python -m src.interfaces.telegram_bot
```

### 4. Run Tests
```bash
python -m pytest tests/
```
