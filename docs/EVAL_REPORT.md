# Vetted — End-to-End Evaluation Report

*Generated: `2026-11-30T18:09:37.630127+00:00` via `python -m evals.run_all_evals`*

## 1. Live Multi-Source Verification & Trap Extraction (9 cases)

| Metric | Result |
| --- | --- |
| Trap Detection Precision | **83.3%** |
| Trap Detection Recall | **100.0%** |
| Verbatim Quote Grounding | **100.0%** |
| `"Couldn't Verify"` Honesty Rate | **50.0%** |
| Latency (p50 / p95) | **9351.0 ms / 11863.8 ms** |

## 2. Hybrid Search Retrieval (8 queries)

| Metric | Result |
| --- | --- |
| Active Search Backend | `postgres_pgvector` |
| Hit@5 | **100.0%** |
| MRR@5 | **1.0** |
| Latency (p50 / p95) | **1947.4 ms / 2069.6 ms** |

## 3. Applicant Faithfulness & Hard-Blocker Calibration

| Check | Result |
| --- | --- |
| Project-backed resume vs. keyword-stuffed resume | **95.0% vs. 5.0%** |
| Unsubstantiated keyword skills flagged | **Pass** |
| Graduation batch / relocation hard blockers caught | **Pass** |
