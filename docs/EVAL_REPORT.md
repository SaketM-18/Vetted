# Vetted — End-to-End Evaluation Report

*Generated: `2026-11-30T17:28:36.541151+00:00` via `python -m evals.run_all_evals`*

## 1. Live Multi-Source Verification & Trap Extraction (9 cases)

| Metric | Result |
| --- | --- |
| Trap Detection Precision | **83.3%** |
| Trap Detection Recall | **100.0%** |
| Verbatim Quote Grounding | **100.0%** |
| `"Couldn't Verify"` Honesty Rate | **50.0%** |
| Latency (p50 / p95) | **5309.0 ms / 10800.2 ms** |

## 2. Hybrid Search Retrieval (8 queries)

| Metric | Result |
| --- | --- |
| Active Search Backend | `local_memory` |
| Hit@5 | **100.0%** |
| MRR@5 | **1.0** |
| Latency (p50 / p95) | **12.0 ms / 17.2 ms** |

## 3. Applicant Faithfulness & Hard-Blocker Calibration

| Check | Result |
| --- | --- |
| Project-backed resume vs. keyword-stuffed resume | **95.0% vs. 5.0%** |
| Unsubstantiated keyword skills flagged | **Pass** |
| Graduation batch / relocation hard blockers caught | **Pass** |
