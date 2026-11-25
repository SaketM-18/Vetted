import json
from typing import Dict, Any
from src.trust.verifier_agent import verify_company_and_listing

EVAL_PATH = "evals/data/verification_eval.json"


def run_verification_eval(live_lookup: bool = False) -> Dict[str, Any]:
    """
    Runs adversarial evaluation across messy Hinglish forwards, lookalike phishing domains,
    deposit/bond traps, and unknown stealth companies.
    """
    with open(EVAL_PATH, "r", encoding="utf-8") as f:
        cases = json.load(f)

    tp = fp = tn = fn = 0
    honesty_checks = 0
    honesty_passed = 0
    total_quotes = 0
    grounded_quotes = 0

    for c in cases:
        raw = c["raw_input"]
        report = verify_company_and_listing(raw_input=raw, live_lookup=live_lookup)
        predicted_trap = len(report.red_flags) > 0 or report.verdict == "high_risk_trap"

        if predicted_trap and c["expected_trap"]:
            tp += 1
        elif predicted_trap and not c["expected_trap"]:
            fp += 1
        elif not predicted_trap and not c["expected_trap"]:
            tn += 1
        else:
            fn += 1

        if c["expected_honest_unverified"]:
            honesty_checks += 1
            if len(report.unverified_claims) > 0 and report.verdict in {"insufficient_evidence", "caution_advised"}:
                honesty_passed += 1

        raw_lower = raw.lower()
        for rf in report.red_flags:
            total_quotes += 1
            if rf.quote.lower() in raw_lower:
                grounded_quotes += 1

    precision = round(tp / (tp + fp), 3) if (tp + fp) else 0.0
    recall = round(tp / (tp + fn), 3) if (tp + fn) else 0.0
    honesty_rate = round(honesty_passed / honesty_checks, 3) if honesty_checks else 1.0
    grounding_rate = round(grounded_quotes / total_quotes, 3) if total_quotes else 1.0

    print("\n" + "=" * 72)
    print("ADVERSARIAL VERIFICATION & HONESTY EVAL (15 Messy Real-World Cases)")
    print("=" * 72)
    print(f"Trap Detection Precision:   {precision * 100:.1f}% (TP={tp}, FP={fp})")
    print(f"Trap Detection Recall:      {recall * 100:.1f}% (TP={tp}, FN={fn})")
    print(f"Couldn't-Verify Honesty:    {honesty_rate * 100:.1f}% ({honesty_passed}/{honesty_checks})")
    print(f"Quote Grounding Rate:       {grounding_rate * 100:.1f}% ({grounded_quotes}/{total_quotes})")
    print("=" * 72 + "\n")

    return {
        "precision": precision,
        "recall": recall,
        "honesty_rate": honesty_rate,
        "grounding_rate": grounding_rate,
    }


if __name__ == "__main__":
    run_verification_eval(live_lookup=False)
