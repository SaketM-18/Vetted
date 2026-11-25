import re
from typing import Optional, Literal
from pydantic import BaseModel, Field


class NormalizedStipend(BaseModel):
    raw_text: str
    min_stipend: int = Field(default=0, description="Minimum monthly stipend in INR")
    max_stipend: int = Field(default=0, description="Maximum monthly stipend in INR")
    stipend_type: Literal["fixed", "performance_based", "unpaid", "unspecified"] = "unspecified"
    is_red_flag: bool = False
    warning_reason: Optional[str] = None


def normalize_stipend(raw: Optional[str]) -> NormalizedStipend:
    """
    Parses messy Indian compensation strings into normalized monthly INR amounts
    and identifies predatory or vague compensation patterns.
    """
    if not raw or not raw.strip():
        return NormalizedStipend(
            raw_text="",
            min_stipend=0,
            max_stipend=0,
            stipend_type="unspecified",
            is_red_flag=True,
            warning_reason="Compensation not disclosed upfront."
        )

    raw_clean = raw.strip()
    text = raw_clean.lower()
    text = text.replace(",", "").replace("₹", "rs ").replace("inr", "rs ")

    # 1. Unpaid Check
    unpaid_patterns = [
        r"\bunpaid\b",
        r"\bno stipend\b",
        r"\bfree internship\b",
        r"\bcertificate (?:and|&) lor only\b",
        r"\bexpenses only\b",
        r"\bvolunteer\b"
    ]
    for pattern in unpaid_patterns:
        if re.search(pattern, text):
            return NormalizedStipend(
                raw_text=raw_clean,
                min_stipend=0,
                max_stipend=0,
                stipend_type="unpaid",
                is_red_flag=True,
                warning_reason="Unpaid internship: requires full-time effort with zero guaranteed compensation."
            )

    # 2. Performance-Based / Incentive-Only Check
    is_performance = bool(re.search(r"performance[- ]based|incentive[- ](?:based|only)|target[- ]based|commission[- ]only", text))

    # 3. LPA / Annual Package (e.g. "2.4 - 3.6 LPA", "3 LPA", "4 Lakhs p.a.")
    lpa_range = re.search(r"(\d+(?:\.\d+)?)\s*(?:-|to)\s*(\d+(?:\.\d+)?)\s*(?:lpa|lakh|lac|per annum|p\.a\.)", text)
    if lpa_range:
        min_lpa = float(lpa_range.group(1))
        max_lpa = float(lpa_range.group(2))
        min_m = int((min_lpa * 100_000) / 12)
        max_m = int((max_lpa * 100_000) / 12)
        return NormalizedStipend(
            raw_text=raw_clean,
            min_stipend=min_m,
            max_stipend=max_m,
            stipend_type="performance_based" if is_performance else "fixed",
            is_red_flag=is_performance,
            warning_reason="Performance-based package: base pay may not be guaranteed." if is_performance else None
        )

    lpa_single = re.search(r"(\d+(?:\.\d+)?)\s*(?:lpa|lakh|lac|per annum|p\.a\.)", text)
    if lpa_single:
        val_lpa = float(lpa_single.group(1))
        monthly = int((val_lpa * 100_000) / 12)
        return NormalizedStipend(
            raw_text=raw_clean,
            min_stipend=monthly,
            max_stipend=monthly,
            stipend_type="performance_based" if is_performance else "fixed",
            is_red_flag=is_performance,
            warning_reason="Performance-based package: base pay may not be guaranteed." if is_performance else None
        )

    # 4. "k" / "thousand" notation (e.g. "15k - 25k", "15-20 k", "20k/month", "15k pm")
    k_range = re.search(r"(\d+(?:\.\d+)?)\s*k?\s*(?:-|to)\s*(\d+(?:\.\d+)?)\s*k\b", text)
    if k_range:
        min_v = int(float(k_range.group(1)) * 1000)
        max_v = int(float(k_range.group(2)) * 1000)
        return NormalizedStipend(
            raw_text=raw_clean,
            min_stipend=min_v,
            max_stipend=max_v,
            stipend_type="performance_based" if is_performance else "fixed",
            is_red_flag=is_performance,
            warning_reason="Performance-based compensation: payouts depend on subjective targets." if is_performance else None
        )

    k_single = re.search(r"(\d+(?:\.\d+)?)\s*k\b", text)
    if k_single:
        monthly = int(float(k_single.group(1)) * 1000)
        return NormalizedStipend(
            raw_text=raw_clean,
            min_stipend=monthly,
            max_stipend=monthly,
            stipend_type="performance_based" if is_performance else "fixed",
            is_red_flag=is_performance,
            warning_reason="Performance-based compensation: base pay not guaranteed." if is_performance else None
        )

    # 5. Full numeric standard range (e.g. "15000 - 25000 / month", "10000 to 20000", "rs 10000 - rs 20000")
    num_range = re.search(r"(?:rs\.?|inr)?\s*(\d{4,6})\s*(?:-|to)\s*(?:rs\.?|inr)?\s*(\d{4,6})", text)
    if num_range:
        min_v = int(num_range.group(1))
        max_v = int(num_range.group(2))
        return NormalizedStipend(
            raw_text=raw_clean,
            min_stipend=min_v,
            max_stipend=max_v,
            stipend_type="performance_based" if is_performance else "fixed",
            is_red_flag=is_performance,
            warning_reason="Performance-based compensation: payouts depend on targets." if is_performance else None
        )

    # 6. Single full number (e.g. "25000 / month", "15000 pm", "rs 20000")
    num_single = re.search(r"(?:(rs\.?|inr)\s*)?(\d{4,6})\s*(/?(?:month|mo|pm)|per month)?", text)
    if num_single:
        has_currency = bool(num_single.group(1))
        val = int(num_single.group(2))
        has_period = bool(num_single.group(3))
        # Ignore standalone 4-digit years like 2024, 2025, 2026 unless marked with currency/period
        if 2020 <= val <= 2030 and not (has_currency or has_period):
            val = 0
        if val > 0:
            if "up to" in text or is_performance:
                return NormalizedStipend(
                    raw_text=raw_clean,
                    min_stipend=0,
                    max_stipend=val,
                    stipend_type="performance_based",
                    is_red_flag=True,
                    warning_reason="Stipend advertised as 'Up to': minimum base compensation is zero."
                )
            return NormalizedStipend(
                raw_text=raw_clean,
                min_stipend=val,
                max_stipend=val,
                stipend_type="fixed",
                is_red_flag=False,
                warning_reason=None
            )

    # 7. Fallback: Vague / Not Disclosed / Non-numeric Performance
    if is_performance:
        return NormalizedStipend(
            raw_text=raw_clean,
            min_stipend=0,
            max_stipend=0,
            stipend_type="performance_based",
            is_red_flag=True,
            warning_reason="Performance or incentive-based compensation with no guaranteed base pay."
        )

    return NormalizedStipend(
        raw_text=raw_clean,
        min_stipend=0,
        max_stipend=0,
        stipend_type="unspecified",
        is_red_flag=True,
        warning_reason="Ambiguous or undisclosed compensation structure."
    )
