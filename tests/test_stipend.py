import pytest
from src.normalizers.stipend import normalize_stipend


def test_standard_k_notation():
    res = normalize_stipend("15k/month")
    assert res.min_stipend == 15000
    assert res.max_stipend == 15000
    assert res.stipend_type == "fixed"
    assert not res.is_red_flag


def test_k_range_notation():
    res = normalize_stipend("15k - 25k pm")
    assert res.min_stipend == 15000
    assert res.max_stipend == 25000
    assert res.stipend_type == "fixed"
    assert not res.is_red_flag


def test_k_range_shorthand():
    res = normalize_stipend("15 - 20 k per month")
    assert res.min_stipend == 15000
    assert res.max_stipend == 20000
    assert res.stipend_type == "fixed"


def test_lpa_range_notation():
    res = normalize_stipend("2.4 - 3.6 LPA")
    assert res.min_stipend == 20000
    assert res.max_stipend == 30000
    assert res.stipend_type == "fixed"
    assert not res.is_red_flag


def test_single_lpa():
    res = normalize_stipend("3 LPA")
    assert res.min_stipend == 25000
    assert res.max_stipend == 25000
    assert res.stipend_type == "fixed"


def test_unpaid_internship():
    res = normalize_stipend("Unpaid internship (Certificate and LOR)")
    assert res.min_stipend == 0
    assert res.max_stipend == 0
    assert res.stipend_type == "unpaid"
    assert res.is_red_flag
    assert "Unpaid" in res.warning_reason


def test_volunteer_unpaid():
    res = normalize_stipend("Volunteer CS intern - expenses only")
    assert res.min_stipend == 0
    assert res.max_stipend == 0
    assert res.stipend_type == "unpaid"
    assert res.is_red_flag


def test_performance_based():
    res = normalize_stipend("Performance based up to 20k per month")
    assert res.stipend_type == "performance_based"
    assert res.is_red_flag
    assert res.max_stipend == 20000


def test_target_based_incentive():
    res = normalize_stipend("Incentive only based on target sales")
    assert res.stipend_type == "performance_based"
    assert res.is_red_flag


def test_numeric_currency_range():
    res = normalize_stipend("₹10,000 - ₹20,000 / month")
    assert res.min_stipend == 10000
    assert res.max_stipend == 20000
    assert res.stipend_type == "fixed"
    assert not res.is_red_flag


def test_up_to_numeric():
    res = normalize_stipend("Up to ₹25,000 per month")
    assert res.min_stipend == 0
    assert res.max_stipend == 25000
    assert res.stipend_type == "performance_based"
    assert res.is_red_flag


def test_unspecified_negotiable():
    res = normalize_stipend("Competitive as per industry standards")
    assert res.min_stipend == 0
    assert res.max_stipend == 0
    assert res.stipend_type == "unspecified"
    assert res.is_red_flag


def test_empty_and_none():
    res_empty = normalize_stipend("")
    assert res_empty.stipend_type == "unspecified"
    assert res_empty.is_red_flag

    res_none = normalize_stipend(None)
    assert res_none.stipend_type == "unspecified"
    assert res_none.is_red_flag
