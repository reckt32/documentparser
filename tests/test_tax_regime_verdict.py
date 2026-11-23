import os

os.environ.setdefault("OPENAI_API_KEY", "test")

from backend.analysis.llm_sections import compute_regime_comparison as compare
from backend.reports.pages.tax import regime_verdict


def _verdict(selected, gross, d80c=0, d80d=0, nps=0, other=0):
    current = compare(gross, d80c, d80d, nps, other_deductions=other)
    optimized = compare(gross, 150000, 75000, 50000, other_deductions=other)
    return regime_verdict(selected, current, optimized)


def test_new_regime_with_no_old_advantage_says_stick_with_new():
    v = _verdict("new", 1_000_000)
    assert v["action"][0] == "Stick with New Regime"
    assert v["saving"] == 0


def test_new_regime_but_old_already_cheaper_recommends_switch_to_old():
    v = _verdict("new", 1_500_000, d80c=150000, d80d=50000, nps=50000, other=400000)
    assert v["action"][0] == "Switch to Old Regime"
    assert v["saving"] > 0
    assert "Old" in v["card_note"]


def test_new_regime_where_max_deductions_would_make_old_cheaper_flags_it():
    v = _verdict("new", 1_500_000, other=400000)
    assert v["action"][0] == "Review Old Regime with full deductions"
    assert v["saving"] > 0 and "80C" in v["action"][2]


def test_old_regime_never_told_to_switch_to_new_when_old_is_cheaper():
    v = _verdict("old", 1_500_000, d80c=150000, d80d=50000, nps=50000, other=400000)
    assert v["action"][0] == "Stay on Old Regime"


def test_old_regime_when_new_is_cheaper_recommends_new():
    v = _verdict("old", 1_800_000)
    assert v["action"][0] == "Switch to New Regime"
    assert v["saving"] > 0
