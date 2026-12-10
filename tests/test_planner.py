import pytest

from lcc.agents.planning import detect_state, extract_params, plan_query

UP = "Uttar Pradesh Dookan Aur Vanijya Adhishthan Adhiniyam, 1962"


@pytest.mark.parametrize("q", ["office in Noida", "a shop in Lucknow", "Kanpur store", "in Uttar Pradesh", "U.P. law"])
def test_up_aliases(q):
    assert detect_state(q) == "Uttar Pradesh"


def test_other_state_detected():
    assert detect_state("our Chennai unit in Tamil Nadu") == "Tamil Nadu"


def test_param_extraction():
    p = extract_params("We have 45 employees; one earns Rs 26,000 per month with 7 years 8 months of service and 150 hours of overtime this quarter")
    assert p["headcount"] == 45 and p["monthly_wage"] == 26_000
    assert p["years_of_service"] == pytest.approx(7.6667, abs=1e-3)
    assert p["overtime_hours"] == 150 and p["quarterly_overtime_hours"] == 150


def test_multi_statute_decomposition():
    plan = plan_query("For a 45-employee office in Noida, what are the daily working hours and overtime limits, and do we need to register?")
    acts = {s.target_act for s in plan.sub_queries}
    assert plan.state == "Uttar Pradesh"
    assert UP in acts and "Occupational Safety, Health and Working Conditions Code, 2020" in acts
    assert len({s.id for s in plan.sub_queries}) == len(plan.sub_queries)


def test_keyword_boundaries():
    plan = plan_query("What are the overtime limits in a Noida shop?")
    assert "wage_payment" not in plan.reasoning  # 'time limit' must not match 'overtime limits'


def test_calculations_requested():
    plan = plan_query("An employee earning Rs 18,000 per month: are EPF and ESIC applicable?")
    assert {c.kind for c in plan.calculations} == {"epf", "esic"}


@pytest.mark.parametrize("q", ["What is the GST rate on restaurant services?",
                               "What are the trademark registration fees in India?",
                               "Tell me a joke"])
def test_out_of_scope(q):
    assert plan_query(q).out_of_scope
