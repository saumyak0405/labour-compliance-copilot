import json

import pytest

from lcc.tools.calculators import (CALCULATORS, applicability, bonus, epf, esic, gratuity, overtime,
                                   statutory_calculator)


def test_epf_within_ceiling():
    o = epf(12_000).outputs
    assert o["mandatory_coverage"] and o["employee_contribution"] == 1440
    assert o["employer_to_eps"] == 1000 and o["employer_to_epf"] == 440


def test_epf_above_ceiling_new_member_not_eps_eligible():
    o = epf(18_000).outputs
    assert not o["mandatory_coverage"] and o["pf_wage"] == 15_000
    assert o["employer_to_eps"] == 0 and o["employer_to_epf"] == 1800


def test_epf_eps_cap_for_existing_member():
    assert epf(18_000, new_member=False).outputs["employer_to_eps"] == 1250


@pytest.mark.parametrize("wage,covered", [(21_000, True), (21_001, False), (19_000, True)])
def test_esic_ceiling(wage, covered):
    assert esic(wage).outputs["covered"] is covered


def test_esic_contributions_and_pwd_ceiling():
    o = esic(19_000).outputs
    assert o["employer_contribution"] == 617.5 and o["employee_contribution"] == 142.5
    assert esic(24_000, person_with_disability=True).outputs["covered"]


def test_gratuity_rounding_of_part_year():
    assert gratuity(40_000, 7 + 8 / 12).outputs["completed_years_counted"] == 8
    assert gratuity(40_000, 7 + 6 / 12).outputs["completed_years_counted"] == 7
    assert gratuity(40_000, 7 + 8 / 12).outputs["gratuity_amount"] == pytest.approx(184_615.38)


def test_gratuity_eligibility_rules():
    assert not gratuity(30_000, 4.9).outputs["eligible"]
    assert gratuity(30_000, 2, reason="death").outputs["eligible"]
    ft = gratuity(30_000, 1.25, fixed_term=True)
    assert ft.outputs["eligible"] and ft.outputs["gratuity_amount"] == pytest.approx(17_307.69)
    assert any(b.section == "Section 2(o)" for b in ft.basis)


def test_overtime_and_up_quarter_cap():
    r = overtime(26_000, 150, state="Uttar Pradesh", quarterly_overtime_hours=150)
    assert r.outputs["ordinary_hourly_rate"] == 125 and r.outputs["overtime_rate"] == 250
    assert r.outputs["within_up_quarterly_cap"] is False
    assert overtime(26_000, 10, state="Uttar Pradesh", quarterly_overtime_hours=144).outputs["within_up_quarterly_cap"]


def test_bonus_bounds():
    o = bonus(15_000).outputs
    assert o["annual_minimum_bonus"] == pytest.approx(6997.2) and o["annual_maximum_bonus"] == 16_800
    assert not bonus(25_000).outputs["eligible"]
    assert bonus(1_000).outputs["annual_minimum_bonus"] >= 100


def test_applicability_thresholds():
    a = applicability(60, "Uttar Pradesh").outputs["applies"]
    assert a["EPF chapter (SS Code)"] and a["Creche facility (SS Code)"]
    assert not a["Standing orders (IR Code)"]
    assert a["UP Shops & Establishments Act incl. registration"]
    assert not applicability(15, "Uttar Pradesh").outputs["applies"]["UP Shops & Establishments Act incl. registration"]


def test_all_basis_citations_exist_in_corpus(retriever):
    samples = [epf(18_000), esic(19_000), gratuity(30_000, 2, fixed_term=True), overtime(26_000, 5, state="Uttar Pradesh"),
               bonus(10_000), applicability(400, "Uttar Pradesh")]
    for r in samples:
        for b in r.basis:
            assert retriever.lookup(b.act, b.section) is not None, b


def test_tool_wrapper_returns_json_and_errors_gracefully():
    out = json.loads(statutory_calculator("esic", monthly_wage=15_000))
    assert out["outputs"]["covered"] is True
    assert "error" in json.loads(statutory_calculator("gratuity"))
    assert set(CALCULATORS) == {"epf", "esic", "gratuity", "overtime", "bonus", "applicability"}
