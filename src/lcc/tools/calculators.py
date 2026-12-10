"""Deterministic statutory calculators.

LLMs choose *which* calculation and *what parameters*; arithmetic and thresholds are
always pure Python. Every result carries the corpus provisions it is based on (`basis`),
which the verifier checks like any other citation.
"""
from __future__ import annotations

import json
from typing import Literal, Optional

from lcc.schemas import CalcResult, Citation

UP = "Uttar Pradesh"
UP_ACT = "Uttar Pradesh Dookan Aur Vanijya Adhishthan Adhiniyam, 1962"
SSC = "Code on Social Security, 2020"
COW = "Code on Wages, 2019"
IRC = "Industrial Relations Code, 2020"
OSH = "Occupational Safety, Health and Working Conditions Code, 2020"

EPF_WAGE_CEILING = 15_000
EPF_RATE = 0.12
EPS_RATE = 0.0833
EPS_MAX = 1_250
ESIC_CEILING = 21_000
ESIC_CEILING_PWD = 25_000
ESIC_EMPLOYER = 0.0325
ESIC_EMPLOYEE = 0.0075
UP_OT_QUARTER_CAP = 144


def _r(x: float) -> float:
    return round(x + 1e-9, 2)


def epf(monthly_wage: float, contribute_on_full_wage: bool = False, new_member: bool = True) -> CalcResult:
    """`new_member`: joined on/after 1 Sep 2014 (default) -> no EPS membership if wage > Rs 15,000."""
    pf_wage = monthly_wage if contribute_on_full_wage else min(monthly_wage, EPF_WAGE_CEILING)
    employee = _r(pf_wage * EPF_RATE)
    employer_total = _r(pf_wage * EPF_RATE)
    mandatory = monthly_wage <= EPF_WAGE_CEILING
    eps_eligible = mandatory or not new_member
    # EPFO rounds the EPS share to the nearest rupee (8.33% of 15,000 = 1,249.50 -> 1,250)
    eps = float(min(int(min(monthly_wage, EPF_WAGE_CEILING) * EPS_RATE + 0.5), EPS_MAX)) if eps_eligible else 0.0
    return CalcResult(
        kind="epf",
        inputs={"monthly_wage": monthly_wage, "contribute_on_full_wage": contribute_on_full_wage,
                "new_member": new_member},
        outputs={"mandatory_coverage": mandatory, "eps_eligible": eps_eligible, "pf_wage": pf_wage,
                 "employee_contribution": employee,
                 "employer_contribution": employer_total, "employer_to_eps": eps,
                 "employer_to_epf": _r(employer_total - eps)},
        explanation=(f"Mandatory PF coverage: {'yes' if mandatory else 'no (wage above Rs 15,000 ceiling; voluntary enrolment)'}. "
                     f"If enrolled on a PF wage of Rs {pf_wage:,.0f}: employee 12% = Rs {employee:,.2f}; employer 12% = "
                     f"Rs {employer_total:,.2f}, of which EPS Rs {eps:,.2f} and EPF Rs {employer_total - eps:,.2f}"
                     + ("." if eps_eligible else " (new member above Rs 15,000 is not EPS-eligible, so the full employer share goes to EPF).")),
        basis=[Citation(act="EPFO Circular", section="Notification G.S.R. 609(E)"),
               Citation(act="EPFO Circular", section="EPF Contribution Rates")]
              + ([] if eps_eligible else [Citation(act="EPFO Circular", section="EPS Membership (w.e.f. 01.09.2014)")]),
        caveats=["Contribution rate under SS Code s.16 is 10% or as notified; 12% reflects the notified rate in the corpus."],
    )


def esic(monthly_wage: float, person_with_disability: bool = False) -> CalcResult:
    ceiling = ESIC_CEILING_PWD if person_with_disability else ESIC_CEILING
    covered = monthly_wage <= ceiling
    outputs = {"covered": covered, "wage_ceiling": ceiling}
    if covered:
        outputs |= {"employer_contribution": _r(monthly_wage * ESIC_EMPLOYER),
                    "employee_contribution": _r(monthly_wage * ESIC_EMPLOYEE)}
    return CalcResult(
        kind="esic",
        inputs={"monthly_wage": monthly_wage, "person_with_disability": person_with_disability},
        outputs=outputs,
        explanation=(f"Wage Rs {monthly_wage:,.0f} vs ESI ceiling Rs {ceiling:,}: "
                     + (f"covered; employer 3.25% = Rs {outputs['employer_contribution']:,.2f}, employee 0.75% = "
                        f"Rs {outputs['employee_contribution']:,.2f}." if covered else "not covered.")),
        basis=[Citation(act="ESIC Circular", section="ESIC Wage Ceiling Notification (w.e.f. 01.01.2017)"),
               Citation(act="ESIC Circular", section="ESIC Contribution Rates (w.e.f. 01.07.2019)")],
    )


def gratuity(last_drawn_monthly_wage: float, years_of_service: float, fixed_term: bool = False,
             reason: Literal["resignation", "retirement", "death", "disablement", "fixed_term_expiry"] = "resignation") -> CalcResult:
    full_years = int(years_of_service)
    extra_months = round((years_of_service - full_years) * 12)
    completed = full_years + (1 if extra_months > 6 else 0)
    if reason in ("death", "disablement"):
        eligible, why = True, "five-year condition waived for death/disablement"
    elif fixed_term or reason == "fixed_term_expiry":
        eligible, why = years_of_service >= 1, "fixed term employee: eligible after one year of service"
    else:
        eligible, why = years_of_service >= 5, "requires at least five years of continuous service"
    amount = _r(last_drawn_monthly_wage * 15 / 26 * completed) if eligible else 0.0
    basis = [Citation(act=SSC, section="Section 53")]
    if fixed_term or reason == "fixed_term_expiry":
        basis.append(Citation(act=IRC, section="Section 2(o)"))
    return CalcResult(
        kind="gratuity",
        inputs={"last_drawn_monthly_wage": last_drawn_monthly_wage, "years_of_service": years_of_service,
                "fixed_term": fixed_term, "reason": reason},
        outputs={"eligible": eligible, "completed_years_counted": completed, "gratuity_amount": amount},
        explanation=(f"{why}. Gratuity = last wage x 15/26 x completed years = Rs {last_drawn_monthly_wage:,.0f}"
                     f" x 15/26 x {completed} = Rs {amount:,.2f}." if eligible else f"Not eligible: {why}."),
        basis=basis,
        caveats=["Subject to the maximum gratuity amount notified by the Central Government."],
    )


def overtime(monthly_wage: float, overtime_hours: float, normal_hours_per_day: float = 8.0,
             working_days_per_month: int = 26, state: Optional[str] = None,
             quarterly_overtime_hours: Optional[float] = None) -> CalcResult:
    hourly = monthly_wage / (working_days_per_month * normal_hours_per_day)
    pay = _r(hourly * 2 * overtime_hours)
    outputs: dict = {"ordinary_hourly_rate": _r(hourly), "overtime_rate": _r(hourly * 2), "overtime_pay": pay}
    basis = [Citation(act=COW, section="Section 14"), Citation(act=OSH, section="Section 27")]
    expl = f"Ordinary hourly rate Rs {hourly:,.2f}; overtime at twice the rate for {overtime_hours:g} h = Rs {pay:,.2f}."
    if state == UP:
        basis.append(Citation(act=UP_ACT, section="Section 6"))
        if quarterly_overtime_hours is not None:
            ok = quarterly_overtime_hours <= UP_OT_QUARTER_CAP
            outputs["within_up_quarterly_cap"] = ok
            expl += f" UP quarterly overtime {quarterly_overtime_hours:g} h vs cap 144 h: {'within' if ok else 'EXCEEDS'} limit."
    return CalcResult(kind="overtime", inputs={"monthly_wage": monthly_wage, "overtime_hours": overtime_hours,
                      "normal_hours_per_day": normal_hours_per_day, "state": state,
                      "quarterly_overtime_hours": quarterly_overtime_hours},
                      outputs=outputs, explanation=expl, basis=basis,
                      caveats=["Hourly rate assumes 26 working days; the appropriate Government may prescribe the method."])


def bonus(monthly_wage: float, eligibility_ceiling: float = 21_000, calculation_ceiling: float = 7_000,
          minimum_wage: Optional[float] = None, days_worked: int = 365) -> CalcResult:
    eligible = monthly_wage <= eligibility_ceiling and days_worked >= 30
    base = min(monthly_wage, max(calculation_ceiling, minimum_wage or 0))
    minimum = _r(max(base * 12 * 0.0833, 100)) if eligible else 0.0
    maximum = _r(base * 12 * 0.20) if eligible else 0.0
    return CalcResult(
        kind="bonus",
        inputs={"monthly_wage": monthly_wage, "eligibility_ceiling": eligibility_ceiling,
                "calculation_ceiling": calculation_ceiling, "minimum_wage": minimum_wage, "days_worked": days_worked},
        outputs={"eligible": eligible, "bonus_wage_base_monthly": base, "annual_minimum_bonus": minimum,
                 "annual_maximum_bonus": maximum},
        explanation=(f"Eligible: annual bonus between 8.33% (Rs {minimum:,.2f}, at least Rs 100) and 20% "
                     f"(Rs {maximum:,.2f}) of a monthly bonus base of Rs {base:,.0f}." if eligible else
                     "Not eligible: wage above the notified eligibility ceiling or fewer than 30 working days."),
        basis=[Citation(act=COW, section="Section 26"), Citation(act=COW, section="Section 31")],
        caveats=["Eligibility and calculation ceilings are notified by the appropriate Government; the defaults "
                 "(Rs 21,000 / Rs 7,000) mirror the erstwhile Payment of Bonus Act limits and are configurable."],
    )


def applicability(headcount: int, state: Optional[str] = None) -> CalcResult:
    rules = [
        ("EPF chapter (SS Code)", 20, Citation(act=SSC, section="Section 1(4)")),
        ("ESI chapter (SS Code)", 10, Citation(act=SSC, section="Section 1(4)")),
        ("Gratuity chapter (SS Code)", 10, Citation(act=SSC, section="Section 1(4)")),
        ("Creche facility (SS Code)", 50, Citation(act=SSC, section="Section 67")),
        ("OSH Code 'establishment'", 10, Citation(act=OSH, section="Section 2(1)(u)")),
        ("Grievance Redressal Committee (IR Code)", 20, Citation(act=IRC, section="Section 4")),
        ("Works Committee if directed (IR Code)", 100, Citation(act=IRC, section="Section 3")),
        ("Standing orders (IR Code)", 300, Citation(act=IRC, section="Section 28")),
        ("Prior permission for lay-off/retrenchment/closure (IR Code)", 300, Citation(act=IRC, section="Section 77")),
    ]
    if state == UP:
        rules.append(("UP Shops & Establishments Act incl. registration", 20, Citation(act=UP_ACT, section="Section 1")))
    applies = {name: headcount >= th for name, th, _ in rules}
    return CalcResult(
        kind="applicability",
        inputs={"headcount": headcount, "state": state},
        outputs={"applies": applies, "thresholds": {name: th for name, th, _ in rules}},
        explanation="; ".join(f"{n} (>= {t}): {'APPLIES' if applies[n] else 'no'}" for n, t, _ in rules),
        basis=sorted({(c.act, c.section): c for _, _, c in rules}.values(), key=lambda c: (c.act, c.section)),
    )


CALCULATORS = {"epf": epf, "esic": esic, "gratuity": gratuity, "overtime": overtime, "bonus": bonus,
               "applicability": applicability}


def run_calculation(kind: str, params: dict) -> CalcResult:
    fn = CALCULATORS[kind]
    import inspect

    allowed = set(inspect.signature(fn).parameters)
    return fn(**{k: v for k, v in params.items() if k in allowed and v is not None})


def statutory_calculator(
    kind: Literal["epf", "esic", "gratuity", "overtime", "bonus", "applicability"],
    monthly_wage: Optional[float] = None,
    headcount: Optional[int] = None,
    years_of_service: Optional[float] = None,
    overtime_hours: Optional[float] = None,
    quarterly_overtime_hours: Optional[float] = None,
    state: Optional[str] = None,
    fixed_term: bool = False,
) -> str:
    """Deterministic Indian labour-law calculator. kind: epf | esic | gratuity | overtime | bonus |
    applicability. Returns JSON with outputs, explanation and the statutory basis citations."""
    params = {"monthly_wage": monthly_wage, "last_drawn_monthly_wage": monthly_wage, "headcount": headcount,
              "years_of_service": years_of_service, "overtime_hours": overtime_hours,
              "quarterly_overtime_hours": quarterly_overtime_hours, "state": state, "fixed_term": fixed_term}
    try:
        return run_calculation(kind, params).model_dump_json()
    except TypeError as e:
        return json.dumps({"error": f"missing parameter for {kind}: {e}"})
