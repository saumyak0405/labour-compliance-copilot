"""Deterministic query planner (used by the offline mock model and as an LLM fallback).

Extracts jurisdiction, headcount / wage / tenure parameters, topics -> target acts, and
emits one SubQuery per (topic, act) so multi-statute questions get full coverage.
"""
from __future__ import annotations

import re

from lcc.schemas import CalcRequest, QueryPlan, SubQuery
from lcc.tools.calculators import COW, IRC, OSH, SSC, UP, UP_ACT

EPFO = "EPFO Circular"
ESIC = "ESIC Circular"

UP_ALIASES = ["uttar pradesh", "u.p.", " up ", "lucknow", "noida", "greater noida", "kanpur", "ghaziabad",
              "agra", "varanasi", "prayagraj", "allahabad", "meerut", "gorakhpur", "bareilly", "aligarh"]
OTHER_STATES = ["tamil nadu", "karnataka", "maharashtra", "delhi", "kerala", "gujarat", "west bengal",
                "telangana", "haryana", "punjab", "rajasthan", "bihar", "odisha", "uttarakhand"]
OUT_OF_SCOPE = ["gst", "income tax", "tds", "visa", "patent", "trademark", "stock", "crypto", "rent agreement",
                "divorce", "property", "company incorporation", "fdi", "customs"]

# topic -> (keywords, target acts (state act added when state == UP), calc kind, search phrase)
TOPICS: dict[str, tuple[list[str], list[str], str | None, str]] = {
    "epf": (["epf", "provident", " pf", "pf ", "eps", "pension scheme"], [SSC, EPFO], "epf",
            "provident fund contribution wage ceiling employer employee"),
    "esic": (["esic", "esi ", "esi?", "state insurance"], [SSC, ESIC], "esic",
             "ESI wage ceiling coverage contribution employer employee"),
    "gratuity": (["gratuity"], [SSC], "gratuity", "gratuity payable continuous service fifteen days wages"),
    "fixed_term": (["fixed term", "fixed-term", "contract employee"], [IRC, SSC], None,
                   "fixed term employment gratuity one year pro rata"),
    "bonus": (["bonus"], [COW], "bonus", "bonus eligibility minimum maximum per cent wages"),
    "minimum_wage": (["minimum wage", "floor wage"], [COW], None, "minimum rate of wages floor wage"),
    "wage_payment": (["pay salary", "salary be paid", "wages be paid", "payment of wages", "time limit",
                      "pay wages", "salary paid", "full and final", "resign", "last date"], [COW], None,
                     "time limit for payment of wages monthly seventh day"),
    "deductions": (["deduction", "deduct"], [COW], None, "deductions from wages fifty per cent"),
    "wage_definition": (["definition of wages", "50%", "basic pay", "allowances", "ctc", "wage structure"],
                        [COW, SSC], None, "definition of wages excluded payments one-half 50%"),
    "equal_pay": (["gender", "equal pay", "discriminat"], [COW], None, "discrimination ground of gender wages"),
    "hours": (["working hours", "hours of work", "hours a day", "hours per day", "work hours", "daily hours",
               "hours in a day", "weekly hours", "spread", "how many hours"], [OSH], None,
              "maximum working hours per day week"),
    "overtime": (["overtime", " ot "], [COW, OSH], "overtime", "overtime wages twice the rate limit"),
    "weekly_holiday": (["weekly holiday", "weekly off", "six days", "day of rest"], [OSH], None,
                       "weekly holiday six days compensatory"),
    "leave": (["annual leave", "earned leave", "leave with wages", "privilege leave"], [OSH], None,
              "annual leave with wages one day for every twenty days"),
    "women_night": (["women", "woman", "female", "night shift"], [OSH], None,
                    "employment of women night before 6 am after 7 pm consent"),
    "maternity": (["maternity", "pregnan", "delivery"], [SSC], None, "maternity benefit twenty-six weeks"),
    "creche": (["creche", "crèche", "childcare"], [SSC], None, "creche facility fifty employees"),
    "retrenchment": (["retrench", "lay-off", "layoff", "lay off", "closure", "terminate", "termination",
                      "notice period", "dismiss", "fire "], [IRC], None,
                     "retrenchment notice compensation fifteen days average pay"),
    "reskilling": (["reskilling", "re-skilling"], [IRC], None, "worker re-skilling fund fifteen days wages"),
    "grievance": (["grievance"], [IRC], None, "grievance redressal committee twenty workers"),
    "works_committee": (["works committee"], [IRC], None, "works committee hundred workers"),
    "standing_orders": (["standing order"], [IRC], None, "standing orders three hundred workers"),
    "strike": (["strike", "lock-out", "lockout"], [IRC], None, "strike notice sixty days fourteen days"),
    "registration": (["registration", "register", "licence", "license"], [], None,
                     "registration shop commercial establishment within months"),
    "applicability": (["applicab", "which laws", "what laws", "apply to", "covered", "coverage", "threshold",
                       "employees do we", "laws apply"], [SSC], "applicability",
                      "application establishments employing employees threshold"),
    "penalty": (["penalty", "penalties", "fine ", "fined", "prosecution", "punish", "offence", "violation"], [COW],
                None, "penalty fine offence punishable"),
    "improvement_notice": (["improvement notice", "notice for improvement", "before prosecution", "inspector"],
                           [], None, "notice for improvement fifteen days prosecution inspector"),
    "gig": (["gig", "platform worker", "aggregator", "delivery partner"], [SSC], None,
            "gig workers platform workers aggregator contribution turnover"),
    "appointment_letter": (["appointment letter", "offer letter", "health check", "medical exam", "seating"],
                           [OSH], None, "letter of appointment annual health examination"),
    "factory": (["factory", "manufactur"], [OSH], None, "factory twenty workers power forty without power"),
}
# topics for which the UP Shops & Establishments Act is relevant when the state is UP
UP_TOPICS = {"hours", "overtime", "women_night", "registration", "retrenchment", "penalty", "applicability",
             "improvement_notice", "appointment_letter"}

_NUM = r"(\d[\d,]*(?:\.\d+)?)"


def _num(s: str) -> float:
    return float(s.replace(",", ""))


def _kw(kw: str, text: str) -> bool:
    """Keyword match anchored at a word start ("time limit" must not match "overtime limits")."""
    return re.search(r"(?<![a-z])" + re.escape(kw.strip()), text) is not None


def detect_state(q: str) -> str | None:
    ql = f" {q.lower()} "
    if any(a in ql for a in UP_ALIASES):
        return UP
    for s in OTHER_STATES:
        if s in ql:
            return s.title()
    return None


def extract_params(q: str) -> dict:
    ql = q.lower()
    out: dict = {}
    if m := re.search(_NUM + r"\s*(?:\+\s*)?(?:employees|workers|staff|people|persons|headcount|member)", ql):
        out["headcount"] = int(_num(m.group(1)))
    if m := re.search(r"(?:₹|rs\.?|inr)\s*" + _NUM, ql):
        out["monthly_wage"] = _num(m.group(1))
    elif m := re.search(_NUM + r"\s*(?:per month|/month|a month|monthly)", ql):
        out["monthly_wage"] = _num(m.group(1))
    yrs = re.search(r"(\d+(?:\.\d+)?)\s*years?", ql)
    mos = re.search(r"(\d+)\s*months?", ql)
    if yrs or (mos and "service" in ql):
        out["years_of_service"] = round((float(yrs.group(1)) if yrs else 0) + (int(mos.group(1)) / 12 if mos else 0), 4)
    if m := re.search(_NUM + r"\s*(?:hours?|hrs?)\s*(?:of\s*)?overtime", ql):
        out["overtime_hours"] = _num(m.group(1))
    if m := re.search(r"overtime[^.?]*?" + _NUM + r"\s*(?:hours?|hrs?)\s*(?:in|per|a|this)\s*(?:the\s*)?quarter", ql):
        out["quarterly_overtime_hours"] = _num(m.group(1))
    elif m := re.search(_NUM + r"\s*(?:hours?|hrs?)[^.?]*quarter", ql):
        out["quarterly_overtime_hours"] = _num(m.group(1))
    out["fixed_term"] = "fixed term" in ql or "fixed-term" in ql
    return out


def plan_query(query: str) -> QueryPlan:
    ql = f" {query.lower()} "
    state = detect_state(query)
    params = extract_params(query)
    topics = [t for t, (kws, *_r) in TOPICS.items() if any(_kw(k, ql) for k in kws)]
    if "fixed_term" in topics and "gratuity" not in topics and "gratuity" in ql:
        topics.append("gratuity")
    if params.get("headcount") and "applicability" not in topics and not topics:
        topics.append("applicability")
    weak = {"registration", "penalty", "applicability", "improvement_notice"}
    oos = any(_kw(k, ql) for k in OUT_OF_SCOPE) and set(topics) <= weak
    if oos:
        topics = []
    if not topics:
        return QueryPlan(original_query=query, state=state, out_of_scope=True,  # noqa: E501
                         reasoning="No labour-law topic detected; outside the copilot's corpus.", **{
                             k: v for k, v in params.items() if k in ("headcount", "monthly_wage", "years_of_service")})

    subs: list[SubQuery] = []
    acts: list[str] = []
    for t in topics:
        _, t_acts, _, phrase = TOPICS[t]
        t_acts = list(t_acts)
        if state == UP and t in UP_TOPICS:
            t_acts.append(UP_ACT)
        if t == "registration" and state != UP:
            t_acts = t_acts or [UP_ACT] if state is None else t_acts
        for act in t_acts or [None]:
            subs.append(SubQuery(id=f"sq{len(subs) + 1}", question=f"{phrase} {query}", topic=t,
                                 target_act=act, state=state if act == UP_ACT else None))
            if act and act not in acts:
                acts.append(act)
    subs = subs[:10]

    calcs: list[CalcRequest] = []
    for t in topics:
        kind = TOPICS[t][2]
        if kind == "epf" and params.get("monthly_wage"):
            calcs.append(CalcRequest(kind="epf", params={"monthly_wage": params["monthly_wage"]}))
        elif kind == "esic" and params.get("monthly_wage"):
            calcs.append(CalcRequest(kind="esic", params={"monthly_wage": params["monthly_wage"]}))
        elif kind == "gratuity" and params.get("monthly_wage") and params.get("years_of_service"):
            calcs.append(CalcRequest(kind="gratuity", params={
                "monthly_wage": params["monthly_wage"], "years_of_service": params["years_of_service"],
                "fixed_term": params.get("fixed_term", False)}))
        elif kind == "overtime" and params.get("monthly_wage") and (params.get("overtime_hours") or params.get("quarterly_overtime_hours")):
            calcs.append(CalcRequest(kind="overtime", params={
                "monthly_wage": params["monthly_wage"],
                "overtime_hours": params.get("overtime_hours") or params.get("quarterly_overtime_hours"),
                "quarterly_overtime_hours": params.get("quarterly_overtime_hours"), "state": state}))
        elif kind == "bonus" and params.get("monthly_wage"):
            calcs.append(CalcRequest(kind="bonus", params={"monthly_wage": params["monthly_wage"]}))
        elif kind == "applicability" and params.get("headcount"):
            calcs.append(CalcRequest(kind="applicability", params={"headcount": params["headcount"], "state": state}))
    if params.get("headcount") and not any(c.kind == "applicability" for c in calcs) and "applicability" in topics:
        calcs.append(CalcRequest(kind="applicability", params={"headcount": params["headcount"], "state": state}))

    return QueryPlan(
        original_query=query, state=state, headcount=params.get("headcount"),
        monthly_wage=params.get("monthly_wage"), years_of_service=params.get("years_of_service"),
        target_acts=acts, sub_queries=subs, calculations=calcs, out_of_scope=oos,
        reasoning=f"topics={topics}; state={state or 'not specified'}",
    )
