from conftest import run

from lcc.extractor import ObligationExtractor
from lcc.pipeline import CompliancePipeline
from lcc.providers.mock import DeterministicMockClient, MockSettings
from lcc.schemas import Citation, ComplianceAnswer, DraftAnswer, Statement, SubQuery

UP = "Uttar Pradesh Dookan Aur Vanijya Adhishthan Adhiniyam, 1962"


def pipe(retriever, **mock):
    client = DeterministicMockClient(corpus=retriever.chunks, settings=MockSettings(**mock))
    return CompliancePipeline(retriever, client, max_revisions=2), client


def test_end_to_end_up_question_uses_all_agents(retriever):
    p, client = pipe(retriever, fault_rate=0.0)
    ans: ComplianceAnswer = run(p.ask("For a shop in Lucknow with 30 employees, what are the daily working hours, "
                                      "overtime limit per quarter, and registration timeline?"))
    assert not ans.abstained
    assert {"planner", "retriever", "answerer", "verifier"} <= set(client.calls)
    cited = {(c.act, c.section) for s in ans.statements for c in s.citations}
    assert (UP, "Section 6") in cited and (UP, "Section 4-C") in cited
    assert (UP, "Section 6 (1962 text)") not in cited  # superseded rule never cited as current
    assert any(f.kind == "SUPERSEDED_EXCLUDED" for f in ans.flags)
    assert ans.verification.approved
    assert "nine hours" in ans.answer_markdown and "State law (Uttar Pradesh)" in ans.answer_markdown


def test_calculator_tool_called_through_autogen(retriever):
    p, _ = pipe(retriever, fault_rate=0.0)
    ans = run(p.ask("Calculate gratuity for an employee with last drawn wages of Rs 40,000 per month and 7 years 8 months of service."))
    assert any(c.kind == "gratuity" for c in ans.calculations)
    assert "184,615.38" in ans.answer_markdown
    assert any(t.step == "draft" and "gratuity" in t.detail for t in ans.trace)


def test_out_of_scope_abstains(retriever):
    p, _ = pipe(retriever)
    ans = run(p.ask("What is the GST rate on restaurant services?"))
    assert ans.abstained and not ans.statements


def test_verifier_loop_repairs_injected_faults(retriever):
    p, client = pipe(retriever, fault_rate=1.0)
    fixed = 0
    for q in ["What is the maximum total deduction from wages in a wage period, and when must monthly wages be paid?",
              "Can women be employed before 6 am or after 7 pm under the OSH Code?",
              "How much annual leave with wages does a worker earn under the OSH Code?"]:
        ans = run(p.ask(q))
        base_bad = ans.baseline_verification.count("UNSUPPORTED") + ans.baseline_verification.count("CONFLICTING")
        if base_bad:
            fixed += 1
            assert ans.revisions_used >= 1
        assert ans.verification.approved
    assert client.injected_faults and fixed >= 1


def test_budget_exhaustion_strips_unverified_claims(retriever):
    p, _ = pipe(retriever, fault_rate=1.0, stubborn=True)
    ans = run(p.ask("Can women be employed before 6 am or after 7 pm under the OSH Code?"))
    assert ans.revisions_used == 2  # bounded by max_revisions
    assert ans.verification.approved  # nothing unverified survives
    assert ans.removed_claims or ans.abstained
    rounds = [t.round for t in ans.trace if t.agent == "claim_verifier"]
    assert max(rounds) == 2


def test_budget_exhaustion_label_policy(retriever):
    client = DeterministicMockClient(corpus=retriever.chunks, settings=MockSettings(fault_rate=1.0, stubborn=True))
    p = CompliancePipeline(retriever, client, max_revisions=1, unverified_policy="label")
    ans = run(p.ask("Can women be employed before 6 am or after 7 pm under the OSH Code?"))
    labelled = [s for s in ans.statements if s.label == "UNVERIFIED"]
    assert labelled and "[UNVERIFIED]" in ans.answer_markdown


def test_retriever_repair_path(retriever):
    """A claim citing a provision missing from evidence is routed to the Retriever, which fetches it."""
    p, _ = pipe(retriever)
    trace = []
    ev = run(p.retrieve([SubQuery(id="sq1", question="overtime wages twice", topic="overtime",
                                  target_act="Code on Wages, 2019")], [], trace))
    claim = "Every establishment in which fifty or more employees are employed shall have the facility of creche."
    draft = DraftAnswer(statements=[Statement(text=claim, citations=[Citation(act="Code on Social Security, 2020",
                                                                              section="Section 67")])])
    rep = run(p.verify(draft, ev, [], trace, 0))
    assert rep.claims[0].fix_target == "retriever"
    extra = run(p.retrieve([], [rep.claims[0].repair_query], trace, 1))
    assert any(c.chunk.section == "Section 67" for c in extra.chunks)
    from lcc.pipeline import merge_evidence

    rep2 = run(p.verify(draft, merge_evidence(ev, extra), [], trace, 1))
    assert rep2.approved
    assert [t.step for t in trace] == ["retrieve", "verify", "repair_retrieve", "verify"]


def test_obligation_extractor_diff(retriever):
    client = DeterministicMockClient(corpus=retriever.chunks)
    ex = ObligationExtractor(retriever, client)
    text = open("data/samples/HYPOTHETICAL_esic_wage_ceiling_2027.txt").read()
    out = run(ex.extract(text))
    ch = {c.aspect: c for c in out.what_changed}
    assert ch["ESI wage ceiling"].previous_value == "21000" and ch["ESI wage ceiling"].new_value == "30000"
    assert ch["ESI wage ceiling"].prior_citation.section == "ESIC Wage Ceiling Notification (w.e.f. 01.01.2017)"
    assert out.effective_date == "2027-04-01" and out.penalty and out.deadline and out.action_items


def test_obligation_extractor_up_amendment_vs_1962(retriever):
    ex = ObligationExtractor(retriever, DeterministicMockClient(corpus=retriever.chunks))
    out = run(ex.extract(open("data/samples/up_se_amendment_2025_summary.txt").read()))
    ch = {c.aspect: (c.previous_value, c.new_value) for c in out.what_changed}
    assert ch["Maximum daily working hours"] == ("8", "9")
    assert ch["Overtime cap per quarter"] == ("50", "144")
    assert ch["Fine for subsequent offence"] == ("500", "10000")
    assert out.state == "Uttar Pradesh" and out.effective_date == "2025-11-19"
