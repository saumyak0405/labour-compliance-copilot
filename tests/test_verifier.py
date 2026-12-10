from lcc.agents.verification import decompose, verify_draft
from lcc.schemas import CalcResult, Citation, DraftAnswer, EvidencePack, RetrievedChunk, Statement
from lcc.tools.calculators import esic

COW = "Code on Wages, 2019"
ES = "ESIC Circular"


def pack(retriever, *refs):
    return EvidencePack(chunks=[RetrievedChunk(chunk=retriever.lookup(a, s), rrf_score=0.03) for a, s in refs])


def verdicts(retriever, draft, ev, calcs=()):
    return verify_draft(draft, ev, retriever.lookup, list(calcs), 0).claims


def test_supported_claim(retriever):
    ev = pack(retriever, (COW, "Section 18"))
    d = DraftAnswer(statements=[Statement(text="The total amount of deductions in any wage period shall not exceed fifty per cent of the wages.",
                                          citations=[Citation(act=COW, section="Section 18")])])
    (c,) = verdicts(retriever, d, ev)
    assert c.verdict == "SUPPORTED" and c.fix_target == "none" and "fifty per cent" in c.evidence_span


def test_number_drift_is_unsupported_and_routed_to_answerer(retriever):
    ev = pack(retriever, (ES, "ESIC Wage Ceiling Notification (w.e.f. 01.01.2017)"))
    d = DraftAnswer(statements=[Statement(text="The wage ceiling for coverage under the ESI scheme is Rs 25,200 per month.",
                                          citations=[Citation(act=ES, section="ESIC Wage Ceiling Notification (w.e.f. 01.01.2017)")])])
    (c,) = verdicts(retriever, d, ev)
    assert c.verdict == "UNSUPPORTED" and c.fix_target == "answerer" and "25200" in c.fix_instruction


def test_superseded_citation_is_conflicting(retriever):
    ev = pack(retriever, (ES, "ESIC Wage Ceiling Notification (w.e.f. 01.01.2017)"))
    d = DraftAnswer(statements=[Statement(text="The wage ceiling for coverage of employees under the ESI scheme was Rs 15,000 per month.",
                                          citations=[Citation(act=ES, section="ESIC Wage Ceiling Notification (w.e.f. 01.05.2010)")])])
    (c,) = verdicts(retriever, d, ev)
    assert c.verdict == "CONFLICTING" and c.fix_target == "answerer"


def test_miscitation_routed_to_answerer_with_correct_source(retriever):
    ev = pack(retriever, (COW, "Section 18"), (COW, "Section 14"))
    d = DraftAnswer(statements=[Statement(text="The total amount of deductions in any wage period shall not exceed fifty per cent of the wages.",
                                          citations=[Citation(act=COW, section="Section 3")])])
    (c,) = verdicts(retriever, d, ev)
    assert c.verdict == "UNSUPPORTED" and c.fix_target == "answerer" and "Section 18" in c.fix_instruction


def test_missing_evidence_routed_to_retriever_with_repair_query(retriever):
    ev = pack(retriever, (COW, "Section 14"))
    text = "An establishment with fifty or more employees shall have the facility of creche."
    d = DraftAnswer(statements=[Statement(text=text, citations=[Citation(act="Code on Social Security, 2020", section="Section 67")])])
    (c,) = verdicts(retriever, d, ev)
    assert c.verdict == "UNSUPPORTED" and c.fix_target == "retriever" and c.repair_query == text


def test_uncited_overclaim(retriever):
    ev = pack(retriever, (COW, "Section 14"))
    d = DraftAnswer(statements=[Statement(text="Employers must file a quarterly return in Form Q-7 within 10 days.",
                                          citations=[Citation(act=COW, section="Section 14")])])
    (c,) = verdicts(retriever, d, ev)
    assert c.verdict == "UNSUPPORTED"


def test_calculation_claims_checked_against_tool_output(retriever):
    r: CalcResult = esic(19_000)
    ev = pack(retriever, *[(b.act, b.section) for b in r.basis])
    good = Statement(text=r.explanation, citations=r.basis, kind="calculation")
    bad = Statement(text=r.explanation.replace("617.50", "700.00"), citations=r.basis, kind="calculation")
    c1, c2 = verdicts(retriever, DraftAnswer(statements=[good, bad]), ev, [r])
    assert c1.verdict == "SUPPORTED" and c2.verdict == "UNSUPPORTED"


def test_llm_judge_can_only_downgrade(retriever):
    ev = pack(retriever, (COW, "Section 18"))
    d = DraftAnswer(statements=[Statement(text="The total amount of deductions in any wage period shall not exceed fifty per cent of the wages.",
                                          citations=[Citation(act=COW, section="Section 18")])])
    rep = verify_draft(d, ev, retriever.lookup, [], 0, {"r0-s0-c0": {"verdict": "CONFLICTING", "fix_target": "answerer"}})
    assert rep.claims[0].verdict == "CONFLICTING" and "judge" in rep.claims[0].checked_by
    rep = verify_draft(d, ev, retriever.lookup, [], 0, {"r0-s0-c0": {"verdict": "SUPPORTED"}})
    assert rep.approved


def test_decompose_semicolons():
    st = Statement(text="Wages shall be paid on a daily basis at the end of the shift; on a monthly basis before the seventh day.",
                   citations=[])
    assert len(decompose(st)) == 2
