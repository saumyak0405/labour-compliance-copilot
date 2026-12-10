"""Deterministic extractive answerer (offline mock 'LLM') + targeted revision.

It drafts one statement per relevant evidence sentence, always citing the chunk the
sentence came from. A deterministic *fault injector* (enabled in the mock provider) seeds
realistic LLM failure modes into the FIRST draft only — mis-citation, stale superseded
rule, numeric drift, and an unsupported extra obligation — so the verifier loop can be
exercised and measured offline. Revisions fix exactly the statements the verifier flagged.
"""
from __future__ import annotations

import hashlib
import re

from lcc.retrieval.text import content_terms, split_sentences
from lcc.schemas import CalcResult, Citation, DraftAnswer, EvidencePack, QueryPlan, Statement

MIN_OVERLAP = 2


def _score(sentence: str, terms: set[str]) -> int:
    return len(content_terms(sentence) & terms)


def draft_answer(plan: QueryPlan, evidence: EvidencePack, calcs: list[CalcResult]) -> DraftAnswer:
    if plan.out_of_scope:
        return DraftAnswer(abstain=True, abstain_reason="Question is outside Indian labour-law compliance "
                           "covered by this corpus (Labour Codes, UP Shops & Establishments Act, EPFO/ESIC).")
    statements: list[Statement] = []
    seen: set[str] = set()
    q_terms = content_terms(plan.original_query)
    by_sq: dict[str | None, list] = {}
    for rc in evidence.chunks:
        by_sq.setdefault(rc.sub_query_id, []).append(rc)

    sq_map = {s.id: s for s in plan.sub_queries}
    for sq_id, rcs in by_sq.items():
        sq = sq_map.get(sq_id) if sq_id else None
        terms = q_terms | (content_terms(sq.question) if sq else set())
        top_score = 0
        for rank, rc in enumerate(rcs):
            c = rc.chunk
            if c.status == "superseded" or (rank >= 3 and not rc.is_cross_ref):
                continue
            ranked = sorted(split_sentences(c.text), key=lambda s: -_score(s, terms))
            if not ranked:
                continue
            best = _score(ranked[0], terms)
            top_score = max(top_score, best)
            # later chunks must be competitive with the best chunk for this sub-query
            if best < MIN_OVERLAP or (rank > 0 and (best < 0.7 * top_score or _score(ranked[0], q_terms) < 3)):
                continue
            for k, sent in enumerate(ranked[:2]):
                sc = _score(sent, terms)
                if k == 1 and (sc < 0.6 * best or _score(sent, q_terms) < 3):
                    break
                if sent in seen:
                    continue
                seen.add(sent)
                statements.append(Statement(text=sent, citations=[Citation(act=c.act, section=c.section)],
                                            jurisdiction=c.state))
    for r in calcs:
        statements.append(Statement(text=r.explanation, citations=r.basis, kind="calculation",
                                    jurisdiction="Central" if not any("Uttar" in b.act for b in r.basis) else "Uttar Pradesh"))
    if not statements:
        return DraftAnswer(abstain=True, abstain_reason="No sufficiently relevant provision found in the corpus.")

    caveats = [f.message for f in evidence.flags]
    if plan.state and plan.state not in ("Uttar Pradesh", "Central"):
        caveats.append(f"{plan.state} state law is not in the corpus; only Central provisions are covered.")
    summary = (f"{len(statements)} grounded point(s) for "
               f"{plan.state or 'a Central-law'} context.")
    return DraftAnswer(summary=summary, statements=statements, caveats=caveats)


# --------------------------------------------------------------------------- fault injection
FAULTS = ("miscite", "stale", "number_drift", "extra_claim")


def _h(s: str) -> int:
    return int(hashlib.md5(s.encode()).hexdigest(), 16)


def inject_fault(draft: DraftAnswer, evidence: EvidencePack, all_chunks: list, query: str,
                 fault_rate: float = 0.6) -> tuple[DraftAnswer, str | None]:
    if draft.abstain or not draft.statements or (_h(query) % 1000) / 1000 >= fault_rate:
        return draft, None
    facts = [i for i, s in enumerate(draft.statements) if s.kind == "fact"]
    if not facts:
        return draft, None
    d = draft.model_copy(deep=True)
    fault = FAULTS[_h(query + "f") % len(FAULTS)]
    idx = facts[_h(query + "i") % len(facts)]
    st = d.statements[idx]
    if fault == "stale":
        stale = next((c for c in all_chunks if c.status == "superseded"
                      and any(c.chunk_id in f.chunk_ids for f in evidence.flags)), None)
        if stale:
            d.statements.append(Statement(text=split_sentences(stale.text)[0],
                                          citations=[Citation(act=stale.act, section=stale.section)],
                                          jurisdiction=stale.state))
            return d, "stale"
        fault = "number_drift"
    if fault == "number_drift":
        m = re.search(r"\b(\d{2,3}(?:,\d{3})*|\d+)\b", st.text)
        if m:
            v = int(m.group(1).replace(",", ""))
            st.text = st.text[:m.start()] + f"{v + max(1, v // 5):,}" + st.text[m.end():]
            return d, "number_drift"
        fault = "miscite"
    if fault == "miscite":
        cited = st.citations[0]
        others = [c for c in all_chunks if c.act == cited.act and c.section != cited.section and c.status == "active"
                  and evidence.find(Citation(act=c.act, section=c.section)) is None]
        if others:
            o = others[_h(query) % len(others)]
            st.citations = [Citation(act=o.act, section=o.section)]
            return d, "miscite"
        fault = "extra_claim"
    cited = st.citations[0]
    d.statements.append(Statement(text="Employers must additionally file a quarterly compliance return in Form Q-7 "
                                       "with the Inspector within 10 days of each quarter.",
                                  citations=[cited], jurisdiction=st.jurisdiction))
    return d, "extra_claim"


def revise(previous: DraftAnswer, clean: DraftAnswer, fixes: dict[int, str]) -> DraftAnswer:
    """Apply verifier fix instructions: replace flagged statements with their grounded
    counterpart from a clean re-draft over the (possibly expanded) evidence, else drop them."""
    clean_by_text = {s.text: s for s in clean.statements}
    out: list[Statement] = []
    for i, st in enumerate(previous.statements):
        if i not in fixes:
            out.append(st)
            continue
        repl = None
        if i < len(clean.statements) and clean.statements[i].text not in {s.text for s in out}:
            cand = clean.statements[i]
            if content_terms(cand.text) & content_terms(st.text):
                repl = cand
        if repl is None:
            # re-cite: same text exists in clean draft with a different citation
            repl = clean_by_text.get(st.text)
        if repl is not None and repl.text not in {s.text for s in out}:
            out.append(repl)
    for s in clean.statements:  # add newly retrievable grounded statements
        if s.text not in {x.text for x in out} and s.kind == "fact" and len(out) < len(clean.statements):
            out.append(s)
    return previous.model_copy(update={"statements": out})
