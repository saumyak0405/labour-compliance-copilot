"""Atomic claim verification.

Two layers, combined as "worst verdict wins":
1. Rule layer (always on, model-agnostic): citation must exist in the evidence pack,
   must not be a superseded provision, and every number in the claim must appear in the
   cited text (or in deterministic calculator output for calculation claims).
2. Judgement layer: an LLM verifier (or, offline, a lexical-entailment heuristic) that
   grades support and writes targeted fix instructions.

Routing: missing evidence -> Retriever (with a repair query); overclaim / mis-citation /
stale rule / wrong number -> Answerer.
"""
from __future__ import annotations

import re

from lcc.retrieval.text import content_terms, numbers_in, split_sentences
from lcc.schemas import (CalcResult, Chunk, ClaimCheck, DraftAnswer, EvidencePack, Statement, Verdict,
                         VerificationReport, norm_ref)

SEVERITY = {"SUPPORTED": 0, "PARTIAL": 1, "UNSUPPORTED": 2, "CONFLICTING": 3}
SUPPORT_T, PARTIAL_T = 0.8, 0.5


def decompose(st: Statement) -> list[str]:
    """Split a statement into atomic claims (sentence / semicolon granularity)."""
    if st.kind == "calculation":
        return [st.text]
    parts = []
    for sent in split_sentences(st.text) or [st.text]:
        parts += [p.strip() for p in re.split(r";\s+", sent) if len(p.strip()) > 15]
    return parts or [st.text]


def _best_span(claim: str, chunk: Chunk) -> tuple[float, str]:
    ct = content_terms(claim)
    best, span = 0.0, ""
    for sent in split_sentences(chunk.text) or [chunk.text]:
        st = content_terms(sent)
        if not ct:
            break
        r = len(ct & st) / len(ct)
        if r > best:
            best, span = r, sent
    whole = len(ct & content_terms(chunk.text)) / len(ct) if ct else 0.0
    return max(best, whole), span or chunk.text[:200]


def _find_supporting(claim: str, evidence: EvidencePack) -> tuple[Chunk | None, float]:
    best, chunk = 0.0, None
    for rc in evidence.chunks:
        if rc.chunk.status == "superseded":
            continue
        r, _ = _best_span(claim, rc.chunk)
        if r > best:
            best, chunk = r, rc.chunk
    return chunk, best


def rule_check(claim: str, st: Statement, evidence: EvidencePack, corpus_lookup, calcs: list[CalcResult]
               ) -> tuple[Verdict, str | None, str, str | None, str | None]:
    """Return (verdict, evidence_span, fix_target, fix_instruction, repair_query)."""
    if not st.citations:
        return "UNSUPPORTED", None, "answerer", "Claim has no citation; cite an evidence chunk or remove it.", None
    cit = st.citations[0]
    if st.kind == "calculation":
        calc_nums = set()
        for r in calcs:
            calc_nums |= numbers_in(r.explanation)
        missing = numbers_in(claim) - calc_nums
        grounded = all(evidence.find(c) or corpus_lookup(c.act, c.section) for c in st.citations)
        if missing:
            return "UNSUPPORTED", None, "answerer", f"Figures {sorted(missing)} do not match calculator output.", None
        if not grounded:
            return "UNSUPPORTED", None, "retriever", "Calculator basis not in evidence.", " ".join(c.section for c in st.citations)
        return "SUPPORTED", "statutory_calculator output", "none", None, None

    chunk = evidence.find(cit)
    if chunk is None:
        corpus_chunk = corpus_lookup(cit.act, cit.section)
        if corpus_chunk is not None and corpus_chunk.status == "superseded":
            return ("CONFLICTING", corpus_chunk.text[:160], "answerer",
                    f"{cit} is superseded; restate using the current rule or remove.", None)
        other, ratio = _find_supporting(claim, evidence)
        if other is not None and ratio >= SUPPORT_T:
            return ("UNSUPPORTED", None, "answerer",
                    f"Mis-citation: claim is supported by [{other.act}, {other.section}], not {cit}. Re-cite.", None)
        return ("UNSUPPORTED", None, "retriever",
                f"Cited source {cit} is not in the evidence pack; retrieve it or a supporting provision.", claim)
    if chunk.status == "superseded":
        return ("CONFLICTING", chunk.text[:160], "answerer",
                f"{cit} is superseded; use the newer provision.", None)
    ratio, span = _best_span(claim, chunk)
    claim_nums = numbers_in(claim)
    bad_nums = claim_nums - numbers_in(chunk.text)
    if bad_nums:
        return ("UNSUPPORTED", span, "answerer",
                f"Numbers {sorted(bad_nums)} not found in {cit}; correct them to match the source.", None)
    if ratio >= SUPPORT_T:
        return "SUPPORTED", span, "none", None, None
    if ratio >= PARTIAL_T:
        return "PARTIAL", span, "none", "Only partially supported; soften or add caveat.", None
    other, r2 = _find_supporting(claim, evidence)
    if other is not None and r2 >= SUPPORT_T:
        return ("UNSUPPORTED", span, "answerer",
                f"Mis-citation: claim is supported by [{other.act}, {other.section}], not {cit}. Re-cite.", None)
    return ("UNSUPPORTED", span, "answerer",
            "Claim is not entailed by the cited provision (possible overclaim); remove or rewrite from evidence.", None)


def decompose_draft(draft: DraftAnswer, round_no: int) -> list[tuple[str, int, str]]:
    """Deterministic atomic-claim decomposition -> [(claim_id, statement_index, claim_text)]."""
    out = []
    for si, st in enumerate(draft.statements):
        for ci, claim in enumerate(decompose(st)):
            out.append((f"r{round_no}-s{si}-c{ci}", si, claim))
    return out


def verify_draft(draft: DraftAnswer, evidence: EvidencePack, corpus_lookup, calcs: list[CalcResult],
                 round_no: int, llm_verdicts: dict[str, dict] | None = None) -> VerificationReport:
    """Rule layer + (optional) judgement layer; worst verdict wins."""
    claims: list[ClaimCheck] = []
    llm_verdicts = llm_verdicts or {}
    for claim_id, si, claim in decompose_draft(draft, round_no):
        st = draft.statements[si]
        verdict, span, target, fix, rq = rule_check(claim, st, evidence, corpus_lookup, calcs)
        checked_by = ["rules"]
        llm = llm_verdicts.get(claim_id)
        if llm and llm.get("verdict") in SEVERITY:
            checked_by.append("judge")
            if SEVERITY[llm["verdict"]] > SEVERITY[verdict]:
                verdict = llm["verdict"]
                fix = llm.get("fix_instruction") or fix or "Rewrite strictly from the cited evidence."
                target = llm.get("fix_target") if llm.get("fix_target") in ("retriever", "answerer") else "answerer"
                rq = llm.get("repair_query") or rq
                span = llm.get("evidence_span") or span
        claims.append(ClaimCheck(
            claim_id=claim_id, statement_index=si, claim_text=claim,
            cited_source=", ".join(str(c) for c in st.citations) or None, verdict=verdict,
            evidence_span=span, fix_instruction=fix if verdict != "SUPPORTED" else None,
            fix_target=target if verdict in ("UNSUPPORTED", "CONFLICTING") else "none",
            repair_query=rq if target == "retriever" else None, checked_by=checked_by,
        ))
    return VerificationReport(round=round_no, claims=claims)


def judge_heuristic(claims: list[dict], evidence: EvidencePack) -> dict[str, dict]:
    """Offline stand-in for the LLM judge: lexical entailment against the cited chunk."""
    out = {}
    for c in claims:
        text = c["claim_text"]
        cited = c.get("cited_text") or ""
        ct = content_terms(text)
        ratio = len(ct & content_terms(cited)) / len(ct) if ct else 0.0
        if c.get("kind") == "calculation":
            v = "SUPPORTED"
        elif ratio >= SUPPORT_T:
            v = "SUPPORTED"
        elif ratio >= PARTIAL_T:
            v = "PARTIAL"
        else:
            v = "UNSUPPORTED"
        out[c["claim_id"]] = {"verdict": v, "fix_target": "answerer" if v == "UNSUPPORTED" else "none",
                              "fix_instruction": None if v == "SUPPORTED" else "Not entailed by cited text."}
    return out


def same_ref(a_act: str, a_sec: str, b_act: str, b_sec: str) -> bool:
    return norm_ref(a_act) == norm_ref(b_act) and norm_ref(a_sec) == norm_ref(b_sec)
