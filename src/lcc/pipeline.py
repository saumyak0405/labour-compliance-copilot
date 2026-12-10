"""Bounded AutoGen orchestration:

    Planner -> Retriever(tool: hybrid_search) -> Answerer(tool: statutory_calculator)
            <-> Verifier  (max_revisions cycles; fixes routed to Retriever or Answerer)
            -> Final cited ComplianceAnswer

The control flow is explicit Python (not free-form group chat), so every hop is bounded,
logged in `trace`, and reproducible. Each agent is a real `autogen_agentchat` AssistantAgent
backed by an injected `ChatCompletionClient` (mock / OpenAI / Anthropic / Gemini / Ollama).
"""
from __future__ import annotations

import json
import logging
import re
import time
from typing import Literal, Optional

from autogen_agentchat.agents import AssistantAgent
from autogen_core.models import ChatCompletionClient
from pydantic import BaseModel, ValidationError

from lcc.agents import prompts
from lcc.agents.planning import plan_query
from lcc.agents.verification import decompose_draft, verify_draft
from lcc.retrieval.hybrid import HybridRetriever, dedupe_flags
from lcc.schemas import (CalcResult, Citation, ComplianceAnswer, CrossRefEdge, DraftAnswer, EvidencePack,
                         MetadataFilter, PrecedenceFlag, QueryPlan, RetrievedChunk, Statement, SubQuery, TraceEvent,
                         VerificationReport)
from lcc.tools.calculators import run_calculation, statutory_calculator

log = logging.getLogger("lcc.pipeline")
JSON_RE = re.compile(r"\{.*\}", re.S)


def parse_json(text: str) -> dict:
    t = text.strip()
    t = re.sub(r"^```(?:json)?|```$", "", t, flags=re.M).strip()
    m = JSON_RE.search(t)
    if not m:
        raise ValueError("no JSON object in model output")
    return json.loads(m.group(0))


def payload(obj: dict) -> str:
    return f"<payload>{json.dumps(obj, ensure_ascii=False, default=str)}</payload>"


class CompliancePipeline:
    def __init__(self, retriever: HybridRetriever, model_client: ChatCompletionClient, *,
                 max_revisions: int = 2, top_k: int = 3,
                 unverified_policy: Literal["strip", "label"] = "strip",
                 expand_cross_refs: bool = True, max_cross_refs: int = 2) -> None:
        self.retriever = retriever
        self.client = model_client
        self.max_revisions = max_revisions
        self.top_k = top_k
        self.unverified_policy = unverified_policy
        self.expand_cross_refs = expand_cross_refs
        self.max_cross_refs = max_cross_refs

    # ------------------------------------------------------------------ helpers
    def _trace(self, trace: list[TraceEvent], step: str, agent: str, t0: float, detail: str, rnd: int = 0):
        ev = TraceEvent(step=step, agent=agent, round=rnd, detail=detail,
                        duration_ms=round((time.perf_counter() - t0) * 1000, 1))
        trace.append(ev)
        log.info("[%s r%d] %s: %s (%.0f ms)", agent, rnd, step, detail, ev.duration_ms)

    @staticmethod
    def _last_text(result) -> str:
        msg = result.messages[-1]
        c = getattr(msg, "content", "")
        return c if isinstance(c, str) else json.dumps(c, default=str)

    async def _run_json(self, agent: AssistantAgent, task: str, model: type[BaseModel] | None = None):
        """Run an agent and parse JSON (one corrective retry on malformed output)."""
        res = await agent.run(task=task)
        text = self._last_text(res)
        for attempt in range(2):
            try:
                data = parse_json(text)
                return model.model_validate(data) if model else data
            except (ValueError, ValidationError, json.JSONDecodeError) as e:
                if attempt == 1:
                    raise
                res = await agent.run(task=f"Your previous reply was invalid ({str(e)[:300]}). Reply with valid JSON only.")
                text = self._last_text(res)

    # ------------------------------------------------------------------ steps
    async def plan(self, query: str, trace: list[TraceEvent]) -> QueryPlan:
        t0 = time.perf_counter()
        agent = AssistantAgent("query_planner", self.client, system_message=prompts.PLANNER)
        try:
            plan = await self._run_json(agent, payload({"query": query}), QueryPlan)
            plan.original_query = query
            src = "agent"
        except Exception as e:  # graceful degradation to the deterministic planner
            plan, src = plan_query(query), f"fallback ({type(e).__name__})"
        self._trace(trace, "plan", "query_planner", t0,
                    f"{src}: state={plan.state} subqueries={len(plan.sub_queries)} calcs={[c.kind for c in plan.calculations]}"
                    f" out_of_scope={plan.out_of_scope}")
        return plan

    async def retrieve(self, sub_queries: list[SubQuery], repair_queries: list[str], trace: list[TraceEvent],
                       rnd: int = 0) -> EvidencePack:
        t0 = time.perf_counter()
        collected: list[RetrievedChunk] = []
        flags: list[PrecedenceFlag] = []
        edges: list[CrossRefEdge] = []
        called: set[str] = set()

        async def hybrid_search(query: str, sub_query_id: str = "", act: Optional[str] = None,
                                state: Optional[str] = None, include_superseded: bool = False) -> str:
            """Hybrid BM25 + dense search with RRF over the statutory corpus. Optional filters: act, state."""
            xr = {"expand_cross_refs": self.expand_cross_refs, "max_cross_refs": self.max_cross_refs}
            res = self.retriever.search(query, MetadataFilter(act=act, state=state, include_superseded=include_superseded),
                                        top_k=self.top_k, sub_query_id=sub_query_id or None, **xr)
            if not res.chunks and act:  # act filter too narrow -> relax once
                res = self.retriever.search(query, MetadataFilter(state=state), top_k=self.top_k,
                                            sub_query_id=sub_query_id or None, **xr)
            collected.extend(res.chunks)
            flags.extend(res.flags)
            edges.extend(res.cross_ref_edges)
            called.add(sub_query_id)
            return "\n".join(f"{h.chunk.tag} {h.chunk.text[:160]}" for h in res.chunks) or "NO RESULTS"

        agent = AssistantAgent("retriever", self.client, system_message=prompts.RETRIEVER, tools=[hybrid_search],
                               reflect_on_tool_use=False, max_tool_iterations=2)
        await agent.run(task=payload({"sub_queries": [s.model_dump() for s in sub_queries],
                                      "repair_queries": repair_queries}))
        # coverage guard: the LLM must not silently skip a sub-query
        missed = [s for s in sub_queries if s.id not in called]
        for s in missed:
            await hybrid_search(s.question, s.id, s.target_act, s.state, s.include_superseded)
        pack = assemble_evidence(collected, flags, edges)
        n_x = sum(c.is_cross_ref for c in pack.chunks)
        self._trace(trace, "retrieve" if not repair_queries else "repair_retrieve", "retriever", t0,
                    f"{len(pack.chunks)} chunks, flags={[f.kind for f in pack.flags]}, coverage_guard_filled={len(missed)}, "
                    f"xref_1hop=+{n_x} chunk(s); {len(pack.cross_ref_edges)} reference edge(s) in evidence", rnd)
        return pack

    async def answer(self, plan: QueryPlan, evidence: EvidencePack, calcs: list[CalcResult], trace: list[TraceEvent],
                     mode: str = "draft", previous: DraftAnswer | None = None, fixes: dict[int, str] | None = None,
                     rnd: int = 0) -> DraftAnswer:
        t0 = time.perf_counter()
        executed: list[CalcResult] = []

        def calculator(kind: str, monthly_wage: Optional[float] = None, headcount: Optional[int] = None,
                       years_of_service: Optional[float] = None, overtime_hours: Optional[float] = None,
                       quarterly_overtime_hours: Optional[float] = None, state: Optional[str] = None,
                       fixed_term: bool = False) -> str:
            """Deterministic statutory calculator (epf | esic | gratuity | overtime | bonus | applicability)."""
            out = statutory_calculator(kind, monthly_wage, headcount, years_of_service, overtime_hours,  # type: ignore[arg-type]
                                       quarterly_overtime_hours, state, fixed_term)
            try:
                executed.append(CalcResult.model_validate_json(out))
            except ValidationError:
                pass
            return out

        calculator.__name__ = "statutory_calculator"
        agent = AssistantAgent("compliance_answerer", self.client, system_message=prompts.ANSWERER,
                               tools=[calculator] if mode == "draft" else None, reflect_on_tool_use=True,
                               max_tool_iterations=2)
        body = {"mode": mode, "plan": plan.model_dump(), "evidence": evidence.model_dump(),
                "calculations": [c.model_dump() for c in calcs]}
        if mode == "revise":
            body |= {"previous_draft": previous.model_dump() if previous else None,
                     "fixes": {str(k): v for k, v in (fixes or {}).items()}}
        try:
            draft = await self._run_json(agent, payload(body), DraftAnswer)
        except Exception as e:
            draft = previous or DraftAnswer(abstain=True, abstain_reason=f"Answerer failed: {type(e).__name__}")
        calcs.extend(executed)
        # deterministic guard: requested calculations that the model did not execute are run here
        if mode == "draft":
            done = {c.kind for c in calcs}
            for req in plan.calculations:
                if req.kind not in done:
                    r = run_calculation(req.kind, {**req.params, "last_drawn_monthly_wage": req.params.get("monthly_wage")})
                    calcs.append(r)
                    draft.statements.append(Statement(text=r.explanation, citations=r.basis, kind="calculation"))
        self._trace(trace, mode, "compliance_answerer", t0,
                    f"{len(draft.statements)} statements, calcs={[c.kind for c in executed]}, abstain={draft.abstain}", rnd)
        return draft

    async def verify(self, draft: DraftAnswer, evidence: EvidencePack, calcs: list[CalcResult],
                     trace: list[TraceEvent], rnd: int) -> VerificationReport:
        t0 = time.perf_counter()
        claims = []
        for cid, si, text in decompose_draft(draft, rnd):
            st = draft.statements[si]
            ch = evidence.find(st.citations[0]) if st.citations else None
            claims.append({"claim_id": cid, "statement_index": si, "claim_text": text, "kind": st.kind,
                           "citation": str(st.citations[0]) if st.citations else None,
                           "cited_text": ch.text if ch else "", "cited_status": ch.status if ch else "NOT_IN_EVIDENCE"})
        verdicts: dict = {}
        if claims:
            agent = AssistantAgent("claim_verifier", self.client, system_message=prompts.VERIFIER)
            try:
                verdicts = (await self._run_json(agent, payload({"claims": claims, "evidence": evidence.model_dump()})))
                verdicts = verdicts.get("verdicts", {})
            except Exception as e:
                log.warning("verifier judge failed (%s); rule layer only", e)
        report = verify_draft(draft, evidence, self.retriever.lookup, calcs, rnd, verdicts)
        self._trace(trace, "verify", "claim_verifier", t0,
                    f"{len(report.claims)} claims: " + ", ".join(f"{v}={report.count(v)}" for v in
                                                                ("SUPPORTED", "PARTIAL", "UNSUPPORTED", "CONFLICTING")),
                    rnd)
        return report

    # ------------------------------------------------------------------ main loop
    async def ask(self, query: str) -> ComplianceAnswer:
        trace: list[TraceEvent] = []
        plan = await self.plan(query, trace)
        if plan.out_of_scope or not plan.sub_queries:
            return self._abstain(query, plan, trace, "Out of scope: this copilot covers Indian labour compliance "
                                 "(four Labour Codes, UP Shops & Establishments Act, EPFO/ESIC notifications).")
        evidence = await self.retrieve(plan.sub_queries, [], trace)
        calcs: list[CalcResult] = []
        draft = await self.answer(plan, evidence, calcs, trace)
        evidence = self._add_calc_basis(evidence, calcs)
        if draft.abstain:
            return self._abstain(query, plan, trace, draft.abstain_reason or "Insufficient evidence.", evidence)

        baseline: VerificationReport | None = None
        report: VerificationReport | None = None
        revisions = 0
        for rnd in range(self.max_revisions + 1):
            report = await self.verify(draft, evidence, calcs, trace, rnd)
            baseline = baseline or report
            if report.approved or rnd == self.max_revisions:
                break
            repair_queries = [c.repair_query for c in report.claims if c.fix_target == "retriever" and c.repair_query]
            fixes: dict[int, str] = {}
            for c in report.claims:
                if c.verdict in ("UNSUPPORTED", "CONFLICTING"):
                    fixes.setdefault(c.statement_index, c.fix_instruction or "Fix or remove.")
            if repair_queries:
                extra = await self.retrieve([], list(dict.fromkeys(repair_queries)), trace, rnd + 1)
                evidence = merge_evidence(evidence, extra)
            draft = await self.answer(plan, evidence, calcs, trace, mode="revise", previous=draft, fixes=fixes,
                                      rnd=rnd + 1)
            revisions += 1
        assert report is not None
        return self._finalize(query, plan, draft, evidence, calcs, report, baseline, revisions, trace)

    def _add_calc_basis(self, evidence: EvidencePack, calcs: list[CalcResult]) -> EvidencePack:
        """Pull the exact provisions a calculation relies on into the evidence pack (by id, not search),
        so calculation statements are grounded and shown in the sources like any other claim."""
        extra = []
        for r in calcs:
            for b in r.basis:
                ch = self.retriever.lookup(b.act, b.section)
                if ch is not None and evidence.find(b) is None and all(x.chunk.chunk_id != ch.chunk_id for x in extra):
                    extra.append(RetrievedChunk(chunk=ch, rrf_score=0.0, sub_query_id="calc_basis"))
        return merge_evidence(evidence, EvidencePack(chunks=extra)) if extra else evidence

    # ------------------------------------------------------------------ finalisation
    def _finalize(self, query, plan, draft, evidence, calcs, report, baseline, revisions, trace) -> ComplianceAnswer:
        t0 = time.perf_counter()
        bad = {c.statement_index for c in report.claims if c.verdict in ("UNSUPPORTED", "CONFLICTING")}
        partial = {c.statement_index for c in report.claims if c.verdict == "PARTIAL"}
        kept, removed, index_map = [], [], {}
        for i, st in enumerate(draft.statements):
            if i in bad and self.unverified_policy == "strip":
                removed.append(st.text)
                continue
            if i in bad:
                st = st.model_copy(update={"label": "UNVERIFIED"})
            elif i in partial:
                st = st.model_copy(update={"label": "PARTIAL"})
            index_map[i] = len(kept)
            kept.append(st)
        final_claims = [c.model_copy(update={"statement_index": index_map[c.statement_index]})
                        for c in report.claims if c.statement_index in index_map]
        final_report = VerificationReport(round=report.round, claims=final_claims)
        self._trace(trace, "finalize", "pipeline", t0,
                    f"kept={len(kept)} removed={len(removed)} policy={self.unverified_policy}", report.round)
        if not kept:
            ans = self._abstain(query, plan, trace, "No claim could be verified against the evidence.", evidence)
            return ans.model_copy(update={"revisions_used": revisions, "removed_claims": removed,
                                          "baseline_verification": baseline, "verification": final_report,
                                          "calculations": calcs})
        md = render_markdown(plan, draft, kept, calcs, evidence.flags, final_report, revisions, removed)
        return ComplianceAnswer(query=query, plan=plan, answer_markdown=md, statements=kept, calculations=calcs,
                                flags=evidence.flags, verification=final_report, baseline_verification=baseline,
                                revisions_used=revisions, removed_claims=removed,
                                evidence_chunk_ids=[c.chunk.chunk_id for c in evidence.chunks],
                                cross_ref_chunk_ids=[c.chunk.chunk_id for c in evidence.chunks if c.is_cross_ref],
                                cross_ref_edges=evidence.cross_ref_edges, trace=trace)

    def _abstain(self, query, plan, trace, reason, evidence: EvidencePack | None = None) -> ComplianceAnswer:
        md = f"**I can't answer this reliably.** {reason}"
        return ComplianceAnswer(query=query, plan=plan, answer_markdown=md, statements=[], abstained=True,
                                flags=evidence.flags if evidence else [],
                                evidence_chunk_ids=[c.chunk.chunk_id for c in evidence.chunks] if evidence else [],
                                cross_ref_chunk_ids=[c.chunk.chunk_id for c in evidence.chunks if c.is_cross_ref]
                                if evidence else [],
                                cross_ref_edges=evidence.cross_ref_edges if evidence else [], trace=trace)


# --------------------------------------------------------------------------- evidence utils
def assemble_evidence(collected: list[RetrievedChunk], flags: list[PrecedenceFlag],
                      edges: list[CrossRefEdge] | None = None) -> EvidencePack:
    """Dedupe by chunk id. A chunk found by search beats the same chunk found only via a cross-reference;
    two cross-reference hits on one chunk merge their `referenced_from` provenance."""
    best: dict[str, RetrievedChunk] = {}
    for rc in collected:
        cur = best.get(rc.chunk.chunk_id)
        if cur is None:
            best[rc.chunk.chunk_id] = rc.model_copy(deep=True)
        elif cur.is_cross_ref and not rc.is_cross_ref:
            best[rc.chunk.chunk_id] = rc.model_copy(deep=True)
        elif cur.is_cross_ref and rc.is_cross_ref:
            cur.referenced_from = list(dict.fromkeys(cur.referenced_from + rc.referenced_from))
        elif not rc.is_cross_ref and rc.rrf_score > cur.rrf_score:
            best[rc.chunk.chunk_id] = rc.model_copy(deep=True)
    order = sorted(best.values(), key=lambda r: (r.sub_query_id or "~", r.is_cross_ref, -r.rrf_score))
    from lcc.retrieval.hybrid import annotate_precedence

    uniq_edges = list({(e.source_chunk_id, e.target_chunk_id): e for e in (edges or [])}.values())
    return EvidencePack(chunks=order, flags=dedupe_flags(flags + annotate_precedence(order)),
                        cross_ref_edges=uniq_edges)


def merge_evidence(a: EvidencePack, b: EvidencePack) -> EvidencePack:
    return assemble_evidence(a.chunks + b.chunks, a.flags + b.flags, a.cross_ref_edges + b.cross_ref_edges)


def render_markdown(plan: QueryPlan, draft: DraftAnswer, statements: list[Statement], calcs: list[CalcResult],
                    flags: list[PrecedenceFlag], report: VerificationReport, revisions: int, removed: list[str]) -> str:
    def cite(st: Statement) -> str:
        return " ".join(str(c) for c in st.citations)

    def line(st: Statement) -> str:
        label = f" **[{st.label}]**" if st.label else ""
        return f"- {st.text} {cite(st)}{label}"

    central = [s for s in statements if s.kind == "fact" and s.jurisdiction == "Central"]
    state = [s for s in statements if s.kind == "fact" and s.jurisdiction != "Central"]
    calc_st = [s for s in statements if s.kind == "calculation"]
    out = [f"**Question:** {plan.original_query}", ""]
    if draft.summary:
        out += [f"**Summary:** {draft.summary}", ""]
    if central:
        out += ["### Central law (Labour Codes, EPFO, ESIC)", *map(line, central), ""]
    if state:
        out += [f"### State law ({', '.join(sorted({s.jurisdiction for s in state}))})", *map(line, state), ""]
    if calc_st:
        out += ["### Deterministic calculations", *map(line, calc_st), ""]
    caveats = list(dict.fromkeys(draft.caveats + [f.message for f in flags]
                                 + [c for r in calcs for c in r.caveats]))
    if caveats:
        out += ["### Caveats & precedence", *[f"- {c}" for c in caveats], ""]
    sup = report.count("SUPPORTED")
    out += ["### Verification",
            f"- {sup}/{len(report.claims)} atomic claims SUPPORTED, {report.count('PARTIAL')} PARTIAL "
            f"after {revisions} revision round(s); {len(removed)} unverifiable claim(s) removed.",
            "", "_Not legal advice. Verify against the official gazette text._"]
    return "\n".join(out)


__all__ = ["CompliancePipeline", "assemble_evidence", "merge_evidence", "Citation"]
