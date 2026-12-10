"""Diff-aware Obligation Extractor.

1. Retrieve related clauses (incl. superseded ones) for the whole notification and, per
   detected clause, retrieve again so each changed figure is compared with its own prior rule.
2. Deterministic pre-extraction + diff (`lcc.agents.extraction`).
3. An AutoGen agent refines it (real LLMs); output validated as `ObligationExtraction`;
   any failure falls back to the deterministic extraction.
"""
from __future__ import annotations

import json
import logging
import time

from autogen_agentchat.agents import AssistantAgent
from autogen_core.models import ChatCompletionClient

from lcc.agents import prompts
from lcc.agents.extraction import extract_obligations, related_query
from lcc.pipeline import parse_json, payload
from lcc.retrieval.hybrid import HybridRetriever
from lcc.schemas import CrossRefEdge, MetadataFilter, ObligationExtraction, TraceEvent

log = logging.getLogger("lcc.extractor")


class ObligationExtractor:
    def __init__(self, retriever: HybridRetriever, model_client: ChatCompletionClient, top_k: int = 8,
                 expand_cross_refs: bool = True, max_cross_refs: int = 2) -> None:
        self.retriever, self.client, self.top_k = retriever, model_client, top_k
        self.expand_cross_refs, self.max_cross_refs = expand_cross_refs, max_cross_refs
        self.trace: list[TraceEvent] = []
        self.cross_ref_edges: list[CrossRefEdge] = []

    def related(self, text: str):
        t0 = time.perf_counter()
        # superseded provisions are deliberately included here: the extractor diffs against prior rules
        res = self.retriever.search(related_query(text), MetadataFilter(include_superseded=True), top_k=self.top_k,
                                    expand_cross_refs=self.expand_cross_refs, max_cross_refs=self.max_cross_refs)
        self.cross_ref_edges = res.cross_ref_edges
        n_x = sum(h.is_cross_ref for h in res.chunks)
        self.trace.append(TraceEvent(step="related_retrieve", agent="obligation_extractor",
                                     detail=f"{len(res.chunks)} related chunks; xref_1hop=+{n_x} chunk(s); "
                                            f"{len(res.cross_ref_edges)} reference edge(s)",
                                     duration_ms=round((time.perf_counter() - t0) * 1000, 1)))
        return [h.chunk for h in res.chunks]

    def _search_fn(self, sentence: str):
        return [h.chunk for h in self.retriever.search(sentence, MetadataFilter(include_superseded=True), top_k=5).chunks]

    async def extract(self, text: str) -> ObligationExtraction:
        self.trace = []
        out = await self._extract(text)
        return out.model_copy(update={"related_cross_refs": self.cross_ref_edges})

    async def _extract(self, text: str) -> ObligationExtraction:
        related = self.related(text)
        heuristic = extract_obligations(text, related, self._search_fn)
        agent = AssistantAgent("obligation_extractor", self.client, system_message=prompts.EXTRACTOR)
        try:
            res = await agent.run(task=payload({
                "text": text, "related": [c.model_dump() for c in related],
                "heuristic_extraction": json.loads(heuristic.model_dump_json())}))
            out = ObligationExtraction.model_validate(parse_json(res.messages[-1].content))  # type: ignore[arg-type]
            # never lose a detected diff: union with deterministic what_changed
            have = {c.aspect for c in out.what_changed}
            out.what_changed += [c for c in heuristic.what_changed if c.aspect not in have]
            return out
        except Exception as e:
            log.warning("extractor agent failed (%s); using deterministic extraction", e)
            return heuristic
