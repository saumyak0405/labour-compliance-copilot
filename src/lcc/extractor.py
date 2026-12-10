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

from autogen_agentchat.agents import AssistantAgent
from autogen_core.models import ChatCompletionClient

from lcc.agents import prompts
from lcc.agents.extraction import extract_obligations, related_query
from lcc.pipeline import parse_json, payload
from lcc.retrieval.hybrid import HybridRetriever
from lcc.schemas import MetadataFilter, ObligationExtraction

log = logging.getLogger("lcc.extractor")


class ObligationExtractor:
    def __init__(self, retriever: HybridRetriever, model_client: ChatCompletionClient, top_k: int = 8) -> None:
        self.retriever, self.client, self.top_k = retriever, model_client, top_k

    def related(self, text: str):
        res = self.retriever.search(related_query(text), MetadataFilter(include_superseded=True), top_k=self.top_k)
        return [h.chunk for h in res.chunks]

    def _search_fn(self, sentence: str):
        return [h.chunk for h in self.retriever.search(sentence, MetadataFilter(include_superseded=True), top_k=5).chunks]

    async def extract(self, text: str) -> ObligationExtraction:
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
