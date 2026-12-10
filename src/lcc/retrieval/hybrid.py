"""Hybrid retrieval = BM25 + dense, fused with Reciprocal Rank Fusion, metadata-filtered,
then annotated with temporal/precedence flags.

Supersession is resolved at retrieval time: by default superseded chunks are excluded,
but a second pass detects when the query *would* have matched a superseded rule, so the
agents are told explicitly "an older rule exists and was replaced by X" (this is what
catches the "stale circular" trap rather than silently hiding it).
"""
from __future__ import annotations

from collections import defaultdict
from datetime import date

from lcc.retrieval.bm25 import BM25Index
from lcc.retrieval.embeddings import Embedder, HashingEmbedder
from lcc.retrieval.vector_store import VectorStore
from lcc.retrieval.xref import ReferenceGraph
from lcc.schemas import (Chunk, CrossRefEdge, MetadataFilter, PrecedenceFlag, RetrievalResult, RetrievedChunk,
                         norm_ref)

import numpy as np

RRF_K = 60
MAX_CROSS_REF_HOPS = 1        # hard cap: multi-hop walks drag in half a statute and dilute precision
DEFAULT_MAX_CROSS_REFS = 2    # extra chunks one search may add via cross-references


def _index_text(c: Chunk) -> str:
    return f"{c.act} {c.section} {c.title}. {c.text}"


class HybridRetriever:
    def __init__(self, chunks: list[Chunk], embedder: Embedder | None = None,
                 vectors: np.ndarray | None = None) -> None:
        self.chunks = chunks
        self.by_id = {c.chunk_id: c for c in chunks}
        self.by_ref = {(norm_ref(c.act), norm_ref(c.section)): c for c in chunks}
        self.embedder = embedder or HashingEmbedder()
        texts = [_index_text(c) for c in chunks]
        self.bm25 = BM25Index(texts)
        self.store = VectorStore(vectors if vectors is not None else self.embedder.embed(texts))
        self.graph = ReferenceGraph(chunks)
        # supersession map: old chunk ref -> newer chunk
        self.superseded_by: dict[tuple[str, str], Chunk] = {}
        for c in chunks:
            if c.supersedes_ref:
                self.superseded_by[(norm_ref(c.act), norm_ref(c.supersedes_ref))] = c

    # ------------------------------------------------------------------ filters
    @staticmethod
    def _passes(c: Chunk, f: MetadataFilter) -> bool:
        if f.act and norm_ref(f.act) not in norm_ref(c.act):
            return False
        if f.section and norm_ref(f.section) != norm_ref(c.section):
            return False
        if f.state and c.state not in (f.state, "Central"):
            return False
        if f.date_from and date.fromisoformat(c.date) < date.fromisoformat(f.date_from):
            return False
        if f.date_to and date.fromisoformat(c.date) > date.fromisoformat(f.date_to):
            return False
        if not f.include_superseded and c.status == "superseded":
            return False
        return True

    def newer_version(self, c: Chunk) -> Chunk | None:
        return self.superseded_by.get((norm_ref(c.act), norm_ref(c.section)))

    def lookup(self, act: str, section: str) -> Chunk | None:
        return self.by_ref.get((norm_ref(act), norm_ref(section)))

    # ------------------------------------------------------------------ search
    def _ranked(self, query: str, f: MetadataFilter, depth: int) -> list[RetrievedChunk]:
        allowed = [i for i, c in enumerate(self.chunks) if self._passes(c, f)]
        if not allowed:
            return []
        bm = self.bm25.scores(query)
        bm_order = sorted((i for i in allowed if bm[i] > 0), key=lambda i: -bm[i])[:depth]
        dense_hits = self.store.search(self.embedder.embed([query])[0], k=len(self.chunks))
        allowed_set = set(allowed)
        dense_order = [i for i, s in dense_hits if i in allowed_set and s > 0.0][:depth]
        fused: dict[int, float] = defaultdict(float)
        bm_rank = {i: r for r, i in enumerate(bm_order, 1)}
        de_rank = {i: r for r, i in enumerate(dense_order, 1)}
        for i, r in bm_rank.items():
            fused[i] += 1.0 / (RRF_K + r)
        for i, r in de_rank.items():
            fused[i] += 1.0 / (RRF_K + r)
        ordered = sorted(fused, key=lambda i: -fused[i])
        return [
            RetrievedChunk(chunk=self.chunks[i], rrf_score=round(fused[i], 6),
                           bm25_rank=bm_rank.get(i), dense_rank=de_rank.get(i))
            for i in ordered
        ]

    def search(self, query: str, filters: MetadataFilter | None = None, top_k: int = 4,
               sub_query_id: str | None = None, expand_cross_refs: bool = True,
               max_cross_refs: int = DEFAULT_MAX_CROSS_REFS, cross_ref_hops: int = 1) -> RetrievalResult:
        if not 0 <= cross_ref_hops <= MAX_CROSS_REF_HOPS:
            raise ValueError(f"cross_ref_hops must be 0 or {MAX_CROSS_REF_HOPS} (bounded expansion)")
        f = filters or MetadataFilter()
        hits = self._ranked(query, f, depth=max(20, top_k * 4))[:top_k]
        for h in hits:
            h.sub_query_id = sub_query_id
        flags: list[PrecedenceFlag] = []
        if not f.include_superseded:
            probe = self._ranked(query, f.model_copy(update={"include_superseded": True}), depth=20)[:top_k]
            for h in probe:
                c = h.chunk
                if c.status == "superseded":
                    newer = self.newer_version(c)
                    flags.append(PrecedenceFlag(
                        kind="SUPERSEDED_EXCLUDED",
                        message=(f"Older rule {c.act}, {c.section} ({c.date}) matched the query but is superseded"
                                 + (f" by {newer.section} ({newer.date}); the newer rule is used." if newer else ".")),
                        chunk_ids=[c.chunk_id] + ([newer.chunk_id] if newer else []),
                    ))
                    if newer and all(x.chunk.chunk_id != newer.chunk_id for x in hits):
                        hits.append(RetrievedChunk(chunk=newer, rrf_score=h.rrf_score,
                                                   sub_query_id=sub_query_id))
        if expand_cross_refs and cross_ref_hops and max_cross_refs > 0:
            added, _ = self.expand_cross_refs(hits, f, max_cross_refs, sub_query_id)
            hits += added
        flags += annotate_precedence(hits)
        return RetrievalResult(chunks=hits, flags=dedupe_flags(flags), cross_ref_edges=self.edges_within(hits))

    def edges_within(self, hits: list[RetrievedChunk]) -> list[CrossRefEdge]:
        """Reference edges from search-ranked chunks to any chunk in the result set (provenance for UI/trace)."""
        ids = {h.chunk.chunk_id for h in hits}
        newer_of = {}
        for h in hits:  # a superseded target swapped for its newer version still counts as the edge's target
            for e in self.graph.neighbours(h.chunk.chunk_id):
                t = self.by_id[e.target_chunk_id]
                if t.chunk_id not in ids and t.status == "superseded" and (n := self.newer_version(t)) and n.chunk_id in ids:
                    newer_of[(e.source_chunk_id, e.target_chunk_id)] = n.chunk_id
        out = []
        for h in hits:
            if h.is_cross_ref:
                continue
            for e in self.graph.neighbours(h.chunk.chunk_id):
                tid = newer_of.get((e.source_chunk_id, e.target_chunk_id), e.target_chunk_id)
                if tid in ids:
                    out.append(e if tid == e.target_chunk_id else e.model_copy(update={"target_chunk_id": tid}))
        return out

    def expand_cross_refs(self, seeds: list[RetrievedChunk], f: MetadataFilter, max_new: int,
                          sub_query_id: str | None = None) -> tuple[list[RetrievedChunk], list[CrossRefEdge]]:
        """One bounded hop: follow references cited by the *search-ranked* seeds only (expanded chunks are
        never re-expanded, so cycles and multi-hop chains are impossible). Targets must pass the same
        metadata filters; a superseded target is swapped for its newer version unless the caller asked
        for superseded provisions."""
        present = {s.chunk.chunk_id for s in seeds}
        added: dict[str, RetrievedChunk] = {}
        used: list[CrossRefEdge] = []
        for seed in [s for s in seeds if not s.is_cross_ref]:
            for edge in self.graph.neighbours(seed.chunk.chunk_id):
                target = self.by_id[edge.target_chunk_id]
                reason = f"{seed.chunk.act}, {seed.chunk.section} cites '{edge.ref_text}'"
                if target.status == "superseded" and not f.include_superseded:
                    newer = self.newer_version(target)
                    if newer is None:
                        continue
                    reason += f" (superseded; using newer {newer.section})"
                    target = newer
                if target.chunk_id in present or not self._passes(target, f):
                    continue
                if target.chunk_id in added:  # second seed citing the same provision
                    rc = added[target.chunk_id]
                    if seed.chunk.chunk_id not in rc.referenced_from:
                        rc.referenced_from.append(seed.chunk.chunk_id)
                    used.append(edge)
                    continue
                if len(added) >= max_new:
                    continue
                added[target.chunk_id] = RetrievedChunk(
                    chunk=target, rrf_score=0.0, sub_query_id=sub_query_id, is_cross_ref=True,
                    referenced_from=[seed.chunk.chunk_id], ref_reason=reason)
                used.append(edge)
        return list(added.values()), used


def annotate_precedence(hits: list[RetrievedChunk]) -> list[PrecedenceFlag]:
    flags: list[PrecedenceFlag] = []
    central = [h.chunk for h in hits if h.chunk.state == "Central" and "Circular" not in h.chunk.act]
    state = [h.chunk for h in hits if h.chunk.state != "Central"]
    if central and state:
        states = sorted({c.state for c in state})
        flags.append(PrecedenceFlag(
            kind="CENTRAL_STATE_OVERLAP",
            message=(f"Evidence spans Central Labour Code provisions and {', '.join(states)} state law. "
                     "Both can apply concurrently; apply the stricter / more beneficial requirement and "
                     "check the specific provision for overriding language."),
            chunk_ids=[c.chunk_id for c in central + state],
        ))
    rules = [h.chunk for h in hits if "Central) Rules" in h.chunk.section and h.chunk.status == "active"]
    if rules:
        flags.append(PrecedenceFlag(
            kind="CENTRAL_RULES_SCOPE",
            message=("Central Rules (notified 8 May 2026) apply only where the Central Government is the "
                     "appropriate government; most private shops and offices follow State rules under the Codes, "
                     "which vary by state and are not in this corpus. Check the relevant state's notified rules."),
            chunk_ids=[c.chunk_id for c in rules],
        ))
    for h in hits:
        if h.chunk.status == "superseded":
            flags.append(PrecedenceFlag(kind="SUPERSEDED_IN_EVIDENCE",
                                        message=f"{h.chunk.act}, {h.chunk.section} is superseded; historical only.",
                                        chunk_ids=[h.chunk.chunk_id]))
        if h.chunk.status == "draft_rules":
            flags.append(PrecedenceFlag(kind="DRAFT_RULES",
                                        message=f"{h.chunk.act}, {h.chunk.section} reflects DRAFT rules, not final.",
                                        chunk_ids=[h.chunk.chunk_id]))
    return flags


def dedupe_flags(flags: list[PrecedenceFlag]) -> list[PrecedenceFlag]:
    seen, out = set(), []
    for fl in flags:
        key = (fl.kind, tuple(sorted(fl.chunk_ids)) if fl.kind != "CENTRAL_STATE_OVERLAP" else "")
        if key not in seen:
            seen.add(key)
            out.append(fl)
    return out
