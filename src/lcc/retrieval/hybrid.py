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
from lcc.schemas import Chunk, MetadataFilter, PrecedenceFlag, RetrievalResult, RetrievedChunk, norm_ref

RRF_K = 60


def _index_text(c: Chunk) -> str:
    return f"{c.act} {c.section} {c.title}. {c.text}"


class HybridRetriever:
    def __init__(self, chunks: list[Chunk], embedder: Embedder | None = None) -> None:
        self.chunks = chunks
        self.by_id = {c.chunk_id: c for c in chunks}
        self.by_ref = {(norm_ref(c.act), norm_ref(c.section)): c for c in chunks}
        self.embedder = embedder or HashingEmbedder()
        texts = [_index_text(c) for c in chunks]
        self.bm25 = BM25Index(texts)
        self.store = VectorStore(self.embedder.embed(texts))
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
               sub_query_id: str | None = None) -> RetrievalResult:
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
        flags += annotate_precedence(hits)
        return RetrievalResult(chunks=hits, flags=dedupe_flags(flags))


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
